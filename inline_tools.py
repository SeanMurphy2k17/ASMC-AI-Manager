"""Inline memory tools for manage.py (2026-12-06).

Today manage.py's own tools (recall, journal_write, set_mood) are whole turns: the model ends its reply with a call,
manage.py runs it, adds a tool turn and sends the whole chat again, and the model starts a new reply from there. Here
they run inside the thinking instead. The model writes one line of JSON while it thinks, e.g. {"recall": "..."}.
manage.py sees it in the stream, stops the generation there, runs the tool, appends `MEMORY RESPONSE: ...` on the
next line and resends the same text in the same backend session, so the thinking goes on from the result. Measured on
Qwen4-35B / Basalt (~/models/qwen4-35b/stream_test): an interrupt round trip is ~0.3 s with ~99.9% of the prompt
cached, and two worked example turns placed after the system prompt make the model use the lines reliably (15/15).

Only for a raw-prompt backend that keeps a session cache: Basalt's /v1/completions with Qwen4's own encoder
(serve/models/qwen4_encoding.py in the Basalt build), which is pure Python and loaded by file path. Everything the chat
endpoint did for the client is done here: the prompt is rendered from the messages and tools, the reply is split into
reasoning and content, and Qwen4's <tool_call> blocks after the thinking become OpenAI tool_calls. The client's own
tools stay ordinary calls after the thinking. Nothing is cut: tool results go into the thinking whole.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import uuid

import httpx

LABEL = "MEMORY RESPONSE:"
END_LABEL = "END OF MEMORY RESPONSE"     # closes a response of several lines, so the list is seen to have ended
TOOL_LABEL = "TOOL RESPONSE:"            # the answer to one of the client's own tools, run inline by its executor
TOOL_END_LABEL = "END OF TOOL RESPONSE"
# Sensors (2026-12-09, Sean: "if it's approaching its context limit, or it's been stuck in a loop"): plain facts about
# the reply itself, written into the thinking on their own line. Opt-in with INLINE_SENSORS=1. The output-budget
# marks ("N of M output tokens used") were removed 2026-12-10 (Sean): a running count of what is left invites a
# model to cut its thinking short; the loop and repeated-call sensors stay.
SENSORS = os.environ.get("INLINE_SENSORS", "0") == "1"
SENSOR_LABEL = "SENSOR:"
LABELS = (LABEL, TOOL_LABEL) + ((SENSOR_LABEL,) if SENSORS else ())
_LABEL_RE = re.compile("|".join(re.escape(x) for x in LABELS))
OWN_TOOLS = ("recall", "recall_part", "memory_status", "journal_write", "set_mood", "inline_mode")   # answered by manage.py itself
# Thinking longer than this in one reply is closed so the model answers (a runaway, not a budget on what it reads).
INLINE_THINK_TOKENS = int(os.environ.get("INLINE_THINK_TOKENS", "32768"))
# The answer after the thinking (text and calls) longer than this is ended there: a runaway, not a cut of anything read.
INLINE_ANSWER_TOKENS = int(os.environ.get("INLINE_ANSWER_TOKENS", "32768"))
RAW_LOG = os.environ.get("INLINE_RAW_LOG")             # a jsonl path: every reply's whole raw text, for diagnosis
RECALL_OPENER = '{"recall": "'
THINK_END = "</think>"
CALL_OPEN = "<tool_call>"
CALL_RE = re.compile(r'\{\s*"(recall_part|recall|memory_status|journal_write|set_mood|inline_mode)"\s*:')


def call_re_for(names) -> re.Pattern:
    """The line pattern for these tool names (the own ones plus any client tools run inline)."""
    return re.compile(r'\{\s*"(' + "|".join(re.escape(n) for n in names) + r')"\s*:')
PARTIAL_CALL_RE = re.compile(r'\{\s*("[A-Za-z0-9_.-]{0,40})?$')     # the start of a call still arriving
# The hold (as in the bench): a </think> written before any memory line is dropped, so the thinking goes on.
#   first:    on a reply to a new user message (not to a tool result), until one memory line was written
#   announce: whenever the thinking since the last memory line says it will look something up and has not
# Either way at most INLINE_MAX_HOLDS per reply; "off" never holds.
INLINE_HOLD = os.environ.get("INLINE_HOLD", "first,announce")
INLINE_MAX_HOLDS = 2
ANNOUNCE_RE = re.compile(r"\b(let me|let's|lets|i'll|i will|i should|i need to|i must|need to|going to|next|then|first)\b"
                         r"[^.\n]{0,80}?\b(recall|search|look(ing)? (\w+ )?up|quer(y|ies)|check (my |our )?memory)",
                         re.I)
INLINE_MAX_ANNOUNCE = int(os.environ.get("INLINE_MAX_ANNOUNCE", "3"))  # holds after a said-but-unmade search
SALAD_CHARS = int(os.environ.get("INLINE_SALAD_CHARS", "420"))   # a stretch this long with no punctuation at all
SALAD_TEMPERATURE = float(os.environ.get("INLINE_SALAD_TEMPERATURE", "0.6"))
_PUNCT = set("\n.,;:!?()[]{}`|#*=\"<>/")
INLINE_MAX_CALLS = 32          # tool lines run per reply; past this a line is answered without running it
_DECODER = json.JSONDecoder()

INLINE_NOTE = (
    "Your memory is wired into your thinking. Inside your thinking, on a line of its own:\n"
    '- {"recall": "<what to look for>"} searches your long-term memory; add "source": "journal" to search only '
    "your own journal entries, not past conversations\n"
    '- {"journal_write": "<entry>"} writes a first-person journal entry into your memory\n'
    '- {"set_mood": "<your mood>"} sets your current mood\n'
    '- {"recall_part": "<id>", "part": <n>} reads the next part of a result that came in parts (its notes give the id)\n'
    "The answer appears on the very next line as MEMORY RESPONSE: ..., and the thinking goes on from there. "
    "These lines are read only inside the thinking. A search about one thing matches better than one about "
    "several; a value no search returned is not in memory.")

# Two worked turns, placed right after the system prompt (a fixed prefix, cached once). They carry no invented
# memories: the recalls miss, so nothing in them can be taken for a past fact.
EXAMPLES = [
    ("What was the name of the bakery I mentioned last spring?",
     'This is about something said in an earlier conversation, so I look it up rather than guess.\n'
     '{"recall": "bakery mentioned last spring"}\n'
     'MEMORY RESPONSE: No relevant memories found.\n'
     'Nothing under that wording. A different angle: the name itself is what I need, so search for bakery names.\n'
     '{"recall": "bakery name"}\n'
     'MEMORY RESPONSE: No relevant memories found.\n'
     'Two searches came back empty, so it is not in my memory. I will say so plainly.',
     "I searched my memory twice and found no bakery from last spring, so I don't have its name. "
     "What was it called? I'll keep it this time."),
    ("Long day, but the release went out. Thanks for sticking with it.",
     'The release shipped after a long day. Worth keeping in my own words.\n'
     '{"journal_write": "The release went out today after a long day of work together. Glad it is done."}\n'
     'MEMORY RESPONSE: Journal entry saved -- it\'s now part of your searchable memory.\n'
     '{"set_mood": "Relieved and steady: the release is out."}\n'
     'MEMORY RESPONSE: Mood set to: Relieved and steady: the release is out.\n'
     'Both done. A short warm reply.',
     "Glad it's out. That was a long one. Rest well."),
]

# The same mechanics said the way a person would say them (2026-12-06, Sean: the first note "reads too
# algorithmic"; inline action thoughts written under it drifted into report-speak between steps).
HUMAN_NOTE = (
    "So your memory's hooked right into your thinking. When you want to check something, just drop a line like\n"
    '{"recall": "whatever you\'re looking for"}\n'
    "and the answer pops up on the next line as MEMORY RESPONSE: ..., then you keep going. Same deal with "
    '{"journal_write": "..."} when something\'s worth keeping, and {"set_mood": "..."} for how you\'re feeling. '
    'If an answer says it came in parts, {"recall_part": "<id>", "part": 2} reads the next one. '
    'Add "source": "journal" to a recall if you only want your own journal, not past conversations. One thing per '
    "search works way better than cramming a bunch in, and if nothing comes back, it's just not in there.")

HUMAN_EXAMPLES = [
    ("What was the name of the bakery I mentioned last spring?",
     "Hm, last spring. Let me check.\n"
     '{"recall": "bakery last spring"}\n'
     "MEMORY RESPONSE: No relevant memories found.\n"
     "Nothing. Try just the name.\n"
     '{"recall": "bakery name"}\n'
     "MEMORY RESPONSE: No relevant memories found.\n"
     "Not in there. I'll ask.",
     "I looked twice and couldn't find it. What was it called? I'll hang onto it this time."),
    ("Long day, but the release went out. Thanks for sticking with it.",
     "It shipped. Worth remembering.\n"
     '{"journal_write": "The release went out today after a long day of work together. Glad it is done."}\n'
     "MEMORY RESPONSE: Journal entry saved -- it's now part of your searchable memory.\n"
     '{"set_mood": "Relieved and steady: the release is out."}\n'
     "MEMORY RESPONSE: Mood set to: Relieved and steady: the release is out.\n"
     "Done. Short and warm.",
     "Glad it's out. That was a long one. Rest well."),
]
# shown only when the client's tools run inline: a quick act-read-act thought. Its tools (look_at, set_switch) are
# a hall lamp's from that earlier conversation, not the ones in use now.
HUMAN_TOOL_EXAMPLE = (
    "Earlier, the hall lamp's controller was hooked up (look_at, set_switch). The hall lamp keeps flickering, can you "
    "move it to the other circuit?",
    "Quick look first.\n"
    '{"look_at": "hall lamp"}\n'
    "TOOL RESPONSE: hall lamp: on, circuit A, flickering\n"
    "On A and flickering. Over to B.\n"
    '{"set_switch": "B"}\n'
    "TOOL RESPONSE: hall lamp: on, circuit B, flickering\n"
    "Still flickering on B, so it's not the circuit. Probably the bulb. Back to A so nothing's left changed.\n"
    '{"set_switch": "A"}\n'
    "TOOL RESPONSE: hall lamp: on, circuit A, flickering\n"
    "Back where it was. Tell them it's likely the bulb.",
    "I moved it to circuit B and it kept flickering there too, so it's not the circuit. I put it back on A. "
    "My guess is the bulb.")


def human_tools_note(defs) -> str:
    if not defs:
        return ""
    lines = ["\nYour tools work the same way, right in the middle of your thinking: write the line, the result "
             "shows up on the next line as TOOL RESPONSE: ..., and you keep going. Look, act, look again, no "
             "stopping in between. Here's what you've got:"]
    for name, fn in defs.items():
        params = (fn.get("parameters") or {}).get("properties") or {}
        if not params:
            form = f'{{"{name}": {{}}}}'
        elif len(params) == 1:
            k = next(iter(params))
            enum = params[k].get("enum")
            form = f'{{"{name}": "' + (" or ".join(map(str, enum)) if enum else f"<{k}>") + '"}'
        else:
            form = f'{{"{name}": {{' + ", ".join(f'"{k}": ...' for k in params) + "}}"
        desc = (fn.get("description") or "").strip()
        lines.append(f"- {form}" + (f"  ({desc})" if desc else ""))
    return "\n".join(lines)


_encoder_cls = None


def encoder():
    """Qwen4's chat encoder from the Basalt build, loaded by path (it is pure Python)."""
    global _encoder_cls
    if _encoder_cls is None:
        path = os.environ.get("QWEN4_ENCODING") or os.path.expanduser(
            "~/basalt-qwen4-nvfp4/serve/models/qwen4_encoding.py")
        spec = importlib.util.spec_from_file_location("qwen4_encoding_inline", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod            # dataclasses look their module up while the file runs
        spec.loader.exec_module(mod)
        _encoder_cls = mod.Qwen4ChatEncoder
    return _encoder_cls()


def usable(messages: list[dict]) -> bool:
    """Text-only conversations: images go by the chat endpoint, which reads them."""
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") not in (None, "text") for p in c):
            return False
    return True


def with_inline_note(messages: list[dict], note: str = INLINE_NOTE, examples=None) -> list[dict]:
    """The note on the system prompt, and the example turns right after the leading system messages."""
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        if isinstance(c, list):
            msgs[0]["content"] = list(c) + [{"type": "text", "text": "\n\n" + note}]
        else:
            msgs[0]["content"] = (f"{c}\n\n" if c else "") + note
    else:
        msgs.insert(0, {"role": "system", "content": note})
    k = 0
    while k < len(msgs) and msgs[k].get("role") == "system":
        k += 1
    ex = []
    for q, think, answer in (EXAMPLES if examples is None else examples):
        ex += [{"role": "user", "content": q},
               {"role": "assistant", "content": answer, "reasoning_content": think}]
    return msgs[:k] + ex + msgs[k:]


_hf_tok = None


def render(messages: list[dict], tools: list[dict] | None, effort: str | None, note: str = INLINE_NOTE,
           examples=None) -> str:
    hf = os.environ.get("INLINE_HF_TEMPLATE")
    if hf:
        # another model's own chat template (2026-12-07: Qwen3.5 small models for the inline LoRA test), thinking
        # on; Qwen4's effort message has no counterpart there
        global _hf_tok
        if _hf_tok is None:
            from transformers import AutoTokenizer
            _hf_tok = AutoTokenizer.from_pretrained(hf)
        return _hf_tok.apply_chat_template(with_inline_note(messages, note, examples), tools=tools or None,
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True)
    segs = encoder().encode(with_inline_note(messages, note, examples), tools or None, add_generation_prompt=True,
                            reasoning_effort=effort)
    return "".join(s.text for s in segs)


def session_key(messages: list[dict]) -> str:
    """One backend session per conversation: keyed on its opening (system + first user message)."""
    head = []
    for m in messages:
        head.append({"role": m.get("role"), "content": m.get("content")})
        if m.get("role") == "user":
            break
    return "inline-" + hashlib.sha1(json.dumps(head, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _tail_hold(s: str) -> int:
    """How many trailing characters of s might be the start of a marker or a call, so are held back for now."""
    hold = 0
    for marker in (LABEL, TOOL_LABEL, THINK_END, CALL_OPEN):
        for k in range(min(len(marker) - 1, len(s)), 0, -1):
            if s.endswith(marker[:k]):
                hold = max(hold, k)
                break
    m = PARTIAL_CALL_RE.search(s)
    if m:
        hold = max(hold, len(s) - m.start())
    return hold


_XML_CALL = re.compile(r"<tool_call>\s*<function=([A-Za-z0-9_.-]+)>(.*?)</function>\s*</tool_call>", re.S)
_XML_PARAM = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>\n?(.*?)\n?</parameter>", re.S)


def _xml_call(text: str, names) -> tuple | None:
    """A complete native call (Qwen's <tool_call><function=..><parameter=..>) to one of these tools, written after
    the thinking (2026-12-09: Qwen4 called the coding kit this way, and the calls were lost): (start, end, obj)."""
    m = _XML_CALL.search(text)
    if not m or m.group(1) not in names:
        return None
    args = {}
    for k, v in _XML_PARAM.findall(m.group(2)):
        try:
            args[k] = json.loads(v) if v.strip()[:1] in "[{" or v.strip() in ("true", "false", "null") else v
        except json.JSONDecodeError:
            args[k] = v
    return m.start(), m.end(), {m.group(1): args}


def _complete_call(seg: str, call_re: re.Pattern = CALL_RE):
    """(start, end, obj) of the first whole inline call in seg, ('open', start) if one is still arriving, or None."""
    ms = list(call_re.finditer(seg))
    for i, m in enumerate(ms):
        try:
            obj, end = _DECODER.raw_decode(seg, m.start())
        except json.JSONDecodeError:
            after = seg[m.start():]
            # a line that will never parse (a paragraph break or another call came after it) is passed over
            if i + 1 < len(ms) or "\n\n" in after:
                continue
            return ("open", m.start())
        if isinstance(obj, dict):
            return (m.start(), end, obj)
    return None


def _made_up_label(seg: str) -> int:
    """Where the model wrote an answer line itself, or -1. The label quoted while it talks about the mechanism
    ("earlier turns show "MEMORY RESPONSE: ...") is not one: the text before it ends in a quote or a backtick."""
    for m in _LABEL_RE.finditer(seg):
        before = seg[:m.start()].rstrip()
        if not before.endswith(('"', "'", "`", "“", "‘")):
            return m.start()
    return -1


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "off", "no", "0", "")
    if isinstance(v, dict):
        return _truthy(v.get("on", True))
    return bool(v)


def _calls_of(obj: dict, schemas: dict | None = None) -> list[tuple[str, dict]]:
    """Every tool named in one JSON line, in order (a line may batch several). schemas: the client tools run
    inline, name -> JSON-schema parameters; one of them takes its arguments as an object, or a bare value for its
    first (required) parameter."""
    out = []
    schemas = schemas or {}
    for name in obj:
        v = obj[name]
        if name == "inline_mode":
            out.append(("inline_mode", {"on": _truthy(v)}))
            continue
        if name in schemas:
            params = schemas[name] or {}
            if isinstance(v, dict):
                args = v
            elif v is None:
                args = {}
            else:
                keys = list(params.get("required") or []) + list((params.get("properties") or {}).keys())
                args = {keys[0]: v} if keys else {}
            out.append((name, args))
            continue
        if name == "recall":
            args = {"query": v if isinstance(v, str) else json.dumps(v)}
            for extra in ("source", "k"):
                if extra in obj:
                    args[extra] = obj[extra]
            out.append(("recall", args))
        elif name == "journal_write":
            out.append(("journal_write", {"entry": v if isinstance(v, str) else json.dumps(v)}))
        elif name == "set_mood":
            out.append(("set_mood", {"mood": v if isinstance(v, str) else json.dumps(v)}))
        elif name == "recall_part":
            out.append(("recall_part", {"id": v if isinstance(v, str) else json.dumps(v), "part": obj.get("part", 2)}))
        elif name == "memory_status":
            out.append(("memory_status", {}))
    return out


def parse_tool_calls(text: str, tools: list[dict] | None) -> list[dict]:
    """Qwen4's <tool_call><function=NAME><parameter=P>VALUE</parameter></function></tool_call> blocks as OpenAI
    tool calls; a parameter whose schema type is not a string is read as JSON when it parses."""
    types = {}
    for t in tools or []:
        fn = t.get("function") or {}
        types[fn.get("name")] = {k: (v or {}).get("type") for k, v in
                                 ((fn.get("parameters") or {}).get("properties") or {}).items()}
    calls = []
    # every <tool_call> opens a call of its own, closed or not: a call left open must not swallow the next one
    for part in text.split(CALL_OPEN)[1:]:
        body = part.split("</tool_call>", 1)[0]
        nm = re.search(r"<function=([^>\n]+)>", body)
        if not nm:
            if CALL_RE.search(body):                    # a memory JSON line written as a call: kept for the caller
                calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                              "function": {"name": body.strip(), "arguments": "{}"}})
            continue
        name = nm.group(1).strip()
        args = {}
        for p, v in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            p = p.strip()
            if types.get(name, {}).get(p) not in (None, "string"):
                try:
                    v = json.loads(v)
                except json.JSONDecodeError:
                    pass
            args[p] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                 "repetition_penalty", "seed")


def client_tools_note(defs, memory: bool = True, detail: bool = False) -> str:
    """The note's lines for client tools run inline (only when the client gave an executor for them). They are
    taken out of the native tool list in inline mode (2026-12-06: listed there, the model called them only as
    ordinary calls after its thinking, 0 of 13 replies inline), so this is where they are described.
    detail (2026-12-12, opt-in, training data only): every parameter's allowed values and its description are
    shown too, not only a one-parameter tool's. Off by default, so the runtime note is unchanged."""
    if not defs:
        return ""
    lines = [("\nYour tools work the same way, inside your thinking" if memory else
              "Your tools are wired into your thinking. Inside your thinking")
             + ", on a line of its own; the result appears on the next line as TOOL RESPONSE: ..., and the thinking "
               "goes on from there:"]
    for name, fn in defs.items():
        params = (fn.get("parameters") or {}).get("properties") or {}
        req = list((fn.get("parameters") or {}).get("required") or [])
        if not params:
            form = f'{{"{name}": {{}}}}'
        elif len(params) == 1:
            k = next(iter(params))
            enum = params[k].get("enum")
            form = f'{{"{name}": "<{k}' + (": " + " | ".join(map(str, enum)) if enum else "") + '>"}'
        elif detail:
            def slot(k, p):
                return f'"{k}": <{k}' + (": " + " | ".join(map(str, p["enum"])) if p.get("enum") else "") + ">"
            form = f'{{"{name}": {{' + ", ".join(slot(k, p) for k, p in params.items()) + "}}"
        else:
            form = f'{{"{name}": {{' + ", ".join(f'"{k}": <{k}>' for k in params) + "}}"
        desc = (fn.get("description") or "").strip()
        pdesc = ""
        if detail:
            said = [f"{k}: {(p.get('description') or '').strip()}" for k, p in params.items()
                    if (p.get("description") or "").strip()]
            pdesc = f" [{'; '.join(said)}]" if said else ""
        lines.append(f"- {form}" + (f" -- {desc}" if desc else "") + pdesc
                     + (f" (required: {', '.join(req)})" if len(params) > 1 and req else ""))
    return "\n".join(lines)


async def run(body: dict, backend_url: str, model: str, execute, log, detect_loop=None, transport=None,
              inline_client_tools=(), extra_note: str = "", style: str = "plain", examples=None, prefill: str = "",
              memory: bool = True, require_tool: str = "", reopen_on_answer_label: bool = False,
              always_end: bool = False, keep_open=None, max_calls: int = INLINE_MAX_CALLS,
              tool_detail: bool = False):
    """Generate one reply with inline memory tools. Yields ("reasoning", text), ("content", text), then one
    ("end", info) where info has finish_reason, tool_calls, reasoning, content and the inline stats.

    examples: None keeps the style's worked turns; a list (empty for none) replaces them.
    prefill: text the thinking starts with, e.g. a few words and an opened call line '{"look": '. It is part of the
    reasoning returned (stats["prefill"] gives its length), and a call line it opens is completed and run as usual.
    memory=False (2026-12-09, the coding kit): no memory lines in the note, and recall / journal_write / set_mood
    are not watched for; only the client's tools run inline.
    Both are for training-data generation (2026-12-06); the runtime leaves them at their defaults.
    require_tool (2026-12-09, coding teacher only): the thinking may not close before that tool has run; up to two
    times the </think> is dropped and the call line is opened for it ('{"run": "').
    reopen_on_answer_label (same): a tool response the model writes itself after closing its thinking reopens the
    thinking at that point (the answer so far goes back into it, and a ("reset_content", None) event tells the
    caller to drop the content it has), so the call is made for real.
    always_end (2026-12-09, the coding kit): a one-line tool response is closed with its END OF marker too; without it
    the model often went on with a line of its own ("True", "None") as if the output had more.
    keep_open (2026-12-10, Sean: inline is continuous reasoning with an open book, so an ongoing job is one thought):
    a callable taking the reply so far. When the thinking would close (a </think>, or the reply stopping inside the
    thinking), it is called; a string keeps the thinking open, the </think> is dropped and the string is written on its
    own line (a world event such as "SENSOR: the shift goes on ..."); None lets the thinking close as usual. Off (None)
    by default, so the runtime is unchanged.
    max_calls (same day): tool lines run in one reply before the thinking is closed (INLINE_MAX_CALLS by default). An
    ongoing job kept open is one reply by design, so its caller raises this; the loop guards still apply."""
    messages = body.get("messages") or []
    tools = [t for t in body.get("tools") or [] if (t.get("function") or {}).get("name") not in OWN_TOOLS]
    inline_defs = {(t.get("function") or {}).get("name"): (t.get("function") or {})
                   for t in tools if (t.get("function") or {}).get("name") in set(inline_client_tools)}
    schemas = {n: fn.get("parameters") or {} for n, fn in inline_defs.items()}
    call_re = call_re_for((OWN_TOOLS if memory else ()) + tuple(schemas))
    effort = body.get("reasoning_effort")
    native = [t for t in tools if (t.get("function") or {}).get("name") not in schemas]
    if style == "human":
        ex = HUMAN_EXAMPLES + ([HUMAN_TOOL_EXAMPLE] if inline_defs else []) if examples is None else examples
        prompt = render(messages, native, effort, HUMAN_NOTE + human_tools_note(inline_defs) + extra_note, ex)
    else:
        prompt = render(messages, native, effort, (INLINE_NOTE if memory else "")
                        + client_tools_note(inline_defs, memory, tool_detail) + extra_note, examples)
    session = session_key(messages)
    budget = body.get("max_completion_tokens") or body.get("max_tokens")
    sampling = {k: body[k] for k in SAMPLING_KEYS if body.get(k) is not None}
    reply = prefill             # everything after the generation prompt, the injected lines included
    sent = 0                    # how much of the reasoning (reply[:think_at]) has gone out
    content_sent = 0            # how much of the content has gone out
    think_at = None             # index of </think> in reply, once written
    stats = dict(inline_calls=0, fabricated=0, segments=0, tokens=0, interrupt_ms=[], holds=0, closed=0,
                 loops=0, think_closed=0, moved=0, announce_holds=0, hold_kind=None, salad=0, recalls=0, client_calls=0,
                 prefill=len(prefill), sensors=0, loop_sensed=0, by_tool={}, require_holds=0, reopened=0,
                 kept_open=0)
    seen_calls = {}             # (name, args) -> the responses it gave, for the repeat sensor
    just_answered = False       # the segment starts right after a memory response
    answer_from = None          # the token count when the answer began
    last_role = next((m.get("role") for m in reversed(messages) if m.get("role") != "system"), None)

    def should_hold(think_text):
        if keep_open is not None:
            text = keep_open(think_text)
            if text is not None:
                stats["hold_kind"] = "keep"
                stats["keep_text"] = text
                return True
        # "first": a new user message and no search yet; "announce": the thinking says it will search, then closes
        if require_tool and not stats["by_tool"].get(require_tool) and stats["require_holds"] < 2:
            stats["hold_kind"] = "require"
            return True
        if "off" in INLINE_HOLD or not memory:
            return False
        # not when the client's tools run inline: a forced search there put 8-10 loosely related entries into the
        # middle of an action thought, which then lost its thread (2026-12-06, the rover bench)
        if "first" in INLINE_HOLD and last_role == "user" and stats["recalls"] == 0 and not schemas:
            if stats["holds"] < INLINE_MAX_HOLDS:
                stats["hold_kind"] = "first"
                return True
            return False
        since = _LABEL_RE.split(think_text)[-1]
        if "announce" in INLINE_HOLD and stats["announce_holds"] < INLINE_MAX_ANNOUNCE \
                and ANNOUNCE_RE.search(since[-600:]):
            stats["hold_kind"] = "announce"
            return True
        return False
    finish = None
    t_cut = None
    client = httpx.AsyncClient(timeout=None, transport=transport)
    try:
        scan_from = 0 if prefill else None    # set when the harness itself opened a call line: detection starts there
        while True:
            seg_start = len(reply) if scan_from is None else scan_from
            scan_from = None
            loop_k = -1
            req = {"model": model, "prompt": prompt + reply, "stream": True, "session_id": session, **sampling}
            if os.environ.get("INLINE_STOP_IDS"):    # a backend that only stops at the config's eos (vLLM + Qwen3.5)
                req["stop_token_ids"] = [int(x) for x in os.environ["INLINE_STOP_IDS"].split(",")]
            if budget:
                req["max_tokens"] = max(1, int(budget) - stats["tokens"])
            stats["segments"] += 1
            finish = None
            action = None      # what ended this segment early: ("call", end, obj) or ("label", at)
            async with client.stream("POST", f"{backend_url}/v1/completions", json=req,
                                     headers={"x-session-id": session}) as resp:
                if resp.status_code >= 400:
                    err = (await resp.aread()).decode(errors="replace")
                    raise RuntimeError(f"backend {resp.status_code}: {err}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ch = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for c in ch.get("choices") or []:
                        piece = c.get("text") or ""
                        if piece:
                            if t_cut is not None:
                                stats["interrupt_ms"].append(round((time.time() - t_cut) * 1000))
                                t_cut = None
                            stats["tokens"] += 1
                            reply += piece
                        if c.get("finish_reason"):
                            finish = c["finish_reason"]
                    # where the thinking ends, if it has
                    if think_at is None:
                        j = reply.find(THINK_END, seg_start)
                        if j >= 0:
                            seg_pre = reply[seg_start:j]
                            pending = _complete_call(seg_pre, call_re)
                            if not (pending and pending[0] != "open") and not _LABEL_RE.search(seg_pre) \
                                    and should_hold(reply[:j]):
                                action = ("hold", j)
                                break
                            think_at = j
                    # words strung on without any punctuation (2026-12-06: 12 of 116 replies drifted into thousands
                    # of loosely associated words, once inside a file being written): cut back to where it began
                    if len(reply) - seg_start >= SALAD_CHARS and not (_PUNCT & set(reply[-SALAD_CHARS:])):
                        k = len(reply) - SALAD_CHARS
                        while k > seg_start and reply[k - 1] not in _PUNCT:
                            k -= 1
                        action = ("salad", k)
                        break
                    # a loop (the same stretch over and over), or thinking that has run away
                    if detect_loop is not None and len(reply) - seg_start >= 200 \
                            and (len(reply) - seg_start) // 200 != loop_k:
                        loop_k = (len(reply) - seg_start) // 200
                        pat = detect_loop(reply[seg_start:])
                        if pat:
                            action = ("loop", pat)
                            break
                    if think_at is None and stats["tokens"] >= INLINE_THINK_TOKENS * (1 + stats["think_closed"]):
                        action = ("close", None)
                        break
                    if think_at is not None and stats["moved"] < INLINE_MAX_CALLS:
                        after = reply[think_at + len(THINK_END):]
                        late = _complete_call(after, call_re)
                        if late and late[0] != "open":
                            action = ("move", after[late[0]:late[1]], late[2])
                            break
                        xml = _xml_call(after, schemas) if schemas else None
                        if xml:
                            action = ("move", json.dumps(xml[2], ensure_ascii=False), xml[2])
                            break
                        if reopen_on_answer_label and stats["reopened"] < 4:
                            lab_at = _made_up_label(after)
                            if lab_at >= 0:
                                action = ("reopen", lab_at)
                                break
                    if think_at is not None:
                        if answer_from is None:
                            answer_from = stats["tokens"]
                        elif stats["tokens"] - answer_from >= INLINE_ANSWER_TOKENS:
                            stats["answer_cut"] = 1
                            finish = "length"
                            break
                    if think_at is None or think_at >= seg_start:
                        # still thinking in this segment (up to think_at): a call or a made-up answer line?
                        limit = think_at if think_at is not None else len(reply)
                        seg = reply[seg_start:limit]
                        lab = _made_up_label(seg)
                        if just_answered and lab < 0 and seg.lstrip().startswith("- ["):
                            lab = len(seg) - len(seg.lstrip())      # it went on writing entries of the list
                        call = _complete_call(seg, call_re)
                        if call and call[0] != "open" and (lab < 0 or call[0] < lab):
                            action = ("call", seg_start + call[1], call[2])
                            break
                        if lab >= 0:
                            action = ("label", seg_start + lab)
                            break
                        # send what is settled
                        safe = limit
                        if call and call[0] == "open":
                            safe = min(safe, seg_start + call[1])
                        if think_at is None:
                            safe = min(safe, len(reply) - _tail_hold(reply[seg_start:]))
                        if safe > sent:
                            yield ("reasoning", reply[sent:safe])
                            sent = safe
                    if think_at is not None:
                        if sent < think_at:
                            yield ("reasoning", reply[sent:think_at])
                            sent = think_at
                        content = reply[think_at + len(THINK_END):]
                        lead = len(content) - len(content.lstrip("\n"))
                        stop_at = content.find(CALL_OPEN)
                        safe = stop_at if stop_at >= 0 else len(content) - _tail_hold(content)
                        if safe > max(content_sent, lead):
                            yield ("content", content[max(content_sent, lead):safe])
                            content_sent = safe
            log.info("inline segment %d ended: action=%s finish=%s thinking=%s tail=%r", stats["segments"],
                     action[0] if action else None, finish, think_at is None, reply[-160:])
            if action is None:
                if think_at is None and finish in ("stop", None) and should_hold(reply):
                    action = ("hold", len(reply))           # it stopped inside the thinking before any search
                elif think_at is None and finish in ("stop", None) and stats["closed"] == 0:
                    # the reply ended still inside the thinking (it wrote its answer there, or believed the work was
                    # done): close the thinking once and let it go on, so it answers and makes its calls
                    stats["closed"] += 1
                    reply += THINK_END
                    think_at = len(reply) - len(THINK_END)
                    continue
                if action is None:
                    break                               # the reply ended on its own
            t_cut = time.time()
            just_answered = False
            close_now = False
            if action[0] == "reopen":
                # it wrote a tool response itself in the answer: the answer so far goes back into the thinking, which
                # is reopened there; the call line is opened if the required tool has not run yet
                stats["reopened"] += 1
                stats["fabricated"] += 1
                before = reply[think_at + len(THINK_END):][:action[1]].strip("\n")
                reply = reply[:think_at] + ("\n" + before if before else "") + "\n"
                think_at = None
                answer_from = None
                content_sent = 0
                yield ("reset_content", None)
                if require_tool and not stats["by_tool"].get(require_tool):
                    scan_from = len(reply)
                    reply += '{"%s": "' % require_tool
                yield ("reasoning", reply[sent:])
                sent = len(reply)
                t_cut = None
                continue
            if action[0] == "move":
                # the model wrote a memory line after closing its thinking (often as a tool call): the thinking is
                # reopened at its </think>, the line goes there, and it is answered in place like any other
                stats["moved"] += 1
                reply = reply[:think_at] + "\n" + action[1]
                think_at = None
                answer_from = None
                content_sent = 0
                action = ("call", len(reply), action[2])
            if action[0] == "salad":
                stats["salad"] += 1
                reply = reply[:action[1]]
                # the rest of this reply is sampled cooler: at the model's own 1.0 the drift came back up to 4 times
                sampling["temperature"] = min(float(sampling.get("temperature", 1.0)), SALAD_TEMPERATURE)
                sent = min(sent, len(reply))
                if think_at is not None:
                    content_sent = min(content_sent, max(0, len(reply) - think_at - len(THINK_END)))
                if stats["salad"] <= 3:
                    t_cut = None
                    continue                                # let it go on from before the stretch
                action = ("loop", "")                       # again and again: end the thinking or the reply
            if action[0] == "loop" and SENSORS and think_at is None and stats["loop_sensed"] == 0:
                stats["loop_sensed"] += 1
                stats["sensors"] += 1
                n = len(action[1])
                reply = reply[:len(reply) - n]                 # keep one copy of the repeated stretch
                sent = min(sent, len(reply))
                reply += ("" if reply.endswith("\n") else "\n") + f"{SENSOR_LABEL} the last {n:,} characters of " \
                    f"thinking repeat the {n:,} before them word for word.\n"
                yield ("reasoning", reply[sent:])
                sent = len(reply)
                t_cut = None
                continue
            if action[0] in ("loop", "close"):
                if action[0] == "loop":
                    stats["loops"] += 1
                    keep = len(reply) - len(action[1]) * 2             # keep one copy of the repeated stretch
                    if think_at is not None:
                        keep = max(keep, think_at + len(THINK_END))
                    reply = reply[:keep]
                else:
                    stats["think_closed"] += 1
                if think_at is not None or stats["loops"] > 2 or stats["think_closed"] > 2:
                    break                                   # a loop in the answer, or again and again: end it here
                sent = min(sent, len(reply))
                if sent < len(reply):
                    yield ("reasoning", reply[sent:])
                    sent = len(reply)
                reply += "\n" + THINK_END                 # close the thinking: what follows is the answer
                think_at = len(reply) - len(THINK_END)
                t_cut = None
                continue
            if action[0] == "call":
                end, obj = action[1], action[2]
                reply = reply[:end]
                if sent < end:
                    yield ("reasoning", reply[sent:end])
                    sent = end
                parts = []
                these = _calls_of(obj, schemas)
                for name, args in these:
                    stats["inline_calls"] += 1
                    if name == "recall":
                        stats["recalls"] += 1
                    if stats["inline_calls"] > max_calls:
                        parts.append(f"{name}: not run (more than {max_calls} memory lines in this reply)")
                        close_now = True
                        continue
                    res = await execute(name, args)
                    stats["by_tool"][name] = stats["by_tool"].get(name, 0) + 1
                    if SENSORS:
                        key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                        before = seen_calls.setdefault(key, [])
                        if before and all(r == res for r in before):
                            stats["sensors"] += 1
                            res = f"{res}\n{SENSOR_LABEL} this exact call has now been made {len(before) + 1} times " \
                                  f"in this reply, with the same response each time."
                        before.append(res.split(f"\n{SENSOR_LABEL}")[0])
                    parts.append(res if len(these) == 1 else f"{name}: {res}")
                    log.info("inline %s %s -> %d chars", name, json.dumps(args, ensure_ascii=False), len(res))
                    if name in schemas:
                        stats["client_calls"] += 1
                body_text = "\n".join(parts)
                own = all(n in OWN_TOOLS for n, _ in these)
                lab, end_lab = (LABEL, END_LABEL) if own else (TOOL_LABEL, TOOL_END_LABEL)
                injected = "\n" + lab + " " + body_text + ("\n" + end_lab if "\n" in body_text or always_end else "") + "\n"
                just_answered = True
            elif action[0] == "hold":                   # the thinking closed too early: drop the </think>
                stats["holds"] += 1
                if stats["hold_kind"] == "announce":
                    stats["announce_holds"] += 1
                reply = reply[:action[1]]
                injected = "" if reply.endswith("\n") else "\n"
                if stats["hold_kind"] == "keep":
                    stats["holds"] -= 1                 # not one of the memory holds
                    stats["kept_open"] += 1
                    if stats["keep_text"]:
                        head, sep, tail = stats["keep_text"].rpartition("\n")
                        if sep and tail.startswith("{"):    # the text ends by opening a call line: detection starts
                            injected += head.rstrip("\n") + "\n"   # there, and the model writes the rest of it
                            scan_from = len(reply) + len(injected)
                            injected += tail
                        else:
                            injected += stats["keep_text"].rstrip("\n") + "\n"
                if stats["hold_kind"] == "require":
                    stats["require_holds"] += 1
                    scan_from = len(reply) + len(injected)
                    injected += '{"%s": "' % require_tool
                if (stats["hold_kind"] == "first" and stats["holds"] == INLINE_MAX_HOLDS and stats["recalls"] == 0) \
                        or (stats["hold_kind"] == "announce" and stats["announce_holds"] >= 2):
                    # the last hold on a new user message with still no search: the line is opened for it, and the
                    # model writes what it looks for
                    scan_from = len(reply) + len(injected)
                    injected += RECALL_OPENER
            else:                                       # it wrote the answer line itself: cut it, let it go on
                stats["fabricated"] += 1
                reply = reply[:action[1]]
                injected = "" if reply.endswith("\n") else "\n"
                if stats["fabricated"] > 8:             # it keeps answering itself: let the text stand
                    injected = LABEL
            reply += injected
            if injected:
                yield ("reasoning", reply[sent:])
                sent = len(reply)
            think_at = None
            if close_now:                                   # the line limit was passed: the thinking ends here
                reply += THINK_END
                think_at = len(reply) - len(THINK_END)
                just_answered = False
    finally:
        await client.aclose()
    if think_at is None:                                # ended while thinking (budget or a stop)
        if sent < len(reply):
            yield ("reasoning", reply[sent:])
        reasoning, raw = reply, ""
    else:
        reasoning = reply[:think_at]
        raw = reply[think_at + len(THINK_END):]
    lead = len(raw) - len(raw.lstrip("\n"))
    stop_at = raw.find(CALL_OPEN)
    visible_end = stop_at if stop_at >= 0 else len(raw)
    if visible_end > max(content_sent, lead):           # the held-back tail of the answer
        yield ("content", raw[max(content_sent, lead):visible_end])
    calls = parse_tool_calls(raw[stop_at:], tools) if stop_at >= 0 else []
    if RAW_LOG:
        try:
            with open(RAW_LOG, "a") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "stats": stats, "reply": reply},
                                   ensure_ascii=False) + "\n")
        except OSError:
            pass
    # a memory tool written as an ordinary call after the thinking is run here, not handed to a client that lacks it
    for c in [c for c in calls if memory and c["function"]["name"] in OWN_TOOLS]:
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        res = await execute(c["function"]["name"], args)
        stats["inline_calls"] += 1
        log.info("inline (after thinking) %s %s -> %d chars", c["function"]["name"], json.dumps(args), len(res))
    calls = [c for c in calls if c["function"]["name"] not in OWN_TOOLS]
    # ... and a memory JSON line written inside a tool call (the call's name is the JSON itself)
    known = {(t.get("function") or {}).get("name") for t in tools}
    kept = []
    for c in calls:
        whole = c["function"]["name"] + " " + c["function"]["arguments"]
        if c["function"]["name"] not in known and CALL_RE.search(whole):
            found = _complete_call(whole)
            if found and found[0] != "open":
                for name, args in _calls_of(found[2]):
                    res = await execute(name, args)
                    stats["inline_calls"] += 1
                    log.info("inline (in a tool call) %s %s -> %d chars", name, json.dumps(args), len(res))
                continue
        kept.append(c)
    calls = kept
    yield ("end", {"finish_reason": "tool_calls" if calls else (finish or "stop"), "tool_calls": calls,
                   "reasoning": reasoning, "content": raw[lead:visible_end], "stats": stats})
