"""Scripted-backend tests for inline_tools.run (2026-12-06): each case is a function of the prompt so far that
returns what the "model" writes next; the transport streams it back the way Basalt's /v1/completions does."""
import asyncio, json, logging, os, sys
import httpx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import inline_tools as it
from manage import detect_repetition  # noqa: E402

log = logging.getLogger("t")


def transport(script):
    def handler(request):
        body = json.loads(request.content)
        text, finish = script(body["prompt"])
        chunks = [text[i:i + 7] for i in range(0, len(text), 7)]
        lines = [f'data: {json.dumps({"choices": [{"text": c, "finish_reason": None}]})}\n\n' for c in chunks]
        lines.append(f'data: {json.dumps({"choices": [{"text": "", "finish_reason": finish}]})}\n\n')
        lines.append("data: [DONE]\n\n")
        return httpx.Response(200, content="".join(lines).encode())
    return httpx.MockTransport(handler)


CALLS = []


async def execute(name, args):
    CALLS.append((name, args))
    if name == "move":
        return f"moved {args.get('direction')}; wall ahead"
    if name == "inline_mode":
        return "inline mode " + ("on" if args["on"] else "off") + " from your next reply"
    if name == "recall":
        return "- [t1] q1\n  fact one\n- [t2] q2\n  fact two"
    return f"{name} done"


def run(script, tools=None, messages=None, inline_client_tools=(), **kw):
    body = {"messages": messages or [{"role": "user", "content": "do it"}], "tools": tools or []}
    async def go():
        out = []
        async for ev in it.run(body, "http://x", "m", execute, log, detect_repetition, transport(script),
                               inline_client_tools=inline_client_tools, **kw):
            out.append(ev)
        return out
    evs = asyncio.run(go())
    end = evs[-1][1]
    return "".join(v for k, v in evs if k == "reasoning"), "".join(v for k, v in evs if k == "content"), end


def reply_of(prompt):
    return prompt.rsplit("<|im_start|>assistant\n<think>", 1)[1]


def test_call_answered_and_end_label():
    def script(p):
        r = reply_of(p)
        if "MEMORY RESPONSE" not in r:
            return 'Look it up.\n{"recall": "x"} and more text that is dropped', "stop"
        return "Got it.</think>The answer.", "stop"
    reasoning, content, end = run(script)
    assert '{"recall": "x"}\nMEMORY RESPONSE: - [t1] q1' in reasoning
    assert "fact two\nEND OF MEMORY RESPONSE\n" in reasoning and "dropped" not in reasoning
    assert content == "The answer." and end["stats"]["inline_calls"] == 1


def test_list_continuation_is_cut():
    n = {"k": 0}
    def script(p):
        r = reply_of(p)
        if "MEMORY RESPONSE" not in r:
            return '{"recall": "x"}', "stop"
        n["k"] += 1
        if n["k"] == 1:
            return "- [t3] q3\n  invented", "stop"
        return "Done.</think>ok", "stop"
    reasoning, content, end = run(script)
    assert "invented" not in reasoning and end["stats"]["fabricated"] == 1 and content == "ok"


def test_loop_in_thinking_closes_it():
    def script(p):
        r = reply_of(p)
        if r.rstrip().endswith("</think>"):
            return "Answer after loop.", "stop"
        return "Start. " + "I keep saying this same thing again. " * 40, "length"
    reasoning, content, end = run(script)
    assert end["stats"]["loops"] == 1 and content == "Answer after loop."
    assert reasoning.count("I keep saying this same thing again.") < 40


def test_reply_ending_inside_thinking_is_closed():
    def script(p):
        r = reply_of(p)
        if r.endswith("</think>"):
            return "Final words.", "stop"
        return "All in the thinking.", "stop"
    reasoning, content, end = run(script, messages=[{"role": "user", "content": "hi"},
                                                    {"role": "assistant", "content": "x"},
                                                    {"role": "tool", "content": "r"}])
    assert end["stats"]["closed"] == 1 and content == "Final words."


def test_json_line_inside_tool_call_runs_as_memory():
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object",
              "properties": {"path": {"type": "string"}}}}}]
    def script(p):
        if "MEMORY RESPONSE" in reply_of(p):
            return '</think><tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>', "stop"
        return ('</think><tool_call>\n<function={"recall": "k-7 pins"}>\n</function>\n</tool_call>'
                '<tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>', "stop")
    reasoning, content, end = run(script, tools=tools,
                                  messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                            {"role": "tool", "content": "z"}])
    names = [c["function"]["name"] for c in end["tool_calls"]]
    assert names == ["write_file"] and end["stats"]["inline_calls"] == 1 and end["stats"]["moved"] == 1
    assert '{"recall": "k-7 pins"}\nMEMORY RESPONSE:' in reasoning


def test_quoted_label_is_not_cut():
    def script(p):
        r = reply_of(p)
        return 'Earlier turns show "MEMORY RESPONSE: lines". Fine.</think>ok', "stop"
    reasoning, content, end = run(script, messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                    {"role": "tool", "content": "z"}])
    assert end["stats"]["fabricated"] == 0 and "lines" in reasoning and content == "ok"


def test_first_hold_then_opener():
    def script(p):
        r = reply_of(p)
        if r.endswith('{"recall": "'):
            return 'the pins"} then', "stop"
        if "MEMORY RESPONSE" in r:
            return "Now I know.</think>done", "stop"
        return "No need to search.</think>early", "stop"
    reasoning, content, end = run(script)
    assert end["stats"]["holds"] == 2 and end["stats"]["inline_calls"] == 1 and content == "done"
    assert '{"recall": "the pins"}' in reasoning


def test_unclosed_json_call_does_not_swallow_the_next():
    tools = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object", "properties": {}}}}]
    def script(p):
        if "MEMORY RESPONSE" in reply_of(p):
            return '</think><tool_call>\n<function=list_dir>\n</function>\n</tool_call>', "stop"
        return ('</think><tool_call>\n<function={"recall": "Dana K-7 request"}>\n'
                '<tool_call>\n<function=list_dir>\n</function>\n</tool_call>', "stop")
    _, _, end = run(script, tools=tools, messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                   {"role": "tool", "content": "z"}])
    assert [c["function"]["name"] for c in end["tool_calls"]] == ["list_dir"] and end["stats"]["inline_calls"] == 1


def test_bare_json_in_call_runs():
    tools = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object", "properties": {}}}}]
    def script(p):
        if "MEMORY RESPONSE" in reply_of(p):
            return '</think><tool_call>\n<function=list_dir>\n</function>\n</tool_call>', "stop"
        return ('</think><tool_call>\n{"recall": "pins"}\n</tool_call><tool_call>\n<function=list_dir>\n</function>\n</tool_call>', "stop")
    _, _, end = run(script, tools=tools, messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                   {"role": "tool", "content": "z"}])
    assert [c["function"]["name"] for c in end["tool_calls"]] == ["list_dir"] and end["stats"]["inline_calls"] == 1


def test_stop_inside_thinking_before_any_search_is_held():
    def script(p):
        r = reply_of(p)
        if r.endswith('{"recall": "'):
            return 'pins"}', "stop"
        if "MEMORY RESPONSE" in r:
            return "Known now.</think>done", "stop"
        return "I will just answer here without looking.", "stop"
    reasoning, content, end = run(script)
    assert end["stats"]["holds"] == 2 and end["stats"]["inline_calls"] == 1 and end["stats"]["closed"] == 0
    assert content == "done"


def test_late_memory_line_after_visible_text_is_moved():
    def script(p):
        r = reply_of(p)
        if "MEMORY RESPONSE" in r:
            return "Fine.</think>final", "stop"
        return 'Thinking.</think>Let me check.\n<tool_call>\n<function={"recall": "pins"}>\n</function>\n</tool_call>', "stop"
    reasoning, content, end = run(script, messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                    {"role": "tool", "content": "z"}])
    assert end["stats"]["moved"] == 1 and end["tool_calls"] == [] and content.endswith("final")


def test_announced_search_is_held_then_opened():
    def script(p):
        r = reply_of(p)
        if r.endswith('{"recall": "'):
            return 'pins"}', "stop"
        n = r.count("MEMORY RESPONSE:")
        if n == 0:
            return '{"recall": "site"}', "stop"
        if n == 1:
            return "Now let me search for the pins.</think>early", "stop"
        return "Have it all.</think>done", "stop"
    reasoning, content, end = run(script)
    st = end["stats"]
    assert st["announce_holds"] == 2 and st["inline_calls"] == 2 and content == "done", st
    assert '{"recall": "pins"}' in reasoning


def test_word_salad_is_cut_and_resumed():
    n = {"k": 0}
    def script(p):
        r = reply_of(p)
        n["k"] += 1
        if n["k"] == 1:
            return "Planning the files. " + " ".join(f"word{i} thing" for i in range(80)), "stop"
        return "Back on track.</think>done", "stop"
    reasoning, content, end = run(script, messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                    {"role": "tool", "content": "z"}])
    assert end["stats"]["salad"] == 1 and content == "done"
    assert "word79" not in end["reasoning"] and "Planning the files.Back on track." in end["reasoning"], end["reasoning"]


def test_journal_write_does_not_count_as_a_search():
    def script(p):
        r = reply_of(p)
        if r.endswith('{"recall": "'):
            return 'pins"}', "stop"
        if "MEMORY RESPONSE: - [t1]" in r:
            return "Found.</think>done", "stop"
        if "MEMORY RESPONSE" in r:
            return "Noted, writing now.</think>early", "stop"
        return '{"journal_write": "starting the task"}', "stop"
    reasoning, content, end = run(script)
    st = end["stats"]
    assert st["recalls"] == 1 and st["holds"] == 2 and content == "done", st


def test_salad_cools_sampling():
    seen = []
    n = {"k": 0}
    def script(p):
        n["k"] += 1
        if n["k"] == 1:
            return "Plan. " + " ".join(f"w{i} x" for i in range(120)), "stop"
        return "Ok.</think>done", "stop"
    def handler_wrap(script):
        def recording(p):
            return script(p)
        inner = transport(recording)
        async def h(req):
            seen.append(json.loads(req.content).get("temperature"))
            return await inner.handle_async_request(req)
        return httpx.MockTransport(h)
    body = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                         {"role": "tool", "content": "z"}], "tools": []}
    async def go():
        return [ev async for ev in it.run(body, "http://x", "m", execute, log, detect_repetition, handler_wrap(script))]
    asyncio.run(go())
    assert seen[0] is None and seen[-1] == 0.6, seen


MOVE = [{"type": "function", "function": {"name": "move", "parameters": {"type": "object",
         "properties": {"direction": {"type": "string"}}, "required": ["direction"]}}}]
AFTER_TOOL = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, {"role": "tool", "content": "z"}]


def test_client_tool_runs_inline_with_bare_value():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "TOOL RESPONSE" in r:
            return "Wall, so stop.</think>stopped", "stop"
        return 'Step.\n{"move": "forward"}\nignored', "stop"
    reasoning, content, end = run(script, tools=MOVE, messages=AFTER_TOOL, inline_client_tools=("move",))
    assert ("move", {"direction": "forward"}) in CALLS and end["stats"]["client_calls"] == 1
    assert "TOOL RESPONSE: moved forward; wall ahead" in reasoning and content == "stopped" and not end["tool_calls"]


def test_client_tool_not_inline_without_executor():
    CALLS.clear()
    def script(p):
        return 'Step.\n{"move": "forward"}\nthen.</think>ok', "stop"
    reasoning, content, end = run(script, tools=MOVE, messages=AFTER_TOOL)
    assert not any(n == "move" for n, _ in CALLS) and end["stats"]["client_calls"] == 0


def test_inline_mode_line():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "MEMORY RESPONSE" in r:
            return "Done.</think>ok", "stop"
        return 'Long writing next.\n{"inline_mode": false}', "stop"
    reasoning, content, end = run(script, messages=AFTER_TOOL)
    assert ("inline_mode", {"on": False}) in CALLS and "MEMORY RESPONSE: inline mode off" in reasoning


def test_prefill_opens_the_first_call_and_examples_can_be_left_out():
    CALLS.clear()
    prompts = []
    def script(p):
        prompts.append(p)
        r = reply_of(p)
        if "TOOL RESPONSE" in r:
            return "Wall, so stop.</think>stopped", "stop"
        assert r == 'Sensors first.\n{"move": '        # the model goes on from the opened line
        return '"forward"}\nignored', "stop"
    reasoning, content, end = run(script, tools=MOVE, messages=AFTER_TOOL, inline_client_tools=("move",),
                                  examples=[], prefill='Sensors first.\n{"move": ')
    assert ("move", {"direction": "forward"}) in CALLS and end["stats"]["prefill"] == len('Sensors first.\n{"move": ')
    assert reasoning.startswith('Sensors first.\n{"move": "forward"}\nTOOL RESPONSE: moved forward') and content == "stopped"
    assert "bakery" not in prompts[0]



RUN_TOOL = [{"type": "function", "function": {"name": "run", "description": "run code",
             "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]


def _events(script, **kw):
    body = {"messages": [{"role": "user", "content": "write f"}], "tools": RUN_TOOL}
    async def go():
        return [ev async for ev in it.run(body, "http://x", "m", execute, log, detect_repetition, transport(script),
                                          inline_client_tools=("run",), memory=False, **kw)]
    return asyncio.run(go())


def test_require_tool_holds_the_thinking_open_until_a_run():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "TOOL RESPONSE" in r:
            return "It works.</think>```python\ndef f(): return 1\n```", "stop"
        if r.endswith('{"run": "'):
            return 'def f(): return 1\\nprint(f())"}', "stop"
        return "I will test it.</think>```python\ndef f(): return 1\n```", "stop"
    evs = _events(script, require_tool="run")
    end = evs[-1][1]
    assert CALLS == [("run", {"code": "def f(): return 1\nprint(f())"})], CALLS
    assert end["stats"]["require_holds"] == 1 and end["stats"]["by_tool"] == {"run": 1}, end["stats"]


def test_made_up_response_in_the_answer_reopens_the_thinking():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "TOOL RESPONSE: run done" in r:
            return "Good.</think>```python\ndef f(): return 1\n```", "stop"
        if r.endswith("Let me check.\n"):
            return '{"run": "f()"}', "stop"
        return "Done thinking.</think>Let me check.\n\nTOOL RESPONSE: 1\n```python\ndef f(): return 1\n```", "stop"
    evs = _events(script, reopen_on_answer_label=True)
    content, resets = "", 0
    for k, v in evs:
        if k == "reset_content":
            content, resets = "", resets + 1
        elif k == "content":
            content += v
    end = evs[-1][1]
    reasoning = "".join(v for k, v in evs if k == "reasoning")
    assert CALLS == [("run", {"code": "f()"})], CALLS
    assert "TOOL RESPONSE: 1" not in content and "Let me check." in reasoning, (content, reasoning)
    assert content.strip().startswith("```python"), content
    assert end["stats"]["reopened"] == 1, end["stats"]

def test_keep_open_writes_the_event_and_the_thinking_goes_on():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "SENSOR: the shift goes on" in r and "TOOL RESPONSE" in r:
            return "Second load done.</think>Status: working.", "stop"
        if "SENSOR: the shift goes on" in r:
            return '{"run": "load()"}', "stop"
        return "First load done.</think>All done here.", "stop"
    left = [1]
    def keep(reply):
        if left[0]:
            left[0] -= 1
            return "SENSOR: the shift goes on."
        return None
    evs = _events(script, keep_open=keep)
    end = evs[-1][1]
    reasoning = "".join(v for k, v in evs if k == "reasoning")
    assert "First load done.\nSENSOR: the shift goes on.\n" in reasoning, reasoning
    assert "All done here." not in reasoning and "</think>" not in reasoning, reasoning
    assert CALLS == [("run", {"code": "load()"})], CALLS
    assert end["stats"]["kept_open"] == 1 and end["stats"]["holds"] == 0, end["stats"]
    assert end["content"].strip() == "Status: working.", end["content"]


def test_keep_open_text_can_open_the_next_call_line():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "TOOL RESPONSE" in r:
            return "Loaded.</think>Status: working.", "stop"
        if r.endswith('{"'):                           # the harness opened the line: the model writes the rest
            return 'run": "load()"}', "stop"
        return "Start with a load.</think>Done.", "stop"
    left = [1]
    def keep(reply):
        if left[0]:
            left[0] -= 1
            return 'SENSOR: the shift goes on.\n{"'
        return None
    evs = _events(script, keep_open=keep)
    end = evs[-1][1]
    reasoning = "".join(v for k, v in evs if k == "reasoning")
    assert 'Start with a load.\nSENSOR: the shift goes on.\n{"run": "load()"}' in reasoning, reasoning
    assert CALLS == [("run", {"code": "load()"})], CALLS
    assert end["stats"]["kept_open"] == 1 and end["content"].strip() == "Status: working.", end


def test_max_calls_raised_lets_a_long_reply_run_every_line():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        n = r.count("TOOL RESPONSE")
        if n >= 40:
            return "All loaded.</think>Done.", "stop"
        return '{"run": "load(%d)"}' % n, "stop"
    end = _events(script, max_calls=1000)[-1][1]
    assert len(CALLS) == 40 and end["stats"]["inline_calls"] == 40, (len(CALLS), end["stats"])
    CALLS.clear()
    end = _events(script)[-1][1]                       # the default still stops at INLINE_MAX_CALLS
    assert len(CALLS) == it.INLINE_MAX_CALLS, len(CALLS)


def test_keep_open_off_by_default_closes_as_before():
    CALLS.clear()
    def script(p):
        return "Done.</think>All done here.", "stop"
    end = _events(script)[-1][1]
    assert end["stats"]["kept_open"] == 0 and end["content"].strip() == "All done here.", end


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
