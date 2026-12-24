"""asmc_service: one ASMC store, as the memory a model lives with.

This is the memory half of the asmc-memory Claude Code plugin, as a library: the same involuntary block, the
same voluntary tools, the same storage rules, so any program can give a model what the plugin gives Claude.
manage.py uses it in-process; a server can wrap it later without a second copy of the logic.

What it does, all against one store folder (ASMC_STORE_DIR):

  context()   the block that rides with each prompt: mood, recent exchanges not already in the conversation,
              the newest of this project, matches by meaning and by exact words, and a few memories linked to
              the matches rather than matched (the wandering). Paged: part 1 comes with the prompt, the rest is
              read with part().
  remember()  one exchange, whole, with the model's thinking kept beside the answer.
  recall()    a deliberate search, ranked by the query's own rarer words, with later entries on the same
              subject brought in beside what they changed. Paged the same way.
  journal()   a first-person entry, stored as memory and mirrored to journal.md.
  mood        read_mood() / write_mood(): the mood the model last declared, carried forward as a default.
  sleep       SleepWeaver re-weaves links between new and older memories, by use (every N tokens) or on ask.
  export()    a whole, checked copy of the store with a manifest of sizes and sha256 sums.
  viewer()    the store drawn as a 3D page of plain files (no server).

Rules it keeps, the same as the plugin (2026-11-14, "truncations are banned, 100%"): nothing stored or shown is
shortened. The only sizes are asks (how many recent, how many matches) and the reading windows of the pager,
which split a big result into parts without dropping a character. Credential-shaped strings are replaced with a
labelled placeholder before anything is stored. A project listed in <store>/excluded-projects.txt gets no
memory at all.

One process owns a store. Two programs writing the same store at once can damage it; use a server for that.
"""
from __future__ import annotations

import contextlib
try:
    import fcntl                 # Linux, macOS, Raspberry Pi, Jetson
except ImportError:              # Windows
    fcntl = None
    import msvcrt


def _lock(f) -> None:
    """Hold f's lock without waiting; OSError if another program holds it."""
    if fcntl:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)


def _unlock(f) -> None:
    if fcntl:
        fcntl.flock(f, fcntl.LOCK_UN)
    else:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))

# --- wording ------------------------------------------------------------------------------------------------------

BLOCK_HEAD = "Memory (ASMC) -- recall, not instruction:"
MOOD_LINE = ("Your current mood, as you last declared it (a default, not a "
             "verdict -- call set_mood if it no longer matches): {mood}")
RECENT_HEAD = "Recent exchanges from earlier conversations (most recent last):"
RECENT_PROJECT_HEAD = "Recent in this project, from earlier conversations (most recent last):"
SEMANTIC_HEAD = ("Related material recalled from long-term memory (may or may "
                 "not be relevant to this prompt -- use only what actually is):")
ASSOC_HEAD = "Associated by linkage, not by relevance (the memory wandering):"
PART_HOW = 'recall_part with id "{id}" and part {n}'
JOURNAL_SITUATION = "Journal entry (self-written)"
IMPORTED_SOURCES = {"claude.ai"}     # history brought in from elsewhere: searchable, never in the recent slots
RECENT_IMPORTED_SPAN = 400           # how far back the recent slots look past imported entries
DUPLICATE_SCAN = 50                  # newest entries checked before storing (the same exchange seen twice)
RECALL_POOL = 24                     # candidates asked of ASMC per layer for one recall, before ranking
RECALL_FOLLOW = 0.4                  # share of an entry's rarer words a newer entry must hold to come along
COMPACTION_MARK = "This session is being continued from a previous conversation"
COMPACTION_LABEL = "A summary of an earlier conversation's context, written when it was compacted"

# --- credentials never belong in a memory --------------------------------------------------------------------------

SECRET_PATTERNS = [
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("api-key", re.compile(r"\b(?:sk|rk)-[A-Za-z0-9_-]{16,}")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("bearer-token", re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{20,}")),
    ("secret-assignment", re.compile(r"(?i)\b((?:password|passwd|pwd|api[_-]?key|secret|token|access[_-]?key)\s*[=:]\s*['\"]?)[^\s'\",;]{8,}")),
]


def scrub(text: str) -> str:
    """Replace credential-shaped strings with a labelled placeholder; the words around them stay."""
    if not text:
        return text
    for kind, rx in SECRET_PATTERNS:
        if rx.groups:
            text = rx.sub(lambda m, k=kind: f"{m.group(1)}[redacted:{k}]", text)
        else:
            text = rx.sub(f"[redacted:{kind}]", text)
    return text


# --- small utilities -----------------------------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_ts(value) -> float:
    if not value or not isinstance(value, str):
        return 0.0
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def when_of(entry: dict) -> str:
    """When it happened: `occurred` (set on import) or the store time."""
    meta = entry.get("metaDataTag") or {}
    return meta.get("occurred") or entry.get("timeDate") or ""


def interleave(*layers):
    """Alternate entries from each layer (long-term first), so neither layer is starved when a list is clipped."""
    out = []
    for i in range(max((len(layer) for layer in layers), default=0)):
        for layer in layers:
            if i < len(layer):
                out.append(layer[i])
    return out


def entry_key(e: dict):
    """One memory, by identity. Two memories with the same words are two memories, not one."""
    meta = e.get("metaDataTag") or {}
    if meta.get("ltm_id") is not None:
        return ("id", meta["ltm_id"])
    return ("text", (e.get("inputText") or "").strip(), e.get("timeDate") or "")


def with_reasoning(reply: str, reasoning: str) -> str:
    """The deciding moment usually happens in the thinking, and the answer often only says what was done; the
    thinking is stored whole beside the answer, so the why survives with the what."""
    reply = (reply or "").strip()
    reasoning = (reasoning or "").strip()
    if not reasoning:
        return reply
    return f"{reply}\n\n[thinking]\n{reasoning}".strip()


_TERM_RE = re.compile(r"[a-z0-9]+(?:[-.'][a-z0-9]+)*")
_STOP = set("a an the of to in on at for and or is are was were be by with what which who when where how did do does "
            "we our my i you your it its this that these those from as about any all".split())


def _entry_terms(e: dict) -> set:
    return {t for t in _TERM_RE.findall(((e.get("inputText") or "") + " " + (e.get("responseText") or "")).lower())
            if t not in _STOP}


def rank_by_query_terms(query: str, entries: list) -> list:
    """Order candidates by how many of the query's words they hold, each weighted by how rare it is in the pool.
    ASMC's own order breaks ties and adds a small prior, so a query with no telling words keeps ASMC's ranking."""
    q = [t for t in _TERM_RE.findall(query.lower()) if t not in _STOP]
    if not q or not entries:
        return entries
    texts = [set(_TERM_RE.findall(((e.get("inputText") or "") + " " + (e.get("responseText") or "")).lower()))
             for e in entries]
    n = len(texts)
    idf = {t: math.log((n + 1) / (1 + sum(t in tx for tx in texts))) for t in set(q)}
    scored = []
    for i, (e, tx) in enumerate(zip(entries, texts)):
        lexical = sum(idf[t] for t in set(q) if t in tx)
        scored.append((lexical + 0.5 / (1 + i), -i, e))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [e for _, _, e in scored]


def later_on_same_subject(shown: list, pool: list) -> list:
    """For each shown entry, the newer entries of the pool holding most of its rarer words, oldest first: a value
    changed later is usually said in other words, so the change is brought in beside what it changes."""
    texts = [_entry_terms(e) for e in pool]
    n = len(texts)
    df = {}
    for tx in texts:
        for t in tx:
            df[t] = df.get(t, 0) + 1

    def idf(t):
        return math.log((n + 1) / (1 + df.get(t, 0)))

    out = []
    for a in shown:
        ta = _entry_terms(a)
        wa = sum(idf(t) for t in ta) or 1e-9
        when = when_of(a)
        follow = [b for b, tb in zip(pool, texts)
                  if b is not a and when_of(b) > when and sum(idf(t) for t in ta & tb) / wa >= RECALL_FOLLOW]
        out.append(sorted(follow, key=when_of))
    return out


def block_items(blocks) -> list:
    """[(heading, lines), ...] -> items (one per memory; a heading rides with its section's first line)."""
    items = [BLOCK_HEAD]
    for head, lines in blocks:
        if lines:
            items.append("\n" + head + "\n" + lines[0])
            items.extend(lines[1:])
        else:
            items.append("\n" + head)
    return items


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lmdb_entries(path: str) -> int:
    import lmdb  # noqa: WPS433
    env = lmdb.open(path, readonly=True, lock=False, subdir=True, max_dbs=0)
    try:
        return env.stat()["entries"]
    finally:
        env.close()


def _as_list(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return None
    return v if isinstance(v, (list, tuple)) else None


class StoreBusy(RuntimeError):
    """The store is open in another process."""


# --- the service ---------------------------------------------------------------------------------------------------

class MemoryService:
    """Owns the one ASMC instance of a store; every call that touches it is serialised by one lock."""

    EXPORT_SKIP = {"venv", "nltk_data", "daemon.json", "daemon.pid", "daemon.lock", "daemon.log", "__pycache__",
                   "viewer"}

    def __init__(self, store_dir: str | None = None, asmc_path: str | None = None, log=None,
                 block_chars: int = 90000, recall_chars: int = 45000):
        self.store = os.path.abspath(os.path.expanduser(store_dir or os.environ.get("ASMC_STORE_DIR")
                                                        or os.path.join(HERE, "memory")))
        os.environ["ASMC_STORE_DIR"] = self.store          # the library reads this
        os.environ.setdefault("ASMC_OVERLAP_HITS", "3")    # the word channel's ask, as the minds run it
        os.makedirs(self.store, exist_ok=True)
        self._log = log or (lambda msg: None)
        # One owner per store. The same lock file the asmc-memory plugin's daemon holds, so neither can open a
        # store the other has open: two writers on one FAISS index and LMDB is how memories get damaged.
        self._owner = open(os.path.join(self.store, "daemon.lock"), "w")
        try:
            _lock(self._owner)
        except OSError:
            self._owner.close()
            raise StoreBusy(f"{self.store} is open in another program (its daemon.lock is held); "
                            "stop that program, or use a copy of the store")
        asmc_path = asmc_path or os.environ.get("ASMC_PATH") or os.path.join(HERE, "asmc")
        if asmc_path not in sys.path:
            sys.path.insert(0, asmc_path)
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            from ASMC_API import create_memory  # noqa: WPS433
            self.mem = create_memory()
        self.lock = threading.Lock()
        self.set_windows(block_chars, recall_chars)
        self.mood_file = os.path.join(self.store, "mood.json")
        self.settings = self._read_settings()
        # The mind that wrote the entries that carry no mind tag (an older store, or one mind's export).
        self.default_mind = (self.settings.get("default_mind") or os.environ.get("ASMC_DEFAULT_MIND") or "").strip() or None
        self.journal_file = os.path.join(self.store, "journal.md")
        self.exclude_file = os.path.join(self.store, "excluded-projects.txt")
        self.sleep_due_file = os.path.join(self.store, "sleep_due.json")
        self.viewer_dir = os.path.join(self.store, "viewer")
        self._exclude_cache = {"mtime": None, "prefixes": []}
        self._last_direct_pos = None
        self._due_lock = threading.Lock()
        self.sleep_state = {"running": False, "started": None, "finished": None, "batches": 0, "line": "",
                            "error": ""}
        self._shutdown = False
        self._drain_overflow()
        self._log("store opened: " + self.store)

    # -- reading windows ------------------------------------------------------------------------------------------

    def set_windows(self, block_first: int, rest: int) -> None:
        """How much one reading may hold: block_first for part 1 of a block (it rides with the prompt), rest for
        every part read through a tool (a recall result, later parts of a block). Bigger results come in parts;
        joined, the parts are the result character for character."""
        self.block_first = max(2000, int(block_first))
        self.recall_chars = max(2000, int(rest))
        self.mem.set_window("block", self.recall_chars, how=PART_HOW, noun=("entry", "entries"),
                            first=self.block_first)
        self.mem.set_window("recall", self.recall_chars, how=PART_HOW)

    # -- internals ------------------------------------------------------------------------------------------------

    def _quiet(self, fn, *args, **kwargs):
        with self.lock, contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)

    def _add(self, **kwargs) -> None:
        """Store one experience and write the short-term file straight after, under the same lock, so the file
        on disk never names an entry that is already in long-term memory."""
        with self.lock, contextlib.redirect_stdout(io.StringIO()):
            self.mem.add_experience(**kwargs)
            self.mem._mm._stm._checkpoint()  # noqa: SLF001

    def _ltm_has(self, entry: dict) -> bool:
        key = (entry.get("inputText") or "", entry.get("timeDate") or "")
        with self.mem._mm._ltm._env.begin() as txn:  # noqa: SLF001
            for k, v in txn.cursor():
                if not k.isdigit():
                    continue
                try:
                    m = json.loads(v)
                except ValueError:
                    continue
                if (m.get("inputText") or "", m.get("timeDate") or "") == key:
                    return True
        return False

    def _drain_overflow(self) -> None:
        """A short-term file left by an unclean death can hold more than the window allows; promote the extras
        (skipping any long-term memory already holds) and write a clean file."""
        stm = self.mem._mm._stm  # noqa: SLF001
        ltm = self.mem._mm._ltm  # noqa: SLF001
        promoted = skipped = 0
        with self.lock, contextlib.redirect_stdout(io.StringIO()):
            while stm.count() > stm.STM_MAX:
                oldest = stm.pop_oldest()
                if oldest is None:
                    break
                if self._ltm_has(oldest):
                    skipped += 1
                else:
                    ltm.addMemory(oldest)
                    promoted += 1
            if promoted or skipped:
                stm._checkpoint()
        if promoted or skipped:
            self._log(f"short-term window drained on open: promoted={promoted} already_in_ltm={skipped}")

    def excluded_prefixes(self) -> list:
        try:
            mtime = os.path.getmtime(self.exclude_file)
        except OSError:
            return []
        if self._exclude_cache["mtime"] != mtime:
            prefixes = []
            with open(self.exclude_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        prefixes.append(line.rstrip("/"))
            self._exclude_cache.update(mtime=mtime, prefixes=prefixes)
        return self._exclude_cache["prefixes"]

    def is_excluded(self, project: str) -> bool:
        project = (project or "").rstrip("/")
        return bool(project) and any(project == p or project.startswith(p + "/")
                                     for p in self.excluded_prefixes() if p)

    @staticmethod
    def _in_context(entry: dict, in_context: set, session: str, cutoff: float) -> bool:
        """Already in the model's context: its prompt is one of the conversation's own messages, or the same
        session stored it after the conversation's window began. Journal entries are always fair game."""
        meta = entry.get("metaDataTag") or {}
        if meta.get("entry_type") == "journal":
            return False
        if in_context and (entry.get("inputText") or "").strip() in in_context:
            return True
        if session and meta.get("session") == session and cutoff:
            return parse_ts(when_of(entry)) >= cutoff
        return False

    # -- minds: who wrote what -----------------------------------------------------------------------------------

    def _read_settings(self) -> dict:
        try:
            with open(os.path.join(self.store, "store.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def mind_of(self, e: dict) -> str | None:
        """The mind that wrote an entry: its own tag, else the store's default mind. Nothing stored is rewritten."""
        return (e.get("metaDataTag") or {}).get("mind") or self.default_mind

    @staticmethod
    def _speaker(author: str | None, me: str | None):
        """("You", None) for the reader's own words, ("You", role) for its subagents, (author, None) for another
        mind's. With no reader or no author named, every entry reads as the reader's own, as in a one-mind store."""
        if not author or not me or author == me:
            return "You", None
        if author.startswith(me + "/"):
            return "You", author[len(me) + 1:]
        return author, None

    def format_entries(self, entries, seen: set, me: str | None = None) -> list:
        """Each memory once, by identity, and whole; each labelled with the mind that wrote it when that is not
        the reader."""
        lines = []
        for e in entries:
            situation = (e.get("inputText") or "").strip()
            response = (e.get("responseText") or "").strip()
            key = entry_key(e)
            if not situation or key in seen:
                continue
            seen.add(key)
            when = when_of(e)[:19].replace("T", " ")
            meta = e.get("metaDataTag") or {}
            who, role = self._speaker(self.mind_of(e), me)
            you = who if not role else f"You ({role})"
            if meta.get("entry_type") == "journal":
                if who == "You":
                    lines.append(f"- [{when}] Journal, in your own words{' (' + role + ')' if role else ''}:\n  {response}")
                else:
                    lines.append(f"- [{when}] Journal of {who}, in its own words:\n  {response}")
            elif COMPACTION_MARK in situation:
                lines.append(f"- [{when}] {COMPACTION_LABEL}:\n  {situation}\n  {you}: {response}")
            else:
                lines.append(f"- [{when}] User: {situation}\n  {you}: {response}")
        return lines

    def minds_in(self, entries) -> dict:
        """How many of these entries each mind wrote."""
        counts: dict = {}
        for e in entries:
            m = self.mind_of(e) or "unnamed"
            counts[m] = counts.get(m, 0) + 1
        return counts

    # -- the involuntary block ------------------------------------------------------------------------------------

    def context(self, query: str, project: str = "", recent_n: int = 8, l1: int = 5, l2: int = 6,
                project_recent: int = 3, associative: int = 3, include_mood: bool = True,
                in_context=None, session: str = "", exclude_after: str = "", mind: str | None = None) -> dict:
        """The block for one prompt. Its sizes are asks, never a character budget: every entry shown is whole.
        `mind` is the reader: its own words read as "You", every other mind's carry that mind's name."""
        if self.is_excluded(project):
            return {"text": None, "excluded": True, "recent": 0, "semantic": 0, "associative": 0}
        in_ctx = {t.strip() for t in (in_context or ()) if t and t.strip()}
        cutoff = parse_ts(exclude_after)
        seen: set = set()
        blocks = []

        if include_mood:
            mood, _ = self.read_mood(mind)
            if mood:
                blocks.append((MOOD_LINE.format(mood=mood), []))

        recent_all = self._quiet(self.mem.get_recent, max(recent_n * 4, 20) + RECENT_IMPORTED_SPAN)
        recent = [e for e in recent_all if not self._in_context(e, in_ctx, session, cutoff)
                  and (e.get("metaDataTag") or {}).get("source") not in IMPORTED_SOURCES][-recent_n:] if recent_n else []
        recent_lines = self.format_entries(recent, seen, mind)
        if recent_lines:
            blocks.append((RECENT_HEAD, recent_lines))

        if project and project_recent:
            proj_all = self._quiet(self.mem.get_recent, 500, metadata_filter={"platform": project})
            proj = [e for e in proj_all if not self._in_context(e, in_ctx, session, cutoff)
                    and entry_key(e) not in seen][-project_recent:]
            if not proj:
                cur = self._quiet(self.mem.get_platform_cursor, project)
                if cur and not self._in_context(cur, in_ctx, session, cutoff) and entry_key(cur) not in seen:
                    proj = [cur]
            proj_lines = self.format_entries(proj, seen, mind)
            others = {m: n for m, n in self.minds_in(proj_all).items() if mind and m != mind
                      and not m.startswith(mind + "/")}
            head = RECENT_PROJECT_HEAD
            if others:
                head += ("\nOther minds that have written in this project (entries among its last "
                         f"{len(proj_all)}): " + ", ".join(f"{m} ({n})" for m, n in
                                                          sorted(others.items(), key=lambda x: -x[1])))
            if proj_lines:
                blocks.append((head, proj_lines))
            elif others:               # its entries are already shown above; who else works here still matters
                blocks.append((head.split("\n", 1)[1], []))

        n_sem = n_assoc = 0
        if (query or "").strip():
            ctx = self._quiet(self.mem.get_context, query, layer1_count=l1, layer2_count=l2,
                              platform_tag=project or None)
            cands = [e for e in interleave(ctx["layer2"], ctx["layer1"])
                     if not self._in_context(e, in_ctx, session, cutoff)]
            sem_lines = self.format_entries(cands, seen, mind)
            if sem_lines:
                blocks.append((SEMANTIC_HEAD, sem_lines))
            n_sem = len(sem_lines)
            if associative > 0:
                assoc = [e for e in ctx.get("layer2_chain", [])
                         if not self._in_context(e, in_ctx, session, cutoff) and entry_key(e) not in seen]
                pick = random.sample(assoc, min(associative, len(assoc)))
                assoc_lines = self.format_entries(pick, seen, mind)
                if assoc_lines:
                    blocks.append((ASSOC_HEAD, assoc_lines))
                n_assoc = len(assoc_lines)

        if not blocks:
            return {"text": None, "recent": 0, "semantic": 0, "associative": 0}
        paged = self.mem.page(block_items(blocks), reader="block", kind="Memory block")
        return {"text": paged["text"], "recent": len(recent_lines), "semantic": n_sem, "associative": n_assoc,
                "chars": paged["chars"], "parts": paged["parts"], "id": paged["id"]}

    # -- storing --------------------------------------------------------------------------------------------------

    def _add_direct(self, situation: str, response: str, meta: dict) -> bool:
        """Imported history older than the window goes straight to long-term memory, so the window keeps holding
        what happened most recently. False when long-term memory already holds this exchange."""
        with self.lock, contextlib.redirect_stdout(io.StringIO()):
            mm = self.mem._mm  # noqa: SLF001
            with mm._lock:
                with mm._ltm._env.begin() as txn:
                    for k, v in txn.cursor():
                        if not k.isdigit():
                            continue
                        try:
                            m = json.loads(v)
                        except ValueError:
                            continue
                        if (m.get("inputText") or "") == situation and \
                                (m.get("metaDataTag") or {}).get("occurred") == meta.get("occurred"):
                            return False
                entry = mm._spatial.buildMemoryObject(inputText=situation, responseText=response,
                                                      prevPos=self._last_direct_pos, metaDataTag=meta)
                entry["linkedMemories"] = []
                mm._ltm.addMemory(entry)
                self._last_direct_pos = entry.get("responsePos")
                return True

    def remember(self, situation: str, response: str, metadata: dict | None = None, when: str = "",
                 reasoning: str = "") -> dict:
        """Store one exchange whole. `reasoning` (the model's thinking) is kept beside the answer."""
        meta = dict(metadata or {})
        if self.is_excluded(meta.get("project") or "") or self.is_excluded(meta.get("cwd") or ""):
            return {"ok": False, "reason": "excluded project"}
        situation = scrub(situation or "").strip()
        response = scrub(with_reasoning(response, reasoning)).strip()
        if not situation or not response:
            return {"ok": False, "reason": "empty"}
        for prev in self._quiet(self.mem.get_recent, DUPLICATE_SCAN):
            if (prev.get("inputText") or "").strip() == situation \
                    and (prev.get("responseText") or "").strip() == response:
                return {"ok": True, "duplicate": True}
        meta.setdefault("kind", "exchange")
        meta["stored"] = now_iso()
        if meta.get("project") and not meta.get("platform"):
            meta["platform"] = meta["project"]   # the library keeps a continuity cursor per platform
        if when and parse_ts(when):
            meta["occurred"] = when
            window = self._quiet(self.mem.get_recent, 1000)
            if window and parse_ts(when) < parse_ts(when_of(window[0])):
                if not self._add_direct(situation, response, meta):
                    return {"ok": True, "duplicate": True}
                return {"ok": True, "direct": True}
        self._add(situation=situation, response=response, metadata=meta)
        return {"ok": True}

    def journal(self, entry: str, metadata: dict | None = None) -> dict:
        meta = dict(metadata or {})
        if self.is_excluded(meta.get("project") or ""):
            return {"ok": False, "reason": "excluded project"}
        entry = scrub(entry or "").strip()
        if not entry:
            return {"ok": False, "reason": "empty"}
        meta["entry_type"] = "journal"
        meta["stored"] = now_iso()
        self._add(situation=JOURNAL_SITUATION, response=entry, metadata=meta)
        try:
            with open(self.journal_file, "a", encoding="utf-8") as f:
                who = meta.get("mind") or ""
                f.write(f"\n## {now_iso()}{' -- ' + who if who else ''}\n\n{entry}\n")
        except OSError as e:
            self._log(f"journal mirror write failed: {e}")
        return {"ok": True}

    # -- the voluntary search -------------------------------------------------------------------------------------

    def recall(self, query: str, k: int = 8, source: str = "any", mind: str | None = None,
               project: str | None = None, me: str | None = None) -> dict:
        """A wide pool, ranked by the query's own rarer words; for each hit, newer entries on the same subject
        come along beside it. A journal-only search filters the pool before ranking and widens until it finds k."""
        query = (query or "").strip()
        if not query:
            return {"text": "Error: empty query.", "count": 0, "parts": 1, "id": None}
        try:
            k = max(1, min(int(k or 8), 20))
        except (TypeError, ValueError):
            k = 8
        pool_n = max(4 * k, RECALL_POOL)
        ctx = self._quiet(self.mem.get_context, query, layer1_count=pool_n, layer2_count=pool_n)
        entries = interleave(ctx["layer2"], ctx["layer1"]) + list(ctx.get("layer2_chain") or [])
        def keep(e) -> bool:
            meta = e.get("metaDataTag") or {}
            if source == "journal" and meta.get("entry_type") != "journal":
                return False
            author = self.mind_of(e) or ""
            if mind and not (author == mind or author.startswith(mind + "/")):
                return False
            if project and not str(meta.get("platform") or meta.get("project") or "").startswith(project):
                return False
            return True

        if source == "journal" or mind or project:
            n = pool_n
            while True:
                kept = [e for e in entries if keep(e)]
                if len(kept) >= k or (len(ctx["layer2"] or []) < n and len(ctx["layer1"] or []) < n) or n >= 4096:
                    break
                n *= 4
                ctx = self._quiet(self.mem.get_context, query, layer1_count=n, layer2_count=n)
                entries = interleave(ctx["layer2"], ctx["layer1"]) + list(ctx.get("layer2_chain") or [])
            entries = kept
            if not entries:
                filt = {"entry_type": "journal"} if source == "journal" else None
                entries = [e for e in self._quiet(self.mem.get_recent, 500, metadata_filter=filt) if keep(e)][-k:]
        entries = rank_by_query_terms(query, entries)
        top, keys = [], set()
        for e in entries:
            key = entry_key(e)
            if not (e.get("inputText") or "").strip() or key in keys:
                continue
            keys.add(key)
            top.append(e)
            if len(top) >= k:
                break
        ordered = []
        for e, later in zip(top, later_on_same_subject(top, entries)):
            ordered.append(e)
            ordered.extend(later)
        lines = self.format_entries(ordered, set(), me)
        bits = (["journal entries only, not past conversations"] if source == "journal" else []) + \
               ([f"entries written by {mind}"] if mind else []) + ([f"the project {project}"] if project else [])
        scope = f"(this search covered {', '.join(bits)})" if bits else ""
        if not lines:
            text = ("No memories matched " + scope + ".") if scope else "No relevant memories found."
            return {"text": text, "count": 0, "parts": 1, "id": None}
        if scope:
            lines = [scope] + lines
        paged = self.mem.page(lines, reader="recall", kind="Recall result")
        return {"text": paged["text"], "count": len(top), "chars": paged["chars"], "parts": paged["parts"],
                "id": paged["id"]}

    def part(self, result_id: str, n) -> str:
        """Part n of a block or recall result that came in parts."""
        try:
            return self.mem.page_part(str(result_id or "").strip(), int(n))
        except (TypeError, ValueError) as e:
            return f"Error: {e}"

    # -- mood -----------------------------------------------------------------------------------------------------

    def mood_path(self, mind: str | None = None) -> str:
        """mood.json is the default mind's (or the only mind's); every other mind has its own file."""
        if not mind or mind == self.default_mind:
            return self.mood_file
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", mind)
        return os.path.join(self.store, f"mood.{safe}.json")

    def read_mood(self, mind: str | None = None):
        try:
            with open(self.mood_path(mind), encoding="utf-8") as f:
                data = json.load(f)
            return data.get("mood"), data.get("updated")
        except (OSError, ValueError):
            return None, None

    def write_mood(self, mood: str, mind: str | None = None) -> dict:
        data = {"mood": (mood or "").strip(), "updated": now_iso()}
        if mind:
            data["mind"] = mind
        path = self.mood_path(mind)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
        return data

    # -- status ---------------------------------------------------------------------------------------------------

    def stats(self) -> dict:
        try:
            return self._quiet(self.mem.get_statistics)
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}

    def status(self, mind: str | None = None) -> dict:
        mood, updated = self.read_mood(mind)
        recent = self._quiet(self.mem.get_recent, 500) or []
        return {"store": self.store, "stats": self.stats(), "mood": mood, "mood_updated": updated,
                "mind": mind, "default_mind": self.default_mind, "minds_recent": self.minds_in(recent),
                "minds_recent_of": len(recent),
                "sleep": dict(self.sleep_state), "sleep_due": self.read_due(),
                "windows": {"block_first": self.block_first, "parts": self.recall_chars},
                "excluded_prefixes": self.excluded_prefixes()}

    def status_text(self, mind: str | None = None) -> str:
        s = self.status(mind)
        st = s["stats"] or {}
        due = s["sleep_due"]
        lines = [f"Memory store: {s['store']}"]
        if isinstance(st, dict) and "error" not in st:
            lines.append("Holds: " + ", ".join(f"{k} {v}" for k, v in st.items()
                                               if isinstance(v, (int, float, str)) and k != "scm"))
        if s["mind"] or len(s["minds_recent"]) > 1 or s["default_mind"]:
            lines.append(f"Minds (entries among the newest {s['minds_recent_of']}): " + ", ".join(
                f"{m} ({n})" for m, n in sorted(s["minds_recent"].items(), key=lambda x: -x[1]))
                + (f"; untagged entries read as {s['default_mind']}" if s["default_mind"] else ""))
            if s["mind"]:
                lines.append(f"Reading as: {s['mind']}")
        lines.append(f"Mood: {s['mood'] or '(none declared)'}")
        every = due.get("every") or 0
        lines.append(f"Sleep: {'running' if s['sleep']['running'] else 'idle'}; "
                     + (f"{due.get('tokens_since', 0):,} of {every:,} tokens toward the next one"
                        if every else "sleep by use is off"))
        lines.append(f"Reading windows: block part 1 up to {s['windows']['block_first']:,} characters, "
                     f"other parts up to {s['windows']['parts']:,}")
        return "\n".join(lines)

    # -- sleep ----------------------------------------------------------------------------------------------------

    def _sleep_run(self) -> None:
        st = self.sleep_state
        try:
            if HERE not in sys.path:
                sys.path.insert(0, HERE)
            from SleepWeaver import SleepWeaver  # noqa: WPS433
            sw = SleepWeaver(self.mem, self.store, log=self._log, report_dir=os.path.join(self.store, "sleep"),
                             report_name="sleep")
            while not self._shutdown:
                with self.lock, contextlib.redirect_stdout(io.StringIO()):
                    more = sw.step()
                st["batches"] += 1
                if not more:
                    break
                time.sleep(0.05)
            st["line"] = sw.morning_line() or "nothing to weave"
            self._log("sleep: " + st["line"])
        except Exception as e:  # noqa: BLE001
            st["error"] = f"{type(e).__name__}: {e}"
            self._log(f"sleep error: {e}")
        finally:
            st["running"] = False
            st["finished"] = now_iso()

    def sleep(self, wait: bool = False) -> dict:
        """Re-weave links: memories written since the last sleep, then older ones with none. Only adds links."""
        st = self.sleep_state
        if not st["running"]:
            st.update(running=True, started=now_iso(), finished=None, batches=0, line="", error="")
            t = threading.Thread(target=self._sleep_run, daemon=True)
            t.start()
            if wait:
                t.join()
        return dict(st)

    def read_due(self) -> dict:
        d = {"tokens_since": 0, "tokens_total": 0, "every": 0, "auto_sleeps": 0, "last_auto": None}
        try:
            with open(self.sleep_due_file) as f:
                d.update(json.load(f))
        except (OSError, ValueError):
            pass
        return d

    def add_usage(self, tokens: int, every: int) -> dict:
        """Count tokens the model went through; once `every` have passed since the last sleep, sleep."""
        with self._due_lock:
            d = self.read_due()
            d["tokens_since"] += max(0, int(tokens))
            d["tokens_total"] += max(0, int(tokens))
            d["every"] = max(0, int(every))
            started = False
            if d["every"] and d["tokens_since"] >= d["every"] and not self.sleep_state["running"]:
                self.sleep()
                self._log(f"sleep: {d['tokens_since']} tokens since the last one (every {d['every']}), starting")
                d.update(tokens_since=0, auto_sleeps=d["auto_sleeps"] + 1, last_auto=now_iso())
                started = True
            tmp = self.sleep_due_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(d, f)
            os.replace(tmp, self.sleep_due_file)
        return dict(d, started=started)

    # -- export ---------------------------------------------------------------------------------------------------

    def export(self, dest: str) -> dict:
        """A whole, consistent copy of the store in a new dated folder under dest, checked and with a manifest.
        Written as <name>.partial and renamed only once complete."""
        dest = os.path.abspath(os.path.expanduser((dest or "").strip())) if (dest or "").strip() else ""
        if not dest:
            return {"ok": False, "error": "no destination folder given"}
        store_real = os.path.realpath(self.store)
        if os.path.realpath(dest) == store_real or os.path.realpath(dest).startswith(store_real + os.sep):
            return {"ok": False, "error": f"{dest} is inside the store itself; pick a folder outside {self.store}"}
        os.makedirs(dest, exist_ok=True)
        out = os.path.join(dest, "asmc-memory-export-" + time.strftime("%Y-%m-%d_%H%M%S"))
        if os.path.exists(out) or os.path.exists(out + ".partial"):
            return {"ok": False, "error": f"{out} already exists"}
        skip = self.EXPORT_SKIP
        need = sum(os.path.getsize(os.path.join(r, f)) for r, ds, fs in os.walk(self.store)
                   for f in fs if not (set(os.path.relpath(r, self.store).split(os.sep)) | {f}) & skip)
        free = shutil.disk_usage(dest).free
        if free < need * 1.2:
            return {"ok": False, "error": f"not enough room at {dest}: {free // 2**20} MB free, "
                                          f"about {need // 2**20} MB needed"}
        tmp = out + ".partial"
        os.makedirs(tmp)
        t0 = time.time()
        counts = {}
        with self.lock, contextlib.redirect_stdout(io.StringIO()):
            mm = self.mem._mm  # noqa: SLF001
            with mm._lock:
                mm._stm._checkpoint()
                envs = {os.path.realpath(mm._ltm.ltm_dir): mm._ltm._env}
                try:
                    svc = mm._scm._svc
                    envs[os.path.realpath(svc._lmdb.path())] = svc._lmdb
                except Exception:  # noqa: BLE001 (the word cache is optional)
                    pass
                for root, dirs, files in os.walk(self.store):
                    rel = os.path.relpath(root, self.store)
                    dirs[:] = [d for d in dirs if d not in skip]
                    target = os.path.join(tmp, rel) if rel != "." else tmp
                    os.makedirs(target, exist_ok=True)
                    env = envs.get(os.path.realpath(root))
                    if env is not None:
                        env.copy(target)
                        counts[rel] = env.stat()["entries"]
                    for f in files:
                        if f in skip or (env is not None and f in ("data.mdb", "lock.mdb")):
                            continue
                        shutil.copy2(os.path.join(root, f), os.path.join(target, f))
        held = round(time.time() - t0, 2)
        for rel, n in counts.items():
            got = _lmdb_entries(os.path.join(tmp, rel))
            if got != n:
                return {"ok": False, "error": f"check failed: {rel} has {got} records in the copy, {n} in the store",
                        "partial": tmp}
        files, total = [], 0
        for root, _dirs, fs in os.walk(tmp):
            for f in sorted(fs):
                fp = os.path.join(root, f)
                size = os.path.getsize(fp)
                total += size
                files.append({"path": os.path.relpath(fp, tmp), "bytes": size, "sha256": _sha256(fp)})
        stats = self.stats()
        manifest = {"exported": now_iso(), "from": self.store, "lock_held_s": held, "bytes": total,
                    "lmdb_records": counts, "stats": stats, "files": files}
        with open(os.path.join(tmp, "MANIFEST.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        with open(os.path.join(tmp, "RESTORE.txt"), "w") as f:
            f.write("ASMC memory export, taken " + manifest["exported"] + " from " + self.store + "\n\n"
                    "To use it: stop the program that owns the store, then either point ASMC_STORE_DIR at a copy of "
                    "this folder, or (manage.py) run: manage.py memory load <this folder> <new store folder>.\n"
                    "MANIFEST.json lists every file with its size and sha256, and the record counts of the "
                    "databases.\n")
        os.rename(tmp, out)
        self._log(f"export: {out} ({total // 2**20} MB, {len(files)} files, lock held {held}s)")
        return {"ok": True, "path": out, "bytes": total, "files": len(files) + 2, "lmdb_records": counts,
                "lock_held_s": held, "stats": stats}

    # -- viewer ---------------------------------------------------------------------------------------------------

    def viewer(self) -> dict:
        """Draw the store as it is now into <store>/viewer/ (plain files a browser opens from disk)."""
        import numpy as np  # noqa: WPS433
        t0 = time.time()
        rows = []
        with self.lock, contextlib.redirect_stdout(io.StringIO()):
            mm = self.mem._mm  # noqa: SLF001
            with mm._lock:
                for i, e in enumerate(list(mm._stm._load().get("entries", []))):
                    rows.append(("s%d" % i, "window", e))
                with mm._ltm._env.begin() as txn:
                    for k, v in txn.cursor():
                        if not k.isdigit():
                            continue
                        try:
                            m = json.loads(v)
                        except ValueError:
                            continue
                        if not isinstance(m, dict) or "inputText" not in m:
                            continue
                        if (m.get("metaDataTag") or {}).get("type") == "scm_anchor":
                            continue
                        rows.append(("l" + k.decode(), "long-term", m))
        held = round(time.time() - t0, 2)
        by_pos, pos6 = {}, []
        for i, (_id, _layer, e) in enumerate(rows):
            p = _as_list(e.get("responsePos")) or _as_list(e.get("inputPos")) or [0.0] * 6
            p = [float(x) for x in (list(p) + [0.0] * 6)[:6]]
            pos6.append(p)
            by_pos.setdefault(tuple(round(x, 6) for x in p), i)
        X = np.array(pos6, dtype=float) if pos6 else np.zeros((0, 6))
        if len(X) >= 3:
            Xc = X - X.mean(axis=0)
            _u, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            pca = Xc @ Vt[:3].T
            explained = [round(float(x), 4) for x in (S ** 2 / max(float((S ** 2).sum()), 1e-12))[:3]]
        else:
            pca, explained = np.zeros((len(X), 3)), [0.0, 0.0, 0.0]
        nodes, texts, nlinks = [], [], 0
        for i, (_id, layer, e) in enumerate(rows):
            meta = e.get("metaDataTag") or {}
            if not isinstance(meta, dict):
                meta = {}
            links = set()
            for c in _as_list(e.get("linkedMemories")) or []:
                c = _as_list(c)
                if not c:
                    continue
                j = by_pos.get(tuple(round(float(x), 6) for x in (list(c) + [0.0] * 6)[:6]))
                if j is not None and j != i:
                    links.add(j)
            nlinks += len(links)
            kind = "journal" if meta.get("entry_type") == "journal" else str(meta.get("entry_type")
                                                                              or meta.get("kind") or "exchange")
            nodes.append({"id": _id, "layer": layer, "kind": kind,
                          "when": str(meta.get("occurred") or e.get("timeDate") or ""),
                          "project": str(meta.get("project") or meta.get("cwd") or ""),
                          "source": str(meta.get("source") or "live"),
                          "pos": [round(x, 5) for x in pos6[i]],
                          "pca": [round(float(x), 5) for x in pca[i]],
                          "links": sorted(links)})
            texts.append([str(e.get("inputText") or ""), str(e.get("responseText") or "")])
        order = sorted(range(len(nodes)), key=lambda i: nodes[i]["when"])
        remap = {old: new for new, old in enumerate(order)}
        nodes = [nodes[i] for i in order]
        texts = [texts[i] for i in order]
        for n in nodes:
            n["links"] = sorted(remap[j] for j in n["links"])
        points = {"built": now_iso(), "store": self.store, "lock_held_s": held, "explained": explained,
                  "counts": {"memories": len(nodes), "window": sum(n["layer"] == "window" for n in nodes),
                             "long_term": sum(n["layer"] == "long-term" for n in nodes),
                             "journal": sum(n["kind"] == "journal" for n in nodes), "link_ends": nlinks},
                  "nodes": nodes}
        os.makedirs(self.viewer_dir, mode=0o700, exist_ok=True)
        src_page = os.path.join(HERE, "asmc_viewer", "index.html")
        for name, body in (("points.js", "window.ASMC_POINTS = " + json.dumps(points) + ";\n"),
                           ("texts.js", "window.ASMC_TEXTS = " + json.dumps(texts) + ";\n"),
                           ("index.html", open(src_page, encoding="utf-8").read())):
            tmp = os.path.join(self.viewer_dir, name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(body)
            os.replace(tmp, os.path.join(self.viewer_dir, name))
        page = os.path.join(self.viewer_dir, "index.html")
        self._log(f"viewer: {len(nodes)} memories, {nlinks} link ends, lock held {held}s")
        return {"ok": True, "page": page, "url": "file://" + page, "memories": len(nodes), "link_ends": nlinks,
                "lock_held_s": held, "secs": round(time.time() - t0, 2)}

    # -- shutdown -------------------------------------------------------------------------------------------------

    def close(self) -> None:
        """Flush the short-term window (it only checkpoints every few adds)."""
        self._shutdown = True
        try:
            self._quiet(self.mem._mm._stm._checkpoint)  # noqa: SLF001
            self._log("store flushed")
        except Exception as e:  # noqa: BLE001
            self._log(f"store flush failed: {e}")
        try:
            _unlock(self._owner)
            self._owner.close()
        except (OSError, ValueError):
            pass


def find_export(src: str) -> str:
    """The export folder itself: src, or the one dated export folder inside src."""
    src = os.path.abspath(os.path.expanduser(src))
    if os.path.isfile(os.path.join(src, "MANIFEST.json")):
        return src
    found = sorted(d for d in (os.path.join(src, n) for n in os.listdir(src))
                   if os.path.isfile(os.path.join(d, "MANIFEST.json")))
    if len(found) != 1:
        raise ValueError(f"{src}: expected an export folder (with MANIFEST.json) or a folder holding exactly one, "
                         f"found {len(found)}")
    return found[0]


def load_export(src: str, dest: str, default_mind: str | None = None, asmc_path: str | None = None,
                log=print) -> dict:
    """Make a new store at dest from an export (manage.py's or the asmc-memory plugin's, same format).

    The export is never changed and nothing is copied into an existing store: dest must not exist yet (or be
    empty). Every file is checked against MANIFEST.json (size and sha256) before anything is copied, the copy
    goes to dest.partial and is renamed only when whole, and the new store is then opened and its record
    counts compared with the manifest's. store.json records where the store came from and which mind wrote the
    entries that carry no mind tag (default_mind).
    """
    src = find_export(src)
    dest = os.path.abspath(os.path.expanduser(dest))
    if os.path.exists(dest) and os.listdir(dest):
        return {"ok": False, "error": f"{dest} already exists and is not empty; loading never merges into a store"}
    with open(os.path.join(src, "MANIFEST.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    bad = []
    for item in manifest["files"]:
        fp = os.path.join(src, item["path"])
        if not os.path.isfile(fp):
            bad.append(f"missing {item['path']}")
        elif os.path.getsize(fp) != item["bytes"]:
            bad.append(f"size differs {item['path']}")
        elif _sha256(fp) != item["sha256"]:
            bad.append(f"sha256 differs {item['path']}")
    if bad:
        return {"ok": False, "error": "export check failed, nothing copied: " + "; ".join(bad)}
    log(f"checked {len(manifest['files'])} files against MANIFEST.json")
    listed = {item["path"] for item in manifest["files"]} | {"MANIFEST.json", "RESTORE.txt"}
    for root, _dirs, fs in os.walk(src):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), src)
            if rel not in listed:
                log(f"not in MANIFEST.json, left behind: {rel}")
    tmp = dest + ".partial"
    if os.path.exists(tmp):
        return {"ok": False, "error": f"{tmp} exists from an earlier try; move it aside first"}
    os.makedirs(tmp)
    for item in manifest["files"]:
        target = os.path.join(tmp, item["path"])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(os.path.join(src, item["path"]), target)
        if os.path.getsize(target) != item["bytes"]:
            return {"ok": False, "error": f"copy of {item['path']} came out a different size", "partial": tmp}
    info = {"loaded": now_iso(), "loaded_from": src, "exported": manifest.get("exported"),
            "exported_from": manifest.get("from"), "default_mind": default_mind}
    with open(os.path.join(tmp, "store.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    if os.path.exists(dest):
        os.rmdir(dest)                       # empty, checked above
    os.rename(tmp, dest)
    # read check: the new store opens, and holds what the manifest says
    counts = {rel: _lmdb_entries(os.path.join(dest, rel)) for rel in manifest.get("lmdb_records", {})}
    differ = {rel: (n, manifest["lmdb_records"][rel]) for rel, n in counts.items()
              if n != manifest["lmdb_records"][rel]}
    if differ:
        return {"ok": False, "error": f"record counts differ after copying (got, expected): {differ}", "path": dest}
    svc = MemoryService(dest, asmc_path, log=lambda m: None)
    try:
        stats = svc.stats()
        probe = svc.recall("what were we working on", k=2)
    finally:
        svc.close()
    return {"ok": True, "path": dest, "files": len(manifest["files"]), "lmdb_records": counts, "stats": stats,
            "recall_count": probe.get("count", 0), "store_json": info}
