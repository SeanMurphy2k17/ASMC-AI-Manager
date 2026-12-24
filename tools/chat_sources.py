#!/usr/bin/env python3
"""Find and read other AI coding tools' chat histories and memory notes.

Read-only discovery for a memory-store backfill.  Stdlib only, Python 3.10+.
Nothing here opens or writes a memory store; every source file is only read.
SQLite databases are opened with ``mode=ro``; a database with a live WAL
(``-wal`` file present) is copied with its ``-wal``/``-shm`` into a private
temporary directory and the copy is read, so the original is never touched.

Every prompt, reply and reasoning text is yielded whole.  Nothing is cut.

Sources
  Exchanges (user prompt -> assistant reply):
    copilot-vscode  VS Code / Insiders / VSCodium Copilot Chat
                    (workspaceStorage/*/chatSessions/*.jsonl patch logs, older
                    *.json, globalStorage/emptyWindowChatSessions, Copilot
                    transcripts/*.jsonl, github.copilot-chat/session-store.db
                    as a fallback for sessions not found elsewhere)
    copilot-cli     ~/.copilot/session-state/*/events.jsonl (and the older
                    ~/.copilot/history-session-state/*.json)
    cursor          Cursor state.vscdb (cursorDiskKV composerData/bubbleId,
                    and the older ItemTable aichat chatdata)
  Notes (whole files):
    claude-memory   ~/.claude/projects/*/memory/*.md
    claude-md       ~/.claude/CLAUDE.md and CLAUDE.md in known project folders
    cursor-rules    .cursorrules, .cursor/rules/**/*.mdc, ~/.cursor rules
    copilot-instructions  .github/copilot-instructions.md,
                    .github/instructions/**/*.instructions.md, user prompts
    copilot-memory  Copilot memory-tool files, if any

Claude Code transcripts are read by tools/backfill.py, not here.

Usage:
    python3 chat_sources.py                  # discovery counts
    python3 chat_sources.py --sample cursor  # counts + first 2 items (display only)

Pass all paths of one source to a single exchanges() call: sessions found in
more than one file (VS Code copies chat sessions between workspaces) are
yielded once, from the most complete copy.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Iterator
from urllib.parse import unquote, urlparse

__all__ = ["Exchange", "Note", "discover", "exchanges", "notes",
           "EXCHANGE_SOURCES", "NOTE_SOURCES"]

EXCHANGE_SOURCES = ("copilot-vscode", "copilot-cli", "cursor")
NOTE_SOURCES = ("claude-memory", "claude-md", "cursor-rules",
                "copilot-instructions", "copilot-memory")


@dataclass
class Exchange:
    source: str
    situation: str
    response: str
    when: str | None
    project: str | None
    model: str | None
    session: str
    key: str
    reasoning: str | None = None


@dataclass
class Note:
    source: str
    path: str
    title: str
    text: str
    when: str | None
    project: str | None
    key: str


# ----------------------------------------------------------------- helpers

def _iso_from_ms(ms) -> str | None:
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    if v > 1e11:          # milliseconds
        v /= 1000.0
    try:
        return datetime.fromtimestamp(v, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return None


def _iso_from_any(v) -> str | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return _iso_from_ms(v)
    if isinstance(v, str):
        s = v.strip()
        if re.fullmatch(r"\d+(\.\d+)?", s):
            return _iso_from_ms(s)
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def _mtime_iso(path: str) -> str | None:
    try:
        return _iso_from_ms(os.path.getmtime(path))
    except OSError:
        return None


def _read_text(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _uri_to_path(uri: str | None) -> str | None:
    if not uri or not isinstance(uri, str):
        return None
    if uri.startswith("file://"):
        p = unquote(urlparse(uri).path)
        if re.match(r"^/[A-Za-z]:", p):       # file:///C:/...
            p = p[1:]
        return p
    if "://" in uri:
        return None
    return uri


def _expand(home: str) -> str:
    return os.path.abspath(os.path.expanduser(home))


def _sorted_unique(paths: Iterable[str]) -> list[str]:
    return sorted(set(paths))


class _ReadOnlyDB:
    """Open a SQLite file without ever modifying it.

    A database with a -wal file is copied (with -wal and -shm) into a
    private temporary directory and the copy is opened, because opening a
    WAL database in place can touch its -shm.  Otherwise it is opened with
    mode=ro; if that fails (locked), the copy route is used.
    """

    def __init__(self, path: str):
        self.path = path
        self.tmpdir: str | None = None
        self.conn: sqlite3.Connection | None = None

    def _copy(self) -> str:
        base = os.environ.get("CHAT_SOURCES_TMP") or None
        if base:
            os.makedirs(base, exist_ok=True)
        self.tmpdir = tempfile.mkdtemp(prefix="chat_sources_", dir=base)
        dst = os.path.join(self.tmpdir, os.path.basename(self.path))
        for suffix in ("", "-wal", "-shm"):
            src = self.path + suffix
            if os.path.exists(src):
                shutil.copy2(src, dst + suffix)
        return dst

    def __enter__(self) -> sqlite3.Connection:
        if os.path.exists(self.path + "-wal"):
            self.conn = sqlite3.connect(self._copy())
        else:
            try:
                self.conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
                self.conn.execute("select count(*) from sqlite_master").fetchone()
            except sqlite3.OperationalError:
                if self.conn is not None:
                    self.conn.close()
                self.conn = sqlite3.connect(self._copy())
        return self.conn

    def __exit__(self, *exc):
        if self.conn is not None:
            self.conn.close()
        if self.tmpdir:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
        return False


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("select name from sqlite_master where type='table'")}


def _json_loads(v):
    if v is None:
        return None
    if isinstance(v, (bytes, bytearray, memoryview)):
        v = bytes(v).decode("utf-8", errors="replace")
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return None


def _pair(source: str, session: str, turns: list[tuple], project, model_default) -> Iterator[Exchange]:
    """Pair turns into exchanges.

    turns: list of (role, text, when, model, reasoning, tools) with role
    "user" or "assistant".  A user turn followed by one or more assistant
    turns is one exchange; assistant texts are joined in order.
    """
    idx = 0
    cur = None

    def finish(c):
        nonlocal idx
        situation = c["user"]
        segs = [s for s in c["segs"] if s]
        response = "\n\n".join(segs)
        reasoning = "\n\n".join(r for r in c["reasoning"] if r) or None
        i = idx
        idx += 1
        if not situation.strip() and not response.strip():
            return None
        return Exchange(source=source, situation=situation, response=response,
                        when=c["when"], project=project,
                        model=c["model"] or model_default, session=session,
                        key=f"{source}:{session}:{i}", reasoning=reasoning)

    for role, text, when, model, reasoning, tools in turns:
        if role == "user":
            if cur is not None:
                ex = finish(cur)
                if ex:
                    yield ex
            cur = {"user": text or "", "when": when, "segs": [], "reasoning": [], "model": None}
        else:
            if cur is None:
                cur = {"user": "", "when": when, "segs": [], "reasoning": [], "model": None}
            if text:
                cur["segs"].append(text)
            for t in tools or ():
                cur["segs"].append(f"[tool: {t}]")
            if reasoning:
                cur["reasoning"].append(reasoning)
            if model:
                cur["model"] = model
    if cur is not None:
        ex = finish(cur)
        if ex:
            yield ex


# ----------------------------------------------------------- editor roots

def _editor_user_dirs(home: str, names: Iterable[str]) -> list[str]:
    """User-data dirs of VS Code-family editors, for Linux, macOS and Windows."""
    out = []
    appdata = os.environ.get("APPDATA")
    for name in names:
        out.append(os.path.join(home, ".config", name, "User"))
        out.append(os.path.join(home, "Library", "Application Support", name, "User"))
        out.append(os.path.join(home, "AppData", "Roaming", name, "User"))
        if appdata:
            out.append(os.path.join(appdata, name, "User"))
    seen, res = set(), []
    for d in out:
        d = os.path.abspath(d)
        if d not in seen and os.path.isdir(d):
            seen.add(d)
            res.append(d)
    return res


_TEMP_PROJECT_PREFIXES = ("-tmp-", "-private-tmp-", "-var-folders-", "-private-var-folders-")
_CODE_NAMES = ("Code", "Code - Insiders", "VSCodium", "Code - OSS")
_CURSOR_NAMES = ("Cursor",)


def _workspace_folder(ws_dir: str) -> str | None:
    """Folder of a workspaceStorage/<id> dir from its workspace.json."""
    data = _json_loads(_read_text(os.path.join(ws_dir, "workspace.json")))
    if not isinstance(data, dict):
        return None
    if data.get("folder"):
        return _uri_to_path(data["folder"])
    return None


def _workspace_folders_all(ws_dir: str) -> list[str]:
    """All folders of a workspace, including multi-root .code-workspace files."""
    data = _json_loads(_read_text(os.path.join(ws_dir, "workspace.json")))
    if not isinstance(data, dict):
        return []
    if data.get("folder"):
        p = _uri_to_path(data["folder"])
        return [p] if p else []
    wf = _uri_to_path(data.get("workspace") or data.get("configuration"))
    if not wf:
        return []
    cfg = _json_loads(_read_text(wf))
    out = []
    if isinstance(cfg, dict):
        for f in cfg.get("folders") or []:
            if not isinstance(f, dict):
                continue
            p = f.get("path") or _uri_to_path(f.get("uri"))
            if p:
                if not os.path.isabs(p):
                    p = os.path.normpath(os.path.join(os.path.dirname(wf), p))
                out.append(p)
    return out


def _claude_dir_cwd(proj_dir: str) -> str | None:
    """First cwd recorded in a Claude Code projects dir's transcripts."""
    for f in sorted(glob.glob(os.path.join(proj_dir, "*.jsonl"))):
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh):
                    if n > 40:
                        break
                    if '"cwd"' not in line:
                        continue
                    o = _json_loads(line)
                    if isinstance(o, dict) and isinstance(o.get("cwd"), str):
                        return o["cwd"]
        except OSError:
            continue
    return None


def _claude_dir_cwds(proj_dir: str) -> set[str]:
    out = set()
    for f in glob.glob(os.path.join(proj_dir, "*.jsonl")):
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh):
                    if n > 40:
                        break
                    if '"cwd"' not in line:
                        continue
                    o = _json_loads(line)
                    if isinstance(o, dict) and isinstance(o.get("cwd"), str):
                        out.add(o["cwd"])
                        break
        except OSError:
            continue
    return out


def _decode_claude_project_name(name: str) -> str | None:
    """Turn '-home-u-Documents-llm-Edy' back into a real path, if one exists.

    Claude Code replaces '/', '.', '_' and ' ' with '-', so this walks the
    filesystem trying the possible separators.  Returns None if no existing
    path matches.
    """
    if not name.startswith("-"):
        return None
    toks = name[1:].split("-")
    seps = ("-", "_", ".", " ")

    def segs_from(i):
        # yield (segment, next_index) for segments starting at token i
        lead = ""
        j = i
        while j < len(toks) and toks[j] == "":     # '--x' => '.x' (hidden dir)
            lead += "."
            j += 1
        if j >= len(toks):
            return
        for end in range(j + 1, min(len(toks), j + 6) + 1):
            parts = toks[j:end]
            if any(p == "" for p in parts[1:]):
                break
            n = len(parts) - 1
            if n == 0:
                yield lead + parts[0], end
                continue
            if n > 4:
                continue
            combos = [[]]
            for _ in range(n):
                combos = [c + [s] for c in combos for s in seps]
            for c in combos:
                s = parts[0]
                for sep, p in zip(c, parts[1:]):
                    s += sep + p
                yield lead + s, end

    def walk(path, i):
        if i >= len(toks):
            return path
        for seg, nxt in segs_from(i):
            cand = os.path.join(path, seg)
            if os.path.exists(cand):
                r = walk(cand, nxt)
                if r:
                    return r
        return None

    return walk("/", 0)


def _known_folders(home: str) -> list[str]:
    """Project folders named by any tool's records on this machine."""
    folders: set[str] = set()
    for ud in _editor_user_dirs(home, _CODE_NAMES + _CURSOR_NAMES):
        for ws in glob.glob(os.path.join(ud, "workspaceStorage", "*")):
            folders.update(_workspace_folders_all(ws))
    for y in glob.glob(os.path.join(home, ".copilot", "session-state", "*", "workspace.yaml")):
        cwd = _yaml_field(y, "cwd")
        if cwd:
            folders.add(cwd)
    for pd in glob.glob(os.path.join(home, ".claude", "projects", "*")):
        if os.path.isdir(pd):
            folders.update(_claude_dir_cwds(pd))
    return sorted(f for f in folders if f and os.path.isdir(f))


def _yaml_field(path: str, field: str) -> str | None:
    text = _read_text(path)
    if text is None:
        return None
    m = re.search(rf"^{re.escape(field)}:\s*(.*)$", text, re.M)
    if not m:
        return None
    v = m.group(1).strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1]
    return v or None


# ---------------------------------------------------------------- discover

def discover(home: str = "~") -> dict[str, list[str]]:
    """Source name -> files/databases found on this machine."""
    home = _expand(home)
    found: dict[str, list[str]] = {s: [] for s in EXCHANGE_SOURCES + NOTE_SOURCES}
    code_dirs = _editor_user_dirs(home, _CODE_NAMES)
    cursor_dirs = _editor_user_dirs(home, _CURSOR_NAMES)

    # Copilot in VS Code: chat sessions, transcripts, session-store fallback.
    cv = []
    for ud in code_dirs:
        for pat in ("workspaceStorage/*/chatSessions/*.jsonl",
                    "workspaceStorage/*/chatSessions/*.json",
                    "globalStorage/emptyWindowChatSessions/*.jsonl",
                    "globalStorage/emptyWindowChatSessions/*.json",
                    "workspaceStorage/*/GitHub.copilot-chat/transcripts/*.jsonl",
                    "workspaceStorage/*/github.copilot-chat/transcripts/*.jsonl",
                    "globalStorage/github.copilot-chat/session-store.db"):
            cv.extend(glob.glob(os.path.join(ud, pat)))
    found["copilot-vscode"] = _sorted_unique(cv)

    # Copilot CLI.
    cc = glob.glob(os.path.join(home, ".copilot", "session-state", "*", "events.jsonl"))
    cc += glob.glob(os.path.join(home, ".copilot", "history-session-state", "*.json"))
    found["copilot-cli"] = _sorted_unique(cc)

    # Cursor.
    cu = []
    for ud in cursor_dirs:
        cu += glob.glob(os.path.join(ud, "globalStorage", "state.vscdb"))
        cu += glob.glob(os.path.join(ud, "workspaceStorage", "*", "state.vscdb"))
    found["cursor"] = _sorted_unique(cu)

    # Claude Code memory notes.
    # Project dirs that encode a temp folder (test scratchpads) are left out.
    found["claude-memory"] = _sorted_unique(
        p for p in glob.glob(os.path.join(home, ".claude", "projects", "*", "memory", "*.md"))
        if not os.path.basename(os.path.dirname(os.path.dirname(p))).startswith(_TEMP_PROJECT_PREFIXES))

    folders = _known_folders(home)

    cm = [p for p in (os.path.join(home, ".claude", "CLAUDE.md"),) if os.path.isfile(p)]
    for f in folders:
        for rel in ("CLAUDE.md", "CLAUDE.local.md", os.path.join(".claude", "CLAUDE.md")):
            p = os.path.join(f, rel)
            if os.path.isfile(p):
                cm.append(p)
    found["claude-md"] = _sorted_unique(cm)

    cr = []
    for f in folders:
        p = os.path.join(f, ".cursorrules")
        if os.path.isfile(p):
            cr.append(p)
        cr += glob.glob(os.path.join(f, ".cursor", "rules", "**", "*.mdc"), recursive=True)
        cr += glob.glob(os.path.join(f, ".cursor", "rules", "**", "*.md"), recursive=True)
    cursor_home = os.path.join(home, ".cursor")
    if os.path.isdir(cursor_home):
        for sub in ("rules", "memories"):
            for ext in ("*.mdc", "*.md", "*.txt"):
                cr += glob.glob(os.path.join(cursor_home, sub, "**", ext), recursive=True)
    found["cursor-rules"] = _sorted_unique(p for p in cr if os.path.isfile(p))

    ci = []
    for f in folders:
        p = os.path.join(f, ".github", "copilot-instructions.md")
        if os.path.isfile(p):
            ci.append(p)
        ci += glob.glob(os.path.join(f, ".github", "instructions", "**", "*.instructions.md"),
                        recursive=True)
    for ud in code_dirs:
        ci += glob.glob(os.path.join(ud, "prompts", "*.instructions.md"))
    ci += glob.glob(os.path.join(home, ".copilot", "copilot-instructions.md"))
    ci += glob.glob(os.path.join(home, ".copilot", "instructions", "**", "*.md"), recursive=True)
    found["copilot-instructions"] = _sorted_unique(p for p in ci if os.path.isfile(p))

    mem = []
    for ud in code_dirs:
        for base in (os.path.join(ud, "globalStorage", "github.copilot-chat"),
                     *glob.glob(os.path.join(ud, "workspaceStorage", "*", "GitHub.copilot-chat")),
                     *glob.glob(os.path.join(ud, "workspaceStorage", "*", "github.copilot-chat"))):
            for sub in ("memory-tool", "memories", "memory"):
                for ext in ("*.md", "*.txt"):
                    mem += glob.glob(os.path.join(base, sub, "**", ext), recursive=True)
    for sub in ("memories", "memory"):
        for ext in ("*.md", "*.txt"):
            mem += glob.glob(os.path.join(home, ".copilot", sub, "**", ext), recursive=True)
    found["copilot-memory"] = _sorted_unique(p for p in mem if os.path.isfile(p))
    return found


# ------------------------------------------------------- Copilot (VS Code)

def _replay_patch_log(path: str) -> dict | None:
    """Replay a VS Code chatSessions .jsonl patch log to the final state.

    kind 0: full state; kind 1: set value at path k; kind 2: array push at
    path k, after truncating the array to index i when i is given;
    kind 3: delete the key/index at path k.
    """
    state = None
    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError:
        return None
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            o = _json_loads(line)
            if not isinstance(o, dict):
                continue
            kind = o.get("kind")
            if kind == 0:
                state = o.get("v")
                continue
            if state is None:
                continue
            keys = o.get("k") or []
            try:
                tgt = state
                for p in keys[:-1]:
                    tgt = tgt[p]
                if not keys:
                    if kind == 1:
                        state = o.get("v")
                    continue
                last = keys[-1]
                if kind == 1:
                    if isinstance(tgt, list) and isinstance(last, int) and last == len(tgt):
                        tgt.append(o.get("v"))
                    else:
                        tgt[last] = o.get("v")
                elif kind == 2:
                    arr = tgt[last] if not (isinstance(tgt, dict) and last not in tgt) else None
                    if arr is None:
                        arr = []
                        tgt[last] = arr
                    i = o.get("i")
                    if isinstance(i, int):
                        del arr[i:]
                    v = o.get("v")
                    if isinstance(v, list):
                        arr.extend(v)
                    elif v is not None:
                        arr.append(v)
                elif kind == 3:
                    if isinstance(tgt, list):
                        del tgt[last]
                    else:
                        tgt.pop(last, None)
            except (KeyError, IndexError, TypeError):
                continue
    return state if isinstance(state, dict) else None


def _md_value(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return _md_value(v.get("value"))
    return ""


def _vscode_request_text(req: dict) -> str:
    msg = req.get("message")
    if isinstance(msg, str):
        return msg
    if isinstance(msg, dict):
        if isinstance(msg.get("text"), str):
            return msg["text"]
        parts = msg.get("parts") or []
        return "".join(p.get("text", "") for p in parts if isinstance(p, dict)
                       and isinstance(p.get("text"), str))
    return ""


def _vscode_response(parts) -> tuple[str, str | None]:
    """Join a Copilot response's parts: (reply text, reasoning text)."""
    segs: list[str] = []
    buf: list[str] = []
    think: list[list] = []          # [[id, text], ...]

    def flush():
        if buf:
            s = "".join(buf)
            if s:
                segs.append(s)
            buf.clear()

    if isinstance(parts, dict):
        parts = parts.get("value") or parts.get("parts") or []
    if isinstance(parts, str):
        return parts, None
    for p in parts or []:
        if isinstance(p, str):
            buf.append(p)
            continue
        if not isinstance(p, dict):
            continue
        k = p.get("kind")
        if k is None or k in ("markdownContent", "markdownVuln"):
            buf.append(_md_value(p.get("content") if "content" in p else p.get("value")))
        elif k == "inlineReference":
            ref = p.get("inlineReference") or {}
            label = p.get("name")
            if not label and isinstance(ref, dict):
                label = (ref.get("name") or ref.get("fsPath") or ref.get("path")
                         or _uri_to_path((ref.get("uri") or {}).get("external")
                                         if isinstance(ref.get("uri"), dict) else ref.get("uri"))
                         or _uri_to_path(ref.get("external")))
                loc = ref.get("location")
                if not label and isinstance(loc, dict):
                    u = loc.get("uri") or {}
                    label = u.get("fsPath") or u.get("path") if isinstance(u, dict) else None
            if label:
                # VS Code shows an inline file reference by its base name.
                buf.append(f"`{os.path.basename(label.rstrip('/')) or label}`")
        elif k == "thinking":
            v = p.get("value")
            if isinstance(v, list):
                v = "".join(x for x in v if isinstance(x, str))
            if not isinstance(v, str) or not v:
                continue
            tid = p.get("id")
            if think and tid and think[-1][0] == tid:
                think[-1][1] += v
            else:
                think.append([tid, v])
        elif k in ("toolInvocationSerialized", "toolInvocation"):
            flush()
            segs.append(f"[tool: {p.get('toolId') or p.get('toolName') or 'tool'}]")
        elif k == "textEditGroup":
            flush()
            u = p.get("uri")
            path = (u.get("fsPath") or u.get("path")) if isinstance(u, dict) else _uri_to_path(u)
            segs.append(f"[edit: {path}]" if path else "[edit]")
        elif k in ("warning", "confirmation"):
            flush()
            for fld in ("title", "message", "content"):
                t = _md_value(p.get(fld))
                if t:
                    segs.append(t)
        # undoStop, codeblockUri, mcpServersStarting, progress*, etc: no text
    flush()
    reasoning = "\n\n".join(t for _, t in think if t) or None
    return "\n\n".join(segs), reasoning


def _vscode_project(path: str) -> str | None:
    # .../workspaceStorage/<id>/chatSessions/x.jsonl  or .../<id>/GitHub.copilot-chat/transcripts/x
    parts = os.path.normpath(path).split(os.sep)
    if "workspaceStorage" in parts:
        i = parts.index("workspaceStorage")
        if i + 1 < len(parts):
            ws = os.sep.join(parts[: i + 2])
            f = _workspace_folder(ws)
            if f:
                return f
            allf = _workspace_folders_all(ws)
            if allf:
                return allf[0]
    return None


def _vscode_session_exchanges(state: dict, session: str, project) -> Iterator[Exchange]:
    default_model = None
    inp = state.get("inputState") or {}
    sm = inp.get("selectedModel") if isinstance(inp, dict) else None
    if isinstance(sm, dict):
        default_model = sm.get("identifier") or (sm.get("metadata") or {}).get("id")
    if state.get("selectedModel") and not default_model:
        default_model = state.get("selectedModel")
    for i, req in enumerate(state.get("requests") or []):
        if not isinstance(req, dict):
            continue
        situation = _vscode_request_text(req)
        response, reasoning = _vscode_response(req.get("response"))
        if not situation.strip() and not response.strip():
            continue
        model = req.get("modelId")
        if not model:
            md = (req.get("result") or {}).get("metadata") if isinstance(req.get("result"), dict) else None
            if isinstance(md, dict):
                model = md.get("modelId")
        yield Exchange(source="copilot-vscode", situation=situation, response=response,
                       when=_iso_from_any(req.get("timestamp")), project=project,
                       model=model or default_model, session=session,
                       key=f"copilot-vscode:{session}:{i}", reasoning=reasoning)


def _copilot_vscode(paths: list[str]) -> Iterator[Exchange]:
    sessions: dict[str, tuple] = {}      # sid -> ((nreq, has_project, mtime), state, project)
    transcripts, stores = [], []
    for p in paths:
        if p.endswith(".db"):
            stores.append(p)
            continue
        if os.sep + "transcripts" + os.sep in p:
            transcripts.append(p)
            continue
        if p.endswith(".jsonl"):
            st = _replay_patch_log(p)
        else:
            st = _json_loads(_read_text(p))
        if not isinstance(st, dict):
            continue
        sid = st.get("sessionId") or os.path.splitext(os.path.basename(p))[0]
        proj = _vscode_project(p)
        try:
            mt = os.path.getmtime(p)
        except OSError:
            mt = 0
        rank = (len(st.get("requests") or []), proj is not None, mt)
        if sid not in sessions or rank > sessions[sid][0]:
            sessions[sid] = (rank, st, proj)
    covered: dict[str, list[Exchange]] = {}
    for sid in sorted(sessions):
        _, st, proj = sessions[sid]
        if not (st.get("requests") or []):
            continue
        covered[sid] = []
        for ex in _vscode_session_exchanges(st, sid, proj):
            covered[sid].append(ex)
            yield ex
    for p in sorted(transcripts):
        sid = os.path.splitext(os.path.basename(p))[0]
        if sid in covered:
            continue
        got = list(_events_exchanges(p, "copilot-vscode", sid, _vscode_project(p), None))
        if got:
            covered[sid] = got
            yield from got
    for db in stores:
        yield from _copilot_session_store(db, covered)


def _copilot_session_store(db: str, covered: dict[str, list[Exchange]]) -> Iterator[Exchange]:
    """github.copilot-chat/session-store.db: Copilot's own index of chat turns.

    Sessions not read from a full record are yielded from here whole.  For
    sessions that were, the index can still hold turns the final session
    state no longer has (regenerated or edited requests); a turn whose reply
    is not already inside a yielded reply of that session is yielded too,
    keyed ``copilot-vscode:<session>:store:<turn>``.
    """
    try:
        with _ReadOnlyDB(db) as conn:
            t = _tables(conn)
            if not {"sessions", "turns"} <= t:
                return
            cwd = {r[0]: r[1] for r in conn.execute("select id, cwd from sessions")}
            rows = conn.execute("select session_id, turn_index, user_message, "
                                "assistant_response, timestamp from turns "
                                "order by session_id, turn_index").fetchall()
    except sqlite3.DatabaseError:
        return
    for sid, idx, um, ar, ts in rows:
        um, ar = um or "", ar or ""
        if not um.strip() and not ar.strip():
            continue
        have = covered.get(sid)
        if have is None:
            key = f"copilot-vscode:{sid}:{idx}"
        else:
            if ar.strip():
                if any(ar in e.response for e in have):
                    continue
            elif any(um == e.situation for e in have):
                continue
            key = f"copilot-vscode:{sid}:store:{idx}"
        yield Exchange(source="copilot-vscode", situation=um, response=ar,
                       when=_iso_from_any(ts), project=cwd.get(sid), model=None,
                       session=sid, key=key)


# ------------------------------------------------- Copilot event logs (CLI)

def _events_turns(path: str) -> tuple[list[tuple], str | None, str | None]:
    """Turns from a Copilot events.jsonl (CLI session-state or VS Code transcripts)."""
    turns: list[tuple] = []
    model = None
    cwd = None
    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError:
        return turns, model, cwd
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            o = _json_loads(line)
            if not isinstance(o, dict):
                continue
            t = o.get("type")
            d = o.get("data") or {}
            if not isinstance(d, dict):
                continue
            if t in ("session.start", "session.resume"):
                model = d.get("selectedModel") or model
                ctx = d.get("context") or {}
                if isinstance(ctx, dict) and ctx.get("cwd"):
                    cwd = ctx["cwd"]
            elif t == "session.model_change":
                model = d.get("newModel") or model
            elif t == "user.message":
                content = d.get("content")
                if not isinstance(content, str):
                    content = ""
                turns.append(("user", content, _iso_from_any(o.get("timestamp")), None, None, ()))
            elif t == "assistant.message":
                content = d.get("content") if isinstance(d.get("content"), str) else ""
                tools = tuple(tr.get("name") or "tool" for tr in (d.get("toolRequests") or [])
                              if isinstance(tr, dict))
                reasoning = d.get("reasoningText") if isinstance(d.get("reasoningText"), str) else None
                turns.append(("assistant", content, _iso_from_any(o.get("timestamp")),
                              d.get("model"), reasoning, tools))
            elif t == "session.task_complete":
                s = d.get("summary")
                if isinstance(s, str) and s:
                    turns.append(("assistant", s, _iso_from_any(o.get("timestamp")), None, None, ()))
    return turns, model, cwd


def _events_exchanges(path: str, source: str, session: str, project, model) -> Iterator[Exchange]:
    turns, m, cwd = _events_turns(path)
    yield from _pair(source, session, turns, project or cwd, model or m)


def _copilot_cli(paths: list[str]) -> Iterator[Exchange]:
    for p in sorted(paths):
        if p.endswith("events.jsonl"):
            sdir = os.path.dirname(p)
            ypath = os.path.join(sdir, "workspace.yaml")
            sid = _yaml_field(ypath, "id") or os.path.basename(sdir)
            cwd = _yaml_field(ypath, "cwd")
            yield from _events_exchanges(p, "copilot-cli", sid, cwd, None)
        elif p.endswith(".json"):
            yield from _copilot_cli_history(p)


def _copilot_cli_history(path: str) -> Iterator[Exchange]:
    """Older Copilot CLI ~/.copilot/history-session-state/<id>.json."""
    data = _json_loads(_read_text(path))
    if not isinstance(data, dict):
        return
    sid = data.get("sessionId") or os.path.splitext(os.path.basename(path))[0]
    when0 = _iso_from_any(data.get("startTime"))
    turns = []
    for m in data.get("chatMessages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content
                              if isinstance(c, dict) and isinstance(c.get("text"), str))
        if not isinstance(content, str):
            content = ""
        if role == "user":
            turns.append(("user", content, when0, None, None, ()))
        elif role == "assistant":
            tools = tuple((tc.get("function") or {}).get("name") or "tool"
                          for tc in (m.get("tool_calls") or []) if isinstance(tc, dict))
            turns.append(("assistant", content, None, None, None, tools))
    yield from _pair("copilot-cli", sid, turns, data.get("cwd"), data.get("model"))


# ------------------------------------------------------------------ Cursor

def _cursor_bubble_turn(b: dict) -> tuple | None:
    t = b.get("type")
    if t in (1, "user", "1"):
        role = "user"
    elif t in (2, "ai", "assistant", "2"):
        role = "assistant"
    else:
        return None
    text = b.get("text") if isinstance(b.get("text"), str) else ""
    if not text and isinstance(b.get("rawText"), str):
        text = b["rawText"]
    reasoning = None
    th = b.get("thinking")
    if isinstance(th, dict) and isinstance(th.get("text"), str) and th["text"]:
        reasoning = th["text"]
    elif isinstance(th, str) and th:
        reasoning = th
    tools = ()
    tf = b.get("toolFormerData")
    if isinstance(tf, dict) and tf.get("name"):
        tools = (tf["name"],)
    model = None
    mi = b.get("modelInfo")
    if isinstance(mi, dict):
        model = mi.get("modelName")
    model = model or b.get("modelType") or b.get("model")
    ti = b.get("timingInfo") if isinstance(b.get("timingInfo"), dict) else {}
    when = _iso_from_any(b.get("createdAt") or ti.get("clientStartTime"))
    return (role, text, when, model if isinstance(model, str) else None, reasoning,
            tools if role == "assistant" else ())


def _cursor_workspace_map(paths: list[str]) -> dict[str, str]:
    """composerId -> workspace folder, from workspaceStorage state.vscdb files."""
    out: dict[str, str] = {}
    for p in paths:
        if os.path.basename(os.path.dirname(p)) == "globalStorage":
            continue
        folder = _vscode_project(p)
        if not folder:
            continue
        try:
            with _ReadOnlyDB(p) as conn:
                if "ItemTable" not in _tables(conn):
                    continue
                row = conn.execute("select value from ItemTable where key='composer.composerData'").fetchone()
        except sqlite3.DatabaseError:
            continue
        data = _json_loads(row[0]) if row else None
        if isinstance(data, dict):
            for c in data.get("allComposers") or []:
                if isinstance(c, dict) and c.get("composerId"):
                    out[c["composerId"]] = folder
    return out


def _cursor(paths: list[str]) -> Iterator[Exchange]:
    wsmap = _cursor_workspace_map(paths)
    for p in sorted(paths):
        try:
            with _ReadOnlyDB(p) as conn:
                tables = _tables(conn)
                if "cursorDiskKV" in tables:
                    yield from _cursor_composers(conn, wsmap, _vscode_project(p))
                if "ItemTable" in tables:
                    yield from _cursor_aichat(conn, _vscode_project(p))
        except sqlite3.DatabaseError:
            continue


def _cursor_composers(conn, wsmap: dict, project_default) -> Iterator[Exchange]:
    rows = conn.execute("select key, value from cursorDiskKV where key like 'composerData:%'").fetchall()
    for key, value in sorted(rows, key=lambda r: r[0]):
        data = _json_loads(value)
        if not isinstance(data, dict):
            continue
        cid = data.get("composerId") or key.split(":", 1)[1]
        bubbles = []
        conv = data.get("conversation")
        if isinstance(conv, list) and conv:
            bubbles = [b for b in conv if isinstance(b, dict)]
        else:
            for h in data.get("fullConversationHeadersOnly") or []:
                if not isinstance(h, dict) or not h.get("bubbleId"):
                    continue
                r = conn.execute("select value from cursorDiskKV where key=?",
                                 (f"bubbleId:{cid}:{h['bubbleId']}",)).fetchone()
                b = _json_loads(r[0]) if r else None
                if isinstance(b, dict):
                    if "type" not in b and "type" in h:
                        b["type"] = h["type"]
                    bubbles.append(b)
        turns = [t for t in (_cursor_bubble_turn(b) for b in bubbles) if t]
        if turns and turns[0][2] is None:
            w = _iso_from_any(data.get("createdAt"))
            turns[0] = (turns[0][0], turns[0][1], w) + turns[0][3:]
        model = None
        mc = data.get("modelConfig")
        if isinstance(mc, dict):
            model = mc.get("modelName")
        yield from _pair("cursor", cid, turns, wsmap.get(cid) or project_default, model)


def _cursor_aichat(conn, project) -> Iterator[Exchange]:
    row = conn.execute("select value from ItemTable where key="
                       "'workbench.panel.aichat.view.aichat.chatdata'").fetchone()
    data = _json_loads(row[0]) if row else None
    if not isinstance(data, dict):
        return
    for tab in data.get("tabs") or []:
        if not isinstance(tab, dict):
            continue
        tid = tab.get("tabId") or tab.get("id")
        if not tid:
            continue
        turns = [t for t in (_cursor_bubble_turn(b) for b in tab.get("bubbles") or []
                             if isinstance(b, dict)) if t]
        if turns and turns[0][2] is None:
            w = _iso_from_any(tab.get("lastSendTime") or tab.get("createdAt"))
            turns[0] = (turns[0][0], turns[0][1], w) + turns[0][3:]
        yield from _pair("cursor", str(tid), turns, project, None)


# --------------------------------------------------------------- exchanges

def exchanges(source: str, paths: list[str]) -> Iterator[Exchange]:
    """Yield whole exchanges from the given files of one source."""
    paths = list(paths)
    if source == "copilot-vscode":
        yield from _copilot_vscode(paths)
    elif source == "copilot-cli":
        yield from _copilot_cli(paths)
    elif source == "cursor":
        yield from _cursor(paths)
    elif source == "claude-code":
        raise ValueError("claude-code transcripts are read by tools/backfill.py")
    else:
        raise ValueError(f"unknown exchange source: {source}")


# ------------------------------------------------------------------- notes

def _frontmatter(text: str) -> dict:
    """Minimal YAML frontmatter reader: top-level scalars and one nested level."""
    out: dict = {}
    if not text.startswith("---"):
        return out
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    parent = None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        m = re.match(r"^(\s*)([A-Za-z0-9_.-]+):\s*(.*)$", line)
        if not m:
            continue
        indent, k, v = m.groups()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if indent and parent is not None:
            if isinstance(out.get(parent), dict):
                out[parent][k] = v
            continue
        if v == "":
            out[k] = {}
            parent = k
        else:
            out[k] = v
            parent = None
    return out


def _note_project(source: str, path: str, home: str, cache: dict) -> str | None:
    if source == "claude-memory":
        proj_dir = os.path.dirname(os.path.dirname(path))
        if proj_dir not in cache:
            cache[proj_dir] = (_claude_dir_cwd(proj_dir)
                               or _decode_claude_project_name(os.path.basename(proj_dir)))
        return cache[proj_dir]
    p = os.path.abspath(path)
    if p.startswith(os.path.join(home, ".claude") + os.sep) or \
       p.startswith(os.path.join(home, ".copilot") + os.sep) or \
       p.startswith(os.path.join(home, ".cursor") + os.sep):
        return None
    if os.sep + "workspaceStorage" + os.sep in p:
        return _vscode_project(p)
    if os.sep + "globalStorage" + os.sep in p or os.sep + "User" + os.sep + "prompts" in p:
        return None
    for marker in (os.sep + ".cursor" + os.sep, os.sep + ".github" + os.sep,
                   os.sep + ".claude" + os.sep):
        if marker in p:
            return p.split(marker)[0]
    return os.path.dirname(p)


def notes(source: str, paths: list[str], home: str = "~") -> Iterator[Note]:
    """Yield whole note files of one source."""
    if source not in NOTE_SOURCES:
        raise ValueError(f"unknown note source: {source}")
    home = _expand(home)
    cache: dict = {}
    for p in sorted(set(paths)):
        text = _read_text(p)
        if text is None:
            continue
        fm = _frontmatter(text) if p.endswith((".md", ".mdc")) else {}
        stem = os.path.basename(p)
        for ext in (".instructions.md", ".md", ".mdc", ".txt"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        title = fm.get("name") if isinstance(fm.get("name"), str) and fm.get("name") else None
        if not title:
            title = fm.get("description") if source == "cursor-rules" and isinstance(fm.get("description"), str) and fm.get("description") else None
        if not title:
            title = stem or os.path.basename(p)
        sha = hashlib.sha1(text.encode("utf-8", errors="surrogatepass")).hexdigest()
        yield Note(source=source, path=p, title=title, text=text, when=_mtime_iso(p),
                   project=_note_project(source, p, home, cache),
                   key=f"{source}:{p}:{sha}")


# -------------------------------------------------------------------- main

def _show(label: str, value) -> str:
    """Display only: first 200 chars of a field plus its full length.

    This preview limit applies to the printed sample alone; yielded data
    is never shortened.
    """
    if value is None:
        return f"  {label}: None"
    s = str(value)
    preview = s[:200]   # display-only preview, never applied to yielded data
    more = " ..." if len(s) > 200 else ""
    return f"  {label} ({len(s)} chars): {preview!r}{more}"


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--home", default="~")
    ap.add_argument("--sample", metavar="SOURCE")
    a = ap.parse_args(argv)
    found = discover(a.home)
    for s, ps in found.items():
        print(f"{s:22s} {len(ps):5d} files")
    if a.sample:
        s = a.sample
        ps = found.get(s, [])
        if s in EXCHANGE_SOURCES:
            items = list(exchanges(s, ps))
        elif s in NOTE_SOURCES:
            items = list(notes(s, ps, a.home))
        else:
            print(f"unknown source {s}")
            return 2
        print(f"\n{s}: {len(items)} items from {len(ps)} files")
        for it in items[:2]:
            print("-" * 60)
            for k, v in vars(it).items():
                print(_show(k, v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
