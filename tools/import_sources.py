"""Import other AI tools' chats and memory notes into an ASMC store, whole, tagged with where they came from.

Sources (found by tools/chat_sources.py on this machine; Linux, macOS and Windows paths):
  copilot-vscode   GitHub Copilot chats in VS Code (workspaceStorage chatSessions, transcripts, session-store.db)
  copilot-cli      GitHub Copilot CLI sessions (~/.copilot/session-state)
  cursor           Cursor chats (state.vscdb: composer and older aichat data)
  claude-memory    Claude Code memory notes (~/.claude/projects/*/memory/*.md)
  claude-md        CLAUDE.md files
  cursor-rules     .cursorrules and .cursor/rules/*.mdc
  copilot-instructions  .github/copilot-instructions.md and *.instructions.md
  copilot-memory   Copilot memory-tool files
Claude Code transcripts themselves come in through backfill.py; claude.ai exports through import_claudeai.py.

Every exchange keeps its prompt, reply and the model's reasoning whole, with its time, project, model and source,
and `mind` set to the tool that wrote it, so a store shared by several minds can tell whose words are whose. A
ledger in <store>/backfill.json (under "sources") remembers what was stored, so running again stores only what
is new. Projects in <store>/excluded-projects.txt are refused by the store.

  import_sources.py --list                       what is on this machine, nothing stored
  import_sources.py --dry-run [--sources a,b]    what would be stored
  import_sources.py [--sources a,b] [--project PREFIX] --store DIR
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chat_sources  # noqa: E402

MIND = {"copilot-vscode": "copilot", "copilot-cli": "copilot", "cursor": "cursor", "claude-memory": "claude-code",
        "claude-md": "claude-code", "cursor-rules": "cursor", "copilot-instructions": "copilot",
        "copilot-memory": "copilot"}


def items(found: dict, wanted: list, project_prefix: str | None):
    for src in wanted:
        paths = found.get(src) or []
        if not paths:
            continue
        gen = chat_sources.exchanges(src, paths) if src in chat_sources.EXCHANGE_SOURCES else chat_sources.notes(src, paths)
        for it in gen:
            if project_prefix and not (it.project or "").startswith(project_prefix):
                continue
            yield src, it


def body_of(src: str, it) -> dict:
    meta = {"source": src, "mind": MIND.get(src, src), "project": it.project, "platform": it.project,
            "import_key": it.key}
    if isinstance(it, chat_sources.Exchange):
        meta.update({"kind": "exchange", "session": it.session, "model": it.model})
        return {"situation": it.situation, "response": it.response, "when": it.when or "",
                "reasoning": it.reasoning or "", "metadata": meta}
    meta.update({"kind": "note", "path": it.path, "title": it.title})
    return {"situation": f"Memory note \"{it.title}\" ({src}, {it.path})", "response": it.text,
            "when": it.when or "", "metadata": meta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=os.environ.get("ASMC_STORE_DIR"))
    ap.add_argument("--sources", default="", help="comma list (default: every source found)")
    ap.add_argument("--project", default=None, help="only items whose project path starts with this")
    ap.add_argument("--home", default="~", help="home folder to search (default ~)")
    ap.add_argument("--list", action="store_true", help="show what is on this machine and stop")
    ap.add_argument("--dry-run", action="store_true", help="count what would be stored, store nothing")
    ap.add_argument("--all", action="store_true", help="ignore the ledger")
    args = ap.parse_args()

    found = chat_sources.discover(args.home)
    every = list(chat_sources.EXCHANGE_SOURCES) + list(chat_sources.NOTE_SOURCES)
    if args.list:
        for s in every:
            print(f"{s:22} {len(found.get(s) or []):5d} files")
        return 0
    wanted = [s.strip() for s in args.sources.split(",") if s.strip()] or [s for s in every if found.get(s)]
    unknown = [s for s in wanted if s not in every]
    if unknown:
        ap.error(f"unknown source(s) {unknown}; known: {every}")
    if not args.store:
        ap.error("give --store DIR (or set ASMC_STORE_DIR)")
    store = os.path.abspath(os.path.expanduser(args.store))
    os.environ["ASMC_STORE_DIR"] = store
    ledger_path = os.path.join(store, "backfill.json")
    try:
        with open(ledger_path, encoding="utf-8") as fh:
            ledger = json.load(fh)
    except (OSError, json.JSONDecodeError):
        ledger = {}
    done = ledger.setdefault("sources", {})

    todo = [(s, it) for s, it in items(found, wanted, args.project) if args.all or it.key not in done]
    todo.sort(key=lambda p: p[1].when or "")
    by = {}
    for s, it in todo:
        by[s] = by.get(s, 0) + 1
    chars = sum(len(b["situation"]) + len(b["response"]) + len(b.get("reasoning", "")) for b in (body_of(s, it) for s, it in todo))
    print(json.dumps({"store": store, "to_store": len(todo), "by_source": by, "chars": chars}))
    if args.dry_run or not todo:
        return 0

    import asmc_local  # noqa: E402  (opens the store only now)
    if not asmc_local.healthy():
        return 2

    def save() -> None:
        tmp = ledger_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(ledger, fh, indent=2)
        os.replace(tmp, ledger_path)

    stored = dupes = failed = no_reply = 0
    t0 = time.time()
    for i, (s, it) in enumerate(todo, 1):
        _status, out = asmc_local.call("POST", "/remember", body_of(s, it))
        if out.get("ok"):
            dupes += 1 if out.get("duplicate") else 0
            stored += 0 if out.get("duplicate") else 1
            done[it.key] = it.when or ""
        elif out.get("reason") == "empty":
            no_reply += 1                      # a prompt with no reply text (cut-off session, tool calls only)
            done[it.key] = "no reply"
        else:
            failed += 1
            print(f"[{i}] not stored ({out.get('reason') or out.get('error')}): {s} {it.key}", file=sys.stderr)
        if i % 25 == 0 or i == len(todo):
            save()
            print(f"[{i}/{len(todo)}] stored={stored} duplicate={dupes} no_reply={no_reply} failed={failed} {time.time() - t0:.0f}s",
                  flush=True)
    save()
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
