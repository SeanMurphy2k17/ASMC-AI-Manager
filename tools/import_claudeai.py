#!/usr/bin/env python3
"""Import a claude.ai data export (conversations.json) into the ASMC memory, one exchange per entry.

    python import_claudeai.py --export ~/Downloads/claudeData/conversations-000/conversations.json [--dry-run]

Each assistant message is paired with the message it answered (parent_message_uuid). Everything in both is kept
whole and labelled: text, thinking, tool calls and their results, injected blocks, and the extracted text of
attached files; images and other files are named. Nothing is shortened. Each entry carries the time it happened
and the conversation's name, and is marked as coming from claude.ai, where the model is not recorded. Replies are tagged with mind
"claude.ai" (or --mind NAME), so a model reading a shared store sees them as another mind's words, not its own.
A ledger at <store>/claudeai_import.json holds the message ids already stored, so a stopped run continues.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def block_text(b: dict) -> str:
    t = b.get("type")
    if t == "text":
        return b.get("text") or ""
    if t == "thinking":
        return "[thinking]\n" + (b.get("thinking") or b.get("text") or "")
    if t == "tool_use":
        return f"[tool call: {b.get('name')}]\n" + json.dumps(b.get("input"), ensure_ascii=False, indent=1)
    if t == "tool_result":
        parts = []
        for c in b.get("content") or []:
            if isinstance(c, dict):
                parts.append(c.get("text") or json.dumps(c, ensure_ascii=False))
            else:
                parts.append(str(c))
        return f"[tool result: {b.get('name') or ''}]\n" + "\n".join(parts)
    if t == "injected_prompt_block":
        return "[injected block]\n" + (b.get("text") or json.dumps(b, ensure_ascii=False))
    if t == "image":
        return "[an image was attached]"
    if t == "document":
        return "[a document was attached]"
    if t == "flag":
        return ""
    return f"[{t}]\n" + json.dumps(b, ensure_ascii=False)


def message_text(m: dict) -> str:
    blocks = m.get("content") or []
    body = "\n\n".join(x for x in (block_text(b) for b in blocks) if x.strip()) if blocks else (m.get("text") or "")
    extra = []
    for a in m.get("attachments") or []:
        extra.append(f"[attached file: {a.get('file_name') or 'unnamed'}]\n{a.get('extracted_content') or ''}")
    for f in m.get("files") or []:
        extra.append(f"[file: {f.get('file_name') or f.get('file_uuid') or 'unnamed'}]")
    return "\n\n".join([body] + extra).strip()


def pairs(convs: list):
    for c in convs:
        name = (c.get("name") or "").strip() or "untitled"
        by_id = {m["uuid"]: m for m in c.get("chat_messages") or []}
        for m in c.get("chat_messages") or []:
            if m.get("sender") != "assistant":
                continue
            parent = by_id.get(m.get("parent_message_uuid"))
            if parent is not None and parent.get("sender") == "human":
                prompt = message_text(parent)
            elif parent is not None:
                prompt = "[the reply goes on from the previous reply in the same conversation]"
            else:
                prompt = "[the message this answered is not in the export]"
            answer = message_text(m)
            if not answer:
                continue
            yield {"id": m["uuid"], "conv": c.get("uuid"), "name": name, "ts": m.get("created_at") or c.get("created_at"),
                   "prompt": f"[claude.ai chat, \"{name}\"]\n{prompt}", "answer": answer}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--store", default="")
    ap.add_argument("--mind", default="claude.ai", help="who the replies read as in the memory block (default claude.ai); give your own model's name only if it should take this history as its own words")
    args = ap.parse_args()
    if args.store:
        os.environ["ASMC_STORE_DIR"] = args.store
    import asmc_local as asmc_daemon  # noqa: E402  (asmc_service in this process; reads ASMC_STORE_DIR)
    store = asmc_daemon.STORE
    convs = json.load(open(os.path.expanduser(args.export), encoding="utf-8"))
    items = sorted(pairs(convs), key=lambda p: p["ts"] or "")
    ledger_path = os.path.join(store, "claudeai_import.json")
    done = set(json.load(open(ledger_path))["done"]) if os.path.exists(ledger_path) else set()
    todo = [p for p in items if p["id"] not in done]
    print(json.dumps({"store": store, "conversations": len(convs), "exchanges": len(items), "already": len(items) - len(todo),
                      "to_store": len(todo), "chars": sum(len(p["prompt"]) + len(p["answer"]) for p in todo),
                      "first": todo[0]["ts"] if todo else None, "last": todo[-1]["ts"] if todo else None}), flush=True)
    if args.dry_run or not todo:
        return 0
    if not asmc_daemon.healthy():
        print("the store could not be opened (see above)", file=sys.stderr)
        return 2
    started, stored, dupes, failed = time.time(), 0, 0, 0

    def save():
        tmp = ledger_path + ".tmp"
        json.dump({"done": sorted(done)}, open(tmp, "w"))
        os.replace(tmp, ledger_path)

    for i, p in enumerate(todo, 1):
        body = {"situation": p["prompt"], "response": p["answer"], "when": p["ts"],
                "metadata": {"kind": "exchange", "source": "claude.ai", "mind": args.mind, "platform": "claude.ai", "project": "claude.ai",
                             "conversation": p["name"], "conversation_uuid": p["conv"], "message_uuid": p["id"],
                             "model": "claude.ai (not recorded in the export)"}}
        status, out = asmc_daemon.call("POST", "/remember", body, timeout=600)
        if isinstance(out, dict) and out.get("ok"):
            dupes += 1 if out.get("duplicate") else 0
            stored += 0 if out.get("duplicate") else 1
            done.add(p["id"])
        else:
            failed += 1
            print(f"[{i}/{len(todo)}] failed: {status} {out}", file=sys.stderr, flush=True)
            if failed >= 5 and stored == 0:
                break
        if i % 25 == 0 or i == len(todo):
            save()
            print(f"[{i}/{len(todo)}] stored={stored} duplicate={dupes} failed={failed} {time.time() - started:.0f}s", flush=True)
    save()
    print(json.dumps({"stored": stored, "duplicate": dupes, "failed": failed, "seconds": round(time.time() - started, 1)}))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
