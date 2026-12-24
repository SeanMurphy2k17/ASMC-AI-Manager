#!/usr/bin/env python3
"""Import a ChatGPT data export (conversations.json) into the ASMC memory, one exchange per entry.

    python import_chatgpt.py --export ~/Downloads/chatgpt-export/conversations.json [--dry-run]

A ChatGPT conversation is a tree: editing a prompt or regenerating a reply starts a new branch. Every branch is
kept. Each exchange is one of your messages and everything that answered it, in order, up to your next message:
the reply text, code it ran and the output, browsing results, reasoning summaries, and named images and files.
Nothing is shortened. Hidden system messages and the custom-instructions block are not exchanges and are not stored.
Each entry carries the time it happened, the conversation's title and the model named in the export, and is
tagged with mind "chatgpt" (or --mind NAME), so a store shared by several minds keeps these words apart from its own.
A ledger at <store>/chatgpt_import.json holds the ids already stored, so a stopped run continues.
"""
import argparse
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def part_text(p) -> str:
    if isinstance(p, str):
        return p
    if not isinstance(p, dict):
        return str(p)
    t = p.get("content_type") or ""
    if t == "image_asset_pointer":
        return "[an image]"
    if t == "audio_transcription":
        return p.get("text") or ""
    if t in ("audio_asset_pointer", "real_time_user_audio_video_asset_pointer"):
        return "[audio]"
    if "text" in p and isinstance(p["text"], str):
        return p["text"]
    return f"[{t or 'part'}]\n" + json.dumps(p, ensure_ascii=False)


def content_text(c: dict) -> str:
    t = c.get("content_type")
    if t in ("text", "multimodal_text"):
        return "\n".join(x for x in (part_text(p) for p in c.get("parts") or []) if x.strip())
    if t == "code":
        return f"[code{(' ' + c['language']) if c.get('language') and c['language'] != 'unknown' else ''}]\n" + (c.get("text") or "")
    if t == "execution_output":
        return "[output]\n" + (c.get("text") or "")
    if t == "thoughts":
        return "[thinking]\n" + "\n\n".join(
            "\n".join(x for x in (th.get("summary") or "", th.get("content") or "") if x) for th in c.get("thoughts") or [])
    if t == "reasoning_recap":
        return "[" + (c.get("content") or "reasoning") + "]"
    if t == "tether_quote":
        return f"[quote: {c.get('title') or ''} {c.get('url') or ''}]\n" + (c.get("text") or "")
    if t == "tether_browsing_display":
        return "[browsing]\n" + (c.get("result") or "")
    if t == "system_error":
        return f"[error: {c.get('name') or ''}]\n" + (c.get("text") or "")
    if t == "user_editable_context":
        return ""
    return f"[{t}]\n" + json.dumps(c, ensure_ascii=False)


def message_text(m: dict) -> str:
    role = (m.get("author") or {}).get("role")
    body = content_text(m.get("content") or {})
    names = [a.get("name") or a.get("id") or "unnamed" for a in (m.get("metadata") or {}).get("attachments") or []]
    if names:
        body = "\n".join([body] + [f"[attached file: {n}]" for n in names]).strip()
    if role == "tool" and body:
        name = (m.get("author") or {}).get("name") or "tool"
        body = f"[tool: {name}]\n{body}"
    return body.strip()


def hidden(m: dict) -> bool:
    md = m.get("metadata") or {}
    return bool(md.get("is_visually_hidden_from_conversation")) or (m.get("author") or {}).get("role") == "system"


def when(m: dict, conv: dict):
    t = m.get("create_time") or conv.get("create_time")
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat() if t else None


def pairs(convs: list):
    for c in convs:
        title = (c.get("title") or "").strip() or "untitled"
        cid = c.get("conversation_id") or c.get("id") or title
        nodes = c.get("mapping") or {}

        def role(nid):
            m = (nodes.get(nid) or {}).get("message")
            return (m.get("author") or {}).get("role") if m else None

        # A reply ends where the branch ends or where your next message starts; walk back to your message from there.
        for nid, n in nodes.items():
            m = n.get("message")
            if not m or role(nid) in (None, "user", "system") or hidden(m):
                continue
            kids = n.get("children") or []
            if kids and not all(role(k) == "user" for k in kids):
                continue
            chain, cur = [], nid
            while cur and role(cur) != "user":
                mm = (nodes.get(cur) or {}).get("message")
                if mm and not hidden(mm):
                    chain.append(mm)
                cur = (nodes.get(cur) or {}).get("parent")
            chain.reverse()
            answer = "\n\n".join(x for x in (message_text(x) for x in chain) if x)
            if not answer:
                continue
            if cur:
                prompt = message_text(nodes[cur]["message"]) or "[an empty message]"
            else:
                prompt = "[ChatGPT spoke first in this conversation]"
            models = [x.get("metadata", {}).get("model_slug") for x in chain if x.get("metadata", {}).get("model_slug")]
            yield {"id": f"{cid}:{nid}", "conv": cid, "name": title, "ts": when(chain[-1], c),
                   "model": models[-1] if models else "not recorded in the export",
                   "prompt": f"[ChatGPT chat, \"{title}\"]\n{prompt}", "answer": answer}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="conversations.json from the unzipped ChatGPT export")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--store", default="")
    ap.add_argument("--mind", default="chatgpt", help="who the replies read as in the memory block (default chatgpt); give your own model's name only if it should take this history as its own words")
    args = ap.parse_args()
    if args.store:
        os.environ["ASMC_STORE_DIR"] = args.store
    import asmc_local as asmc_daemon  # noqa: E402  (asmc_service in this process; reads ASMC_STORE_DIR)
    store = asmc_daemon.STORE
    convs = json.load(open(os.path.expanduser(args.export), encoding="utf-8"))
    items = sorted(pairs(convs), key=lambda p: p["ts"] or "")
    ledger_path = os.path.join(store, "chatgpt_import.json")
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
                "metadata": {"kind": "exchange", "source": "chatgpt", "mind": args.mind, "platform": "chatgpt",
                             "project": "chatgpt", "conversation": p["name"], "conversation_id": p["conv"],
                             "message_id": p["id"], "model": p["model"]}}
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
