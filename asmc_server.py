#!/usr/bin/env python3
"""ASMC memory server: one process owns the store(s); any program on this machine reads and writes through it.

ASMC lets one process own a store at a time (FAISS and LMDB are not safe with two writers). This server is that one
owner, so several programs -- manage.py instances, a Claude API mind, a Qwen mind, short-lived subagents, scripts --
can share memory at once without talking to each other. It is a thin layer over asmc_service.MemoryService: the
same calls, over HTTP, with JSON in and out. Standard library only, so it runs on a Raspberry Pi or a Jetson.

Two layouts:
  --store DIR         one shared store. Minds share it and are told apart by the mind each request names
                      (X-ASMC-Mind header or "mind" in the body): each reads its own words as "You", every other
                      mind's under that mind's name, and keeps its own mood.
  --stores-root DIR   one store per mind: requests go to /m/<mind>/<route> and each mind gets DIR/<mind>,
                      opened the first time it is asked for. Minds never see each other's memories.

Listens on 127.0.0.1 only, plus an optional Unix socket. Binding any other address needs both --allow-remote and
--token (every request must then carry "Authorization: Bearer <token>"); put TLS in front of it before it leaves a
network you trust. Start it in a terminal you keep open; Ctrl+C closes every store cleanly.

  asmc_server.py --store ~/asmc-shared --port 8765
  asmc_server.py --stores-root ~/asmc-minds --port 8765 --socket /tmp/asmc.sock

Routes (POST takes a JSON body; GET takes none):
  GET  /health                       {"ok": true, ...}
  GET  /status                       the store's state, as memory_status shows it ("text") and as data
  POST /context    {query, project, mind, recent, l1, l2, project_recent, associative, include_mood,
                    in_context: [...], session, exclude_after, block_first, part_chars}   the memory block
  POST /remember   {situation, response, reasoning, when, metadata, mind, project}        store one exchange
  POST /recall     {query, k, source, filter_mind, filter_project, mind, part_chars}      search
  POST /part       {id, part}                                                             part n of a result
  POST /journal    {entry, metadata, mind, project}                                       a journal entry
  GET  /mood  (mind from header)  |  POST /mood {mood, mind}                              mood, per mind
  POST /usage      {tokens, every}                                                        sleep by use
  POST /sleep      {wait}                                                                 re-link memories now
  POST /export     {path}                                                                 a checked copy
  POST /viewer     {}                                                                     the 3D viewer page
In the per-mind layout every route is under /m/<mind>/.
"""
import argparse
import ipaddress
import json
import os
import re
import signal
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from asmc_service import MemoryService, StoreBusy, now_iso  # noqa: E402

MIND_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(/[A-Za-z0-9][A-Za-z0-9._-]{0,63})?$")
MAX_BODY = 512 * 2**20          # a request body this big is refused (whole exchanges can be long; this is not a cut)


class Stores:
    """The open stores, each with its own lock: one request at a time per store (the reading windows are set per
    request, and ASMC's calls are quick)."""

    def __init__(self, shared: str | None, root: str | None, asmc_path: str | None, log):
        self.shared, self.root, self.asmc_path, self.log = shared, root, asmc_path, log
        self.open: dict = {}
        self.guard = threading.Lock()

    def get(self, mind_for_store: str | None):
        if self.shared:
            key = self.shared
        else:
            if not mind_for_store:
                raise LookupError("this server keeps one store per mind: use /m/<mind>/<route>")
            key = os.path.join(self.root, mind_for_store.split("/")[0])   # a subagent writes in its mind's store
        with self.guard:
            if key not in self.open:
                svc = MemoryService(key, self.asmc_path, log=self.log)
                self.open[key] = (svc, threading.Lock())
            return self.open[key]

    def close_all(self):
        with self.guard:
            for key, (svc, lk) in self.open.items():
                with lk:
                    svc.close()
                self.log(f"closed {key}")
            self.open.clear()


def make_handler(stores: Stores, token: str | None, log):
    class Handler(BaseHTTPRequestHandler):
        server_version = "asmc-server/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):          # one line per request, through our log
            log(f"{self.address_string()} {fmt % args}")

        def address_string(self):
            return self.client_address[0] if isinstance(self.client_address, tuple) else "unix"

        def _send(self, code: int, obj) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError(f"request body of {n} bytes is over the {MAX_BODY} limit")
            if not n:
                return {}
            obj = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("the body must be a JSON object")
            return obj

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def _route(self, method: str) -> None:
            try:
                if token and self.headers.get("Authorization", "") != f"Bearer {token}":
                    return self._send(401, {"ok": False, "error": "missing or wrong token"})
                body = self._body() if method == "POST" else {}
                path = self.path.split("?", 1)[0].rstrip("/") or "/"
                store_mind = None
                if path.startswith("/m/"):
                    rest = path[3:]
                    # a mind name may hold one "/" (mind/role), so the route is the last segment
                    store_mind, _, route = rest.rpartition("/")
                    path = "/" + route
                    if not MIND_RE.match(store_mind or ""):
                        return self._send(400, {"ok": False, "error": f"bad mind name {store_mind!r}"})
                mind = (store_mind or body.get("mind") or self.headers.get("X-ASMC-Mind") or "").strip() or None
                if mind and not MIND_RE.match(mind):
                    return self._send(400, {"ok": False, "error": f"bad mind name {mind!r}"})
                project = str(body.get("project") or self.headers.get("X-ASMC-Project") or "").strip()
                if path == "/health":
                    return self._send(200, {"ok": True, "time": now_iso(), "layout":
                                            "shared" if stores.shared else "per-mind",
                                            "store": stores.shared or stores.root})
                svc, lk = stores.get(store_mind or mind)
                with lk:
                    return self._send(200, self._call(svc, method, path, body, mind, project))
            except StoreBusy as e:
                return self._send(409, {"ok": False, "error": str(e)})
            except LookupError as e:
                return self._send(404, {"ok": False, "error": str(e)})
            except (ValueError, TypeError) as e:
                return self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:  # noqa: BLE001 (one bad request must not take the server down)
                log(f"error on {self.path}: {e!r}")
                return self._send(500, {"ok": False, "error": repr(e)})

        @staticmethod
        def _windows(svc, body):
            first = int(body.get("block_first") or 90000)
            rest = int(body.get("part_chars") or min(45000, first))
            svc.set_windows(first, rest)

        def _call(self, svc, method, path, body, mind, project):
            if path == "/status" and method == "GET":
                return {"ok": True, "text": svc.status_text(mind), **svc.status(mind)}
            if path == "/context" and method == "POST":
                self._windows(svc, body)
                return {"ok": True, **svc.context(
                    str(body.get("query") or ""), project,
                    recent_n=int(body.get("recent", 8)), l1=int(body.get("l1", 5)), l2=int(body.get("l2", 6)),
                    project_recent=int(body.get("project_recent", 3)), associative=int(body.get("associative", 3)),
                    include_mood=bool(body.get("include_mood", True)), in_context=body.get("in_context") or (),
                    session=str(body.get("session") or ""), exclude_after=str(body.get("exclude_after") or ""),
                    mind=mind)}
            if path == "/remember" and method == "POST":
                meta = dict(body.get("metadata") or {})
                if mind:
                    meta.setdefault("mind", mind)
                if project:
                    meta.setdefault("project", project)
                return svc.remember(str(body.get("situation") or ""), str(body.get("response") or ""), meta,
                                    str(body.get("when") or ""), reasoning=str(body.get("reasoning") or ""))
            if path == "/recall" and method == "POST":
                self._windows(svc, body)
                return {"ok": True, **svc.recall(str(body.get("query") or ""), body.get("k") or 8,
                                                 str(body.get("source") or "any"),
                                                 (body.get("filter_mind") or "").strip() or None,
                                                 (body.get("filter_project") or "").strip() or None, mind)}
            if path == "/part" and method == "POST":
                return {"ok": True, "text": svc.part(str(body.get("id") or ""), body.get("part") or 2)}
            if path == "/journal" and method == "POST":
                meta = dict(body.get("metadata") or {})
                if mind:
                    meta.setdefault("mind", mind)
                if project:
                    meta.setdefault("project", project)
                return svc.journal(str(body.get("entry") or ""), meta)
            if path == "/mood" and method == "GET":
                mood, updated = svc.read_mood(mind)
                return {"ok": True, "mood": mood, "updated": updated, "mind": mind}
            if path == "/mood" and method == "POST":
                mood = str(body.get("mood") or "").strip()
                if not mood:
                    raise ValueError("empty mood")
                return {"ok": True, **svc.write_mood(mood, mind)}
            if path == "/usage" and method == "POST":
                return {"ok": True, **svc.add_usage(int(body.get("tokens") or 0), int(body.get("every") or 0))}
            if path == "/sleep" and method == "POST":
                return {"ok": True, **svc.sleep(wait=bool(body.get("wait")))}
            if path == "/export" and method == "POST":
                if not body.get("path"):
                    raise ValueError("give a destination folder as path")
                return svc.export(str(body["path"]))
            if path == "/viewer" and method == "POST":
                return {"ok": True, **svc.viewer()}
            raise LookupError(f"no route {method} {path}")

    return Handler


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--store", help="one store, shared by every mind that connects")
    where.add_argument("--stores-root", help="a folder holding one store per mind (/m/<mind>/...)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--socket", help="also listen on this Unix socket path")
    ap.add_argument("--token", default=os.environ.get("ASMC_SERVER_TOKEN"),
                    help="require Authorization: Bearer <token> (or set ASMC_SERVER_TOKEN)")
    ap.add_argument("--allow-remote", action="store_true", help="allow a non-loopback --host (needs --token)")
    ap.add_argument("--asmc-path", default=None, help="the ASMC library folder (default: ./asmc)")
    args = ap.parse_args()

    try:
        loopback = args.host == "localhost" or ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not (args.allow_remote and args.token):
        ap.error(f"--host {args.host} is reachable from other machines: it needs --allow-remote and --token")

    log = lambda msg: print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)  # noqa: E731
    shared = os.path.abspath(os.path.expanduser(args.store)) if args.store else None
    root = os.path.abspath(os.path.expanduser(args.stores_root)) if args.stores_root else None
    stores = Stores(shared, root, args.asmc_path, log)
    if shared:
        try:
            stores.get(None)        # open it now, so a store held by another program fails at start, not later
        except StoreBusy as e:
            print(e, file=sys.stderr)
            return 2
    else:
        os.makedirs(root, exist_ok=True)

    handler = make_handler(stores, args.token, log)
    servers = [ThreadingHTTPServer((args.host, args.port), handler)]
    servers[0].daemon_threads = True
    if args.socket:
        if os.path.exists(args.socket):
            probe = socket.socket(socket.AF_UNIX)
            try:
                probe.connect(args.socket)
                print(f"{args.socket} is in use by another server", file=sys.stderr)
                return 2
            except OSError:
                os.unlink(args.socket)        # left behind by a server that is gone
            finally:
                probe.close()
        servers.append(UnixHTTPServer(args.socket, handler))
        os.chmod(args.socket, 0o600)         # this user only
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    log(f"ASMC server: {'shared store ' + shared if shared else 'one store per mind under ' + root}")
    log(f"listening on http://{args.host}:{args.port}" + (f" and unix:{args.socket}" if args.socket else "")
        + (" (token required)" if args.token else ""))

    done = threading.Event()
    signal.signal(signal.SIGINT, lambda *a: done.set())
    signal.signal(signal.SIGTERM, lambda *a: done.set())
    done.wait()
    log("stopping: closing stores")
    for s in servers:
        s.shutdown()
        s.server_close()
    if args.socket and os.path.exists(args.socket):
        os.unlink(args.socket)
    stores.close_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
