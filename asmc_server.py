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

Listens on 127.0.0.1 only, plus an optional Unix socket. Binding any other address needs --allow-remote and a
token: --token (one shared token) or --tokens (one per user); every request must then carry
"Authorization: Bearer <token>". Put TLS in front of it before it leaves a network you trust. Start it in a terminal
you keep open (or as a service); Ctrl+C closes every store cleanly.

  asmc_server.py --store ~/asmc-shared --port 8765
  asmc_server.py --stores-root ~/asmc-minds --port 8765 --socket /tmp/asmc.sock

The one-command start (picks the address, makes a key, prints both; stores under ~/asmc-server):
  asmc_server.py --quick                    # reachable on your network, with a key
  asmc_server.py --quick --local-only       # this machine only
  asmc_server.py --quick --user alice       # a key for another person (each user gets their own store)

Hosting several people (one store each):
  asmc_server.py --tokens /srv/asmc/tokens.json --add-user alice      # prints alice's token once; keep it
  asmc_server.py --stores-root /srv/asmc/stores --tokens /srv/asmc/tokens.json --idle-close 600 \
                 --max-store-mb 2048 --rate-per-min 120
  A user's token opens only /m/<their name>/... (and their subagents, <name>/<role>, write in the same store); in the
  shared layout it fixes which mind they speak as. The token file keeps only a hash of each token, and is read again
  when it changes, so adding or removing a user needs no restart. --token, if also given, is the host's own token
  and is not limited. Token users cannot use /export or /viewer, which write to a path on the server.
  --idle-close closes a store nobody has used for that many seconds (each open store holds a few hundred MB) and
  opens it again on the next request.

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
import collections
import contextlib
import hashlib
import ipaddress
import json
import os
import re
import secrets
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
    request, and ASMC's calls are quick). Each open store counts the requests using it, so closing an idle store
    never closes one a request is about to use."""

    def __init__(self, shared: str | None, root: str | None, asmc_path: str | None, log):
        self.shared, self.root, self.asmc_path, self.log = shared, root, asmc_path, log
        self.open: dict = {}          # key -> {"svc", "lock", "users", "last"}
        self.guard = threading.Lock()

    def key_for(self, mind_for_store: str | None) -> str:
        if self.shared:
            return self.shared
        if not mind_for_store:
            raise LookupError("this server keeps one store per mind: use /m/<mind>/<route>")
        return os.path.join(self.root, mind_for_store.split("/")[0])   # a subagent writes in its mind's store

    @contextlib.contextmanager
    def use(self, mind_for_store: str | None):
        key = self.key_for(mind_for_store)
        with self.guard:
            e = self.open.get(key)
            if e is None:
                svc = MemoryService(key, self.asmc_path, log=self.log)
                e = self.open[key] = {"svc": svc, "lock": threading.Lock(), "users": 0, "last": time.time()}
                self.log(f"opened {key} ({len(self.open)} open)")
            e["users"] += 1
        try:
            with e["lock"]:
                yield e["svc"]
                e["last"] = time.time()
        finally:
            with self.guard:
                e["users"] -= 1

    def get(self, mind_for_store: str | None):
        """Open the store now (used at start, so a store held by another program fails then, not later)."""
        with self.use(mind_for_store):
            pass

    def close_idle(self, idle_s: float) -> int:
        closed = 0
        with self.guard:
            for key, e in list(self.open.items()):
                if e["users"] == 0 and time.time() - e["last"] >= idle_s and key != self.shared:
                    with e["lock"]:
                        e["svc"].close()
                    del self.open[key]
                    closed += 1
                    self.log(f"closed {key} after {idle_s:.0f}s idle ({len(self.open)} open)")
        return closed

    def close_all(self):
        with self.guard:
            for key, e in self.open.items():
                with e["lock"]:
                    e["svc"].close()
                self.log(f"closed {key}")
            self.open.clear()


def token_hash(tok: str) -> str:
    return hashlib.sha256(tok.encode("utf-8")).hexdigest()


class Users:
    """Per-user tokens from a JSON file: {"users": {"<sha256 of token>": {"mind": "alice", "made": "..."}}}.
    Read again whenever the file changes."""

    def __init__(self, path: str | None):
        self.path, self.mtime, self.by_hash = path, None, {}
        self.lock = threading.Lock()

    def who(self, tok: str) -> str | None:
        if not self.path or not tok:
            return None
        with self.lock:
            try:
                m = os.stat(self.path).st_mtime_ns
            except OSError:
                m = None
            if m != self.mtime:
                self.mtime = m
                self.by_hash = load_users(self.path)
            u = self.by_hash.get(token_hash(tok))
            return u.get("mind") if u else None


def load_users(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return (json.load(f) or {}).get("users") or {}
    except FileNotFoundError:
        return {}


def save_users(path: str, users: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"users": users}, f, indent=1)
    os.replace(tmp, path)


class Limits:
    """Per-caller request rate (a one-minute window) and per-store size, for hosting other people."""

    def __init__(self, rate_per_min: int, max_store_mb: int):
        self.rate, self.max_bytes = rate_per_min, max_store_mb * 2**20
        self.hits: dict = collections.defaultdict(collections.deque)
        self.sizes: dict = {}          # store -> (when measured, bytes)
        self.lock = threading.Lock()

    def allow(self, who: str) -> bool:
        if not self.rate:
            return True
        now = time.time()
        with self.lock:
            q = self.hits[who]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.rate:
                return False
            q.append(now)
            return True

    def store_full(self, store: str) -> int | None:
        """The store's size in bytes if it is at or over the limit, else None. Measured at most once a minute."""
        if not self.max_bytes:
            return None
        with self.lock:
            when, size = self.sizes.get(store, (0, 0))
            if time.time() - when > 60:
                size = dir_bytes(store)
                self.sizes[store] = (time.time(), size)
        return size if size >= self.max_bytes else None


def dir_bytes(path: str) -> int:
    total = 0
    for dp, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(dp, f)).st_blocks * 512
            except OSError:
                pass
    return total


def make_handler(stores: Stores, token: str | None, log, users: Users | None = None, limits: Limits | None = None):
    users = users or Users(None)
    limits = limits or Limits(0, 0)

    class Handler(BaseHTTPRequestHandler):
        server_version = "asmc-server/1"
        _user = None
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
                auth = self.headers.get("Authorization", "")
                bearer = auth[7:] if auth.startswith("Bearer ") else ""
                host = bool(token) and secrets.compare_digest(bearer, token)
                user = None if host else users.who(bearer)
                self._user = user
                if (token or users.path) and not host and not user:
                    return self._send(401, {"ok": False, "error": "missing or wrong token"})
                if not limits.allow(user or "host"):
                    return self._send(429, {"ok": False, "error": f"over {limits.rate} requests a minute"})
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
                if user:
                    # a user's token opens only their own store, and speaks only as them or their subagents
                    mind = mind or user
                    if mind.split("/")[0] != user or (store_mind and store_mind.split("/")[0] != user):
                        return self._send(403, {"ok": False, "error": f"this token belongs to {user!r}"})
                    if path in ("/export", "/viewer"):
                        return self._send(403, {"ok": False, "error": f"{path} writes on the server; ask the host"})
                project = str(body.get("project") or self.headers.get("X-ASMC-Project") or "").strip()
                if path == "/health":
                    return self._send(200, {"ok": True, "time": now_iso(), "layout":
                                            "shared" if stores.shared else "per-mind",
                                            "store": stores.shared or stores.root})
                if user and path in ("/remember", "/journal"):
                    full = limits.store_full(stores.key_for(store_mind or mind))
                    if full is not None:
                        return self._send(507, {"ok": False, "error": f"the store is full ({full // 2**20} MB of "
                                                f"{limits.max_bytes // 2**20} MB); nothing was stored"})
                with stores.use(store_mind or mind) as svc:
                    result = self._call(svc, method, path, body, mind, project)
                return self._send(200, result)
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
                if self._user:
                    meta["mind"] = mind          # a token user's words are always stored under their own name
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
                if self._user:
                    meta["mind"] = mind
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


def lan_address() -> str:
    """This machine's address on the local network: the one the system would send from. A UDP connect sends no
    packet; it only asks the routing table. Falls back to 127.0.0.1 when there is no network."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def quick_banner(shown: str, port: int, user: str, key: str | None, tokens: str) -> str:
    url = f"http://{shown}:{port}"
    lines = ["", "=" * 72, "  ASMC memory server", "",
             f"  Address:  {url}", f"  User:     {user}"]
    if key:
        lines += [f"  Key:      {key}", "",
                  "  The key is shown this once; only its hash is kept. Save it now.",
                  "  Lost it? Run again with --new-key."]
    else:
        lines += ["  Key:      already made earlier (only its hash is kept, so it can't be shown again).",
                  "            Lost it? Run again with --new-key."]
    lines += ["", "  Use it from another machine or program:",
              f"    export ASMC_SERVER={url}",
              f"    export ASMC_SERVER_TOKEN={key or '<your key>'}",
              f"    export ASMC_MIND={user}",
              "    export ASMC_SERVER_PER_MIND=1",
              "    python3 manage.py start ...        # or any program using asmc_client.RemoteMemory",
              "", "  Or with curl:",
              f"    curl -s {url}/m/{user}/status -H 'Authorization: Bearer {key or '<your key>'}'",
              "", f"  Add a key for someone else: asmc_server.py --quick --user NAME   (keys in {tokens})",
              "  No TLS: keep it on a network you trust, or put a TLS proxy in front.",
              "  Ctrl+C stops it and closes every store cleanly.", "=" * 72, ""]
    return "\n".join(lines)


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=not {"--add-user", "--remove-user", "--quick"} & set(sys.argv))
    where.add_argument("--store", help="one store, shared by every mind that connects")
    where.add_argument("--stores-root", help="a folder holding one store per mind (/m/<mind>/...)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--socket", help="also listen on this Unix socket path")
    ap.add_argument("--token", default=os.environ.get("ASMC_SERVER_TOKEN"),
                    help="require Authorization: Bearer <token> (or set ASMC_SERVER_TOKEN)")
    ap.add_argument("--tokens", default=os.environ.get("ASMC_SERVER_TOKENS"),
                    help="a JSON file of per-user tokens (hashes only); each token opens only its user's store")
    ap.add_argument("--add-user", metavar="NAME", help="add NAME to --tokens, print their new token once, and exit")
    ap.add_argument("--remove-user", metavar="NAME", help="remove NAME's tokens from --tokens and exit (the store stays)")
    ap.add_argument("--idle-close", type=float, default=0,
                    help="close a store unused for this many seconds; it opens again on the next request (0: never)")
    ap.add_argument("--max-store-mb", type=int, default=0, help="per-user store size limit for writes (0: none)")
    ap.add_argument("--rate-per-min", type=int, default=0, help="per-user request limit per minute (0: none)")
    ap.add_argument("--allow-remote", action="store_true", help="allow a non-loopback --host (needs --token or --tokens)")
    ap.add_argument("--asmc-path", default=None, help="the ASMC library folder (default: ./asmc)")
    ap.add_argument("--quick", action="store_true",
                    help="one-command start: one store per user under --home, a key made and printed, the network "
                         "address picked and printed")
    ap.add_argument("--home", default="~/asmc-server", help="with --quick: where stores and the key file live")
    ap.add_argument("--user", default=None, help="with --quick: whose key to make (default: your login name)")
    ap.add_argument("--new-key", action="store_true", help="with --quick: make a new key even if the user has one")
    ap.add_argument("--local-only", action="store_true", help="with --quick: listen on this machine only")
    args = ap.parse_args()

    quick_key = None
    if args.quick:
        if args.store or args.stores_root or args.tokens:
            ap.error("--quick picks its own store folder and key file under --home; leave out --store/--stores-root/--tokens")
        home = os.path.abspath(os.path.expanduser(args.home))
        os.makedirs(home, mode=0o700, exist_ok=True)
        args.stores_root = os.path.join(home, "stores")
        args.tokens = os.path.join(home, "tokens.json")
        user = args.user or re.sub(r"[^A-Za-z0-9._-]", "", os.environ.get("USER") or "") or "me"
        if not MIND_RE.match(user) or "/" in user:
            ap.error(f"bad user name {user!r}: letters, digits, . _ - only, starting with a letter or digit")
        found = load_users(args.tokens)
        if args.new_key or not any(u.get("mind") == user for u in found.values()):
            quick_key = secrets.token_urlsafe(32)
            found[token_hash(quick_key)] = {"mind": user, "made": now_iso()}
            save_users(args.tokens, found)
        if args.local_only:
            args.host, shown = "127.0.0.1", "127.0.0.1"
        else:
            args.host, shown, args.allow_remote = "0.0.0.0", lan_address(), True
        args.quick_user, args.quick_shown = user, shown
        probe = socket.socket()
        probe.settimeout(1)
        try:
            running = probe.connect_ex(("127.0.0.1", args.port)) == 0
        finally:
            probe.close()
        if running:     # a server already runs here: the key file is re-read on change, so the new key works now
            print(quick_banner(shown, args.port, user, quick_key, args.tokens))
            print(f"A server is already listening on port {args.port}; if that is the --quick server, it picks up this key without a restart.")
            return 0

    if args.add_user or args.remove_user:
        if not args.tokens:
            ap.error("--add-user and --remove-user need --tokens FILE")
        found = load_users(args.tokens)
        if args.remove_user:
            keep = {h: u for h, u in found.items() if u.get("mind") != args.remove_user}
            save_users(args.tokens, keep)
            print(f"removed {len(found) - len(keep)} token(s) for {args.remove_user}; their store was not touched")
            return 0
        name = args.add_user
        if not MIND_RE.match(name) or "/" in name:
            ap.error(f"bad user name {name!r}: letters, digits, . _ - only, starting with a letter or digit")
        tok = secrets.token_urlsafe(32)
        found[token_hash(tok)] = {"mind": name, "made": now_iso()}
        save_users(args.tokens, found)
        print(f"user {name}'s token (shown once; only its hash is kept):\n{tok}")
        return 0

    try:
        loopback = args.host == "localhost" or ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not (args.allow_remote and (args.token or args.tokens)):
        ap.error(f"--host {args.host} is reachable from other machines: it needs --allow-remote and --token or --tokens")
    if args.tokens and not os.path.exists(args.tokens):
        ap.error(f"{args.tokens} does not exist yet: add a user first with --add-user NAME")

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

    handler = make_handler(stores, args.token, log, Users(args.tokens), Limits(args.rate_per_min, args.max_store_mb))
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
    if args.quick:
        print(quick_banner(args.quick_shown, args.port, args.quick_user, quick_key, args.tokens), flush=True)
    log(f"ASMC server: {'shared store ' + shared if shared else 'one store per mind under ' + root}")
    log(f"listening on http://{args.host}:{args.port}" + (f" and unix:{args.socket}" if args.socket else "")
        + (" (token required)" if args.token or args.tokens else "")
        + (f"; per-user tokens from {args.tokens}" if args.tokens else "")
        + (f"; idle stores close after {args.idle_close:.0f}s" if args.idle_close else ""))

    done = threading.Event()
    if args.idle_close:
        def reaper():
            while not done.wait(min(60.0, max(1.0, args.idle_close / 4))):
                stores.close_idle(args.idle_close)
        threading.Thread(target=reaper, daemon=True).start()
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
