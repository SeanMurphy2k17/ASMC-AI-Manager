"""A client for asmc_server.py with the same calls as asmc_service.MemoryService, so a program can use either the
in-process library or a shared server without changing anything else. Standard library only.

  mem = RemoteMemory("http://127.0.0.1:8765")             # shared store
  mem = RemoteMemory("unix:/tmp/asmc.sock", mind="qwen")    # names its mind on every request
  mem = RemoteMemory("http://127.0.0.1:8765", mind="qwen", per_mind=True)   # a --stores-root server
"""
import http.client
import json
import os
import socket
import urllib.parse


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class ServerError(RuntimeError):
    pass


class RemoteMemory:
    def __init__(self, url: str, mind: str | None = None, token: str | None = None, per_mind: bool = False,
                 timeout: float = 600.0, block_chars: int = 90000, recall_chars: int = 45000):
        self.url, self.mind, self.per_mind, self.timeout = url, mind, per_mind, timeout
        self.token = token or os.environ.get("ASMC_SERVER_TOKEN")
        if per_mind and not mind:
            raise ValueError("a per-mind server needs the mind's name")
        self.set_windows(block_chars, recall_chars)
        self.store = url

    # -- transport --------------------------------------------------------------------------------------------

    def _conn(self):
        if self.url.startswith("unix:"):
            return _UnixConnection(self.url[5:], self.timeout)
        u = urllib.parse.urlparse(self.url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=self.timeout)

    def _req(self, method: str, route: str, body: dict | None = None, mind: str | None = None) -> dict:
        mind = mind or self.mind
        path = (f"/m/{mind}" if self.per_mind else "") + route
        headers = {"Content-Type": "application/json"}
        if mind:
            headers["X-ASMC-Mind"] = mind
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = json.dumps(body or {}).encode("utf-8") if method == "POST" else None
        c = self._conn()
        try:
            c.request(method, path, body=data, headers=headers)
            r = c.getresponse()
            out = json.loads(r.read().decode("utf-8") or "{}")
        finally:
            c.close()
        if r.status >= 400:
            raise ServerError(f"{method} {path}: {r.status} {out.get('error')}")
        return out

    # -- the MemoryService calls manage.py and others use --------------------------------------------------------

    def set_windows(self, block_first: int, rest: int) -> None:
        self.block_first, self.recall_chars = int(block_first), int(rest)

    def health(self) -> dict:
        return self._req("GET", "/health")

    def context(self, query: str, project: str = "", recent_n: int = 8, l1: int = 5, l2: int = 6,
                project_recent: int = 3, associative: int = 3, include_mood: bool = True,
                in_context=None, session: str = "", exclude_after: str = "", mind: str | None = None) -> dict:
        return self._req("POST", "/context", {
            "query": query, "project": project, "recent": recent_n, "l1": l1, "l2": l2,
            "project_recent": project_recent, "associative": associative, "include_mood": include_mood,
            "in_context": sorted(in_context or ()), "session": session, "exclude_after": exclude_after,
            "block_first": self.block_first, "part_chars": self.recall_chars}, mind)

    def remember(self, situation: str, response: str, metadata: dict | None = None, when: str = "",
                 reasoning: str = "") -> dict:
        meta = dict(metadata or {})
        return self._req("POST", "/remember", {"situation": situation, "response": response, "metadata": meta,
                                               "when": when, "reasoning": reasoning}, meta.get("mind"))

    def journal(self, entry: str, metadata: dict | None = None) -> dict:
        meta = dict(metadata or {})
        return self._req("POST", "/journal", {"entry": entry, "metadata": meta}, meta.get("mind"))

    def recall(self, query: str, k: int = 8, source: str = "any", mind: str | None = None,
               project: str | None = None, me: str | None = None) -> dict:
        return self._req("POST", "/recall", {"query": query, "k": k, "source": source, "filter_mind": mind or "",
                                             "filter_project": project or "", "part_chars": self.recall_chars}, me)

    def part(self, result_id: str, n) -> str:
        return self._req("POST", "/part", {"id": result_id, "part": n})["text"]

    def read_mood(self, mind: str | None = None):
        out = self._req("GET", "/mood", mind=mind)
        return out.get("mood"), out.get("updated")

    def write_mood(self, mood: str, mind: str | None = None) -> dict:
        return self._req("POST", "/mood", {"mood": mood}, mind)

    def status(self, mind: str | None = None) -> dict:
        return self._req("GET", "/status", mind=mind)

    def status_text(self, mind: str | None = None) -> str:
        return self.status(mind).get("text", "")

    def add_usage(self, tokens: int, every: int) -> dict:
        return self._req("POST", "/usage", {"tokens": tokens, "every": every})

    def sleep(self, wait: bool = False) -> dict:
        return self._req("POST", "/sleep", {"wait": wait})

    def export(self, dest: str) -> dict:
        return self._req("POST", "/export", {"path": dest})

    def viewer(self) -> dict:
        return self._req("POST", "/viewer", {})

    def close(self) -> None:
        pass                      # the server owns the store; nothing to close here
