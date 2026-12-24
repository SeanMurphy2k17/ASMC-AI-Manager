"""Stands in for the asmc-memory plugin daemon's module inside the importers (backfill.py, import_claudeai.py):
the same STORE, healthy() and call() they use, backed by asmc_service in this process instead of a daemon over a
socket. One owner per store: if another program has the store open, healthy() says so and nothing is written."""
import atexit
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
STORE = os.path.abspath(os.path.expanduser(os.environ.get("ASMC_STORE_DIR") or os.path.join(os.path.dirname(HERE), "memory")))
_svc = None


def _service():
    global _svc
    if _svc is None:
        from asmc_service import MemoryService  # noqa: WPS433
        _svc = MemoryService(STORE)
        atexit.register(_svc.close)
    return _svc


def healthy() -> bool:
    try:
        _service()
        return True
    except Exception as e:  # noqa: BLE001 (StoreBusy, or a store that will not open)
        print(f"cannot open the store: {e}", file=sys.stderr)
        return False


def call(method: str, path: str, body: dict = None, timeout=None):
    body = body or {}
    if method == "POST" and path == "/remember":
        return 200, _service().remember(body.get("situation", ""), body.get("response", ""), body.get("metadata"),
                                        body.get("when", ""), reasoning=body.get("reasoning") or "")
    return 404, {"ok": False, "reason": f"{method} {path} is not served here"}
