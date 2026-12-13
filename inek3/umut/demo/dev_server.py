"""Local stand-in for the Modal app, standard library only: serves web/ and a fake API with the real response shape.

    python3 inek3/umut/demo/dev_server.py [--port 8771] [--boot-seconds 12]

For looking at the page and its states without a GPU. /v1/read answers with one of the stored test answers
(inek3/ege/demo/contract/stored_outputs.json), whatever image is sent: the answers shown for an upload are NOT a reading.
The real API is inek3/ege/demo/backend/ecg_demo_core.make_api, which modal_app.py serves.
"""
import argparse
import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
EGE = HERE.parents[1] / "ege" / "demo"
STATE = {"boot_at": 0.0, "warm_until": 0.0, "n": 0}


def find(path: str) -> Path | None:
    rel = path.lstrip("/") or "index.html"
    for root in (HERE / "web", EGE):  # the page's own files first, then Ege's upload.js, contract/ and gallery/
        f = (root / rel).resolve()
        if root.resolve() in f.parents and f.is_file():
            return f
    return None


class Handler(BaseHTTPRequestHandler):
    boot_seconds = 12.0

    def log_message(self, *a):
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _status(self) -> str:
        now = time.time()
        if STATE["warm_until"] > now:
            return "warm"
        if STATE["boot_at"] and now < STATE["boot_at"] + self.boot_seconds:
            return "starting"
        if STATE["boot_at"]:
            STATE["warm_until"], STATE["boot_at"] = now + 120, 0.0
            return "warm"
        return "cold"

    def _wake(self) -> str:
        s = self._status()
        if s == "cold":
            STATE["boot_at"] = time.time()
            return "starting"
        return s

    def do_GET(self):
        if self.path.split("?")[0] == "/v1/health":
            return self._json(200, {"status": self._status()})
        f = find(self.path.split("?")[0])
        if f is None:
            return self._json(404, {"detail": "not found"})
        body = f.read_bytes()
        self.send_response(200)
        self.send_header("content-type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length") or 0))
        if self.path == "/v1/wake":
            return self._json(200, {"status": self._wake()})
        if self.path == "/v1/read":
            if self._wake() == "starting":
                return self._json(503, {"status": "starting", "retry_after_s": 10})
            time.sleep(2.5)
            gallery = json.loads((EGE / "contract" / "stored_outputs.json").read_text())["gallery"]
            resp = dict(gallery[STATE["n"] % len(gallery)]["response"], reference=None, stored=None, mock=True)
            STATE["n"] += 1
            STATE["warm_until"] = time.time() + 120
            return self._json(200, resp)
        self._json(404, {"detail": "not found"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--boot-seconds", type=float, default=12)
    a = ap.parse_args()
    Handler.boot_seconds = a.boot_seconds
    print(f"http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
