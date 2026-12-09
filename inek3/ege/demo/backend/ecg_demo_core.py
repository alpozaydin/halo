"""Demo backend core: the request the demo sends, the parsing it applies and the public HTTP API. No Modal import.

The request contract is NOT defined here. It comes from two places, imported, never retyped:
- ``glimmer_serving`` (research/deep/r2-serving/glimmer_serving.py, CONTRACT v1): server argv, ``ecg_request`` body
  (temperature 0, reasoning_effort "low" top-level, max_tokens 1536, logprob_token_ids for exact P(yes)),
  ``prepare_image`` (render.py:74-79 resize to 2016x1568, JPEG q92), ``parse_reply``, ``statement_probs``.
- ``inek3.ecg.report`` (Alp's team code): ``build_question`` (the user text) and ``parse_answer`` (the eval parser).
There is no system message (CONTRACT v3 item 15): training rows have none (build_dataset.py:81-85), so the template's
default system block is part of the trained prompt; a client system message would replace it.

``modal_app.py`` wraps this for Modal; ``local_server.py`` runs the same API against r2-serving's stub_server.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
# Local layout: research/deep/r2-demo/backend -> research/deep/r2-serving; team repo for inek3. In the Modal image
# both are copied next to this file (/root), so the first sys.path entry already finds them.
for p in (HERE, HERE.parent.parent / "r2-serving",
          Path(os.environ.get("INEK3_ROOT", "/Users/egemert/Developer/halo-competition/team-repos/halo-private"))):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.append(str(p))

import glimmer_serving as gs  # noqa: E402

try:  # module level so FastAPI can resolve the handler annotations; the GPU image does not need fastapi
    from fastapi import Body, Request
except ImportError:  # pragma: no cover
    Body = Request = None
from inek3.ecg.report import STATEMENTS, build_question, parse_answer  # noqa: E402

SCHEMA = "ecg-read/v1"
MODELS = {"base": gs.BASE_NAME, "ecg": gs.LORA_NAME}  # demo key -> vLLM served name
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000  # refuse decompression bombs before resizing

assert tuple(STATEMENTS) == tuple(gs.STATEMENTS), "team statement order and serving contract disagree"


@dataclass(frozen=True)
class DemoConfig:
    """Deploy-time switches. ``with_heart_rate`` MUST equal what the adapter's training rows used
    (build_dataset.py --heart-rates); the question text changes with it."""

    with_heart_rate: bool
    upload_fit: str = "pad"  # gs.prepare_image fit: "pad" (contract v3 advice for phone uploads) or "stretch"
    adapter_id: str = ""
    adapter_revision: str = ""

    @staticmethod
    def from_env() -> "DemoConfig":
        hr = os.environ.get("ECG_WITH_HEART_RATE")
        if hr not in ("0", "1"):
            raise RuntimeError("set ECG_WITH_HEART_RATE to 0 or 1 to match the adapter's training rows")
        return DemoConfig(with_heart_rate=hr == "1", upload_fit=os.environ.get("ECG_UPLOAD_FIT") or "pad",
                          adapter_id=os.environ.get("ECG_ADAPTER_ID", ""),
                          adapter_revision=os.environ.get("ECG_ADAPTER_REVISION", ""))


def question(cfg: DemoConfig) -> str:
    q = build_question(cfg.with_heart_rate)
    assert q == gs.ecg_question(cfg.with_heart_rate), "report.py and glimmer_serving disagree on the question"
    return q


def request_body(model_key: str, jpeg: bytes, cfg: DemoConfig) -> dict:
    """The exact chat-completions body for one model. Identical to gs.ecg_request (tests diff them)."""
    return gs.ecg_request(MODELS[model_key], jpeg, question(cfg))


def contract_summary(cfg: DemoConfig) -> dict:
    """What the page shows under "How this was asked", plus a hash both the eval and the demo can log."""
    probe = gs.ecg_request(gs.BASE_NAME, None, question(cfg))
    probe.pop("model")
    digest = hashlib.sha256(json.dumps(probe, sort_keys=True).encode()).hexdigest()[:12]
    return {"reasoning_effort": probe["reasoning_effort"], "temperature": probe["temperature"],
            "max_tokens": probe["max_tokens"], "image_size": list(gs.TRAIN_IMAGE_SIZE), "with_heart_rate": cfg.with_heart_rate,
            "system_message": None, "question": question(cfg), "contract_sha": digest,
            "base_model": f"{gs.MODEL_ID}@{gs.MODEL_REVISION[:7]}",
            "adapter": f"{cfg.adapter_id}@{cfg.adapter_revision[:7]}" if cfg.adapter_id else None}


# ---------------------------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------------------------
class BadImage(ValueError):
    pass


def prepare_upload(raw: bytes, fit: str = "pad") -> bytes:
    """Upload bytes -> the JPEG the model sees, via gs.prepare_image (CONTRACT v3 item 9: EXIF rotation, then pad on
    white to 2016:1568 with fit="pad" or stretch as render.py does). Only adds size and decompression-bomb guards."""
    from PIL import Image

    if len(raw) > MAX_UPLOAD_BYTES:
        raise BadImage("image over 8 MB")
    try:
        img = Image.open(io.BytesIO(raw))
        if img.width * img.height > MAX_PIXELS:
            raise BadImage("image over 40 megapixels")
        img.load()
    except BadImage:
        raise
    except Exception as exc:  # PIL raises many types for junk input
        raise BadImage("not a readable JPEG or PNG") from exc
    return gs.prepare_image(raw, fit=fit)


def decode_b64(data: str) -> bytes:
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    if len(data) * 3 // 4 > MAX_UPLOAD_BYTES:
        raise BadImage("image over 8 MB")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadImage("image_b64 is not base64") from exc


# ---------------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------------
def model_read(model_key: str, reply: dict, latency_ms: int) -> dict:
    """One model's chat completion -> the page's ModelRead, through the eval's own parsers."""
    r = gs.parse_reply(reply)
    parsed = parse_answer(r.content)  # inek3/ecg/report.py:72, same function predict.py:175 calls
    probs = gs.statement_probs(r.tokens, r.content) if r.tokens else dict.fromkeys(STATEMENTS)
    return {
        "served_name": MODELS[model_key],
        "latency_ms": latency_ms,
        "finish_reason": r.finish_reason,
        "truncated": r.truncated,
        "complete": parsed.complete,
        "statements": {n: {"answer": parsed.statements[n], "p_yes": None if probs[n] is None else round(probs[n], 4)}
                       for n in STATEMENTS},
        "heart_rate": parsed.heart_rate,
        "boxed": None if parsed.boxed is None else [c for c in STATEMENTS if c in parsed.boxed],
        "content": r.content,
        "reasoning": r.reasoning,
        "usage": r.usage,
    }


def read_image(post: Callable[[dict], dict], jpeg: bytes, cfg: DemoConfig, models=("base", "ecg")) -> dict[str, dict]:
    """Ask each model once, in parallel. ``post`` sends one body to /v1/chat/completions and returns the JSON."""

    def one(key: str) -> tuple[str, dict]:
        t0 = time.monotonic()
        reply = post(request_body(key, jpeg, cfg))
        return key, model_read(key, reply, int((time.monotonic() - t0) * 1000))

    with ThreadPoolExecutor(len(models)) as pool:
        return dict(pool.map(one, models))


def response(reads: dict[str, dict], cfg: DemoConfig, *, mock: bool, stored: dict | None = None,
             reference: dict | None = None) -> dict:
    return {"schema": SCHEMA, "mock": mock, "stored": stored, "request": contract_summary(cfg),
            "models": reads, "reference": reference}


# ---------------------------------------------------------------------------------------------------------------
# Cost guard and GPU state, kept in one shared key-value store (modal.Dict in production, a dict locally).
# Keys: warm_until, booting_until, started_at (epoch s); gpu_s:<UTC day>, wakes:<UTC day>, reads:<UTC day>.
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Limits:
    gpu_hours_per_day: float = 3.0  # the binding cap: H100 $4.29/h -> $12.9/day; H200 $4.99/h -> $15/day
    wakes_per_day: int = 24  # cold starts
    reads_per_day: int = 400
    reads_per_ip_per_min: int = 4  # best effort, per API container (request.client.host)
    boot_budget_s: int = 20 * 60  # = modal_app.STARTUP_TIMEOUT_S: a wake counts as "starting" this long; a container
    # that started at started_at cannot be billed past max(warm_until, booting_until, started_at + boot_budget_s) + 60 s


class Ledger:
    def __init__(self, store, limits: Limits):
        self.store, self.limits = store, limits
        self._ip_hits: dict[str, list[float]] = {}

    def day(self) -> str:
        return self.day_of(time.time())

    def _get(self, key: str, default=0):
        v = self.store.get(key, default)
        return default if v is None else v

    def _count(self, kind: str) -> int:
        return int(self._get(f"{kind}:{self.day()}"))

    def take(self, kind: str) -> bool:
        """Count one ``kind`` event; False when today's cap is reached. Not atomic across API containers (a race can
        overshoot by one per container); max_containers and the workspace budget are the hard backstops."""
        cap = self.limits.wakes_per_day if kind == "wakes" else self.limits.reads_per_day
        n = self._count(kind)
        if n >= cap:
            return False
        self.store[f"{kind}:{self.day()}"] = n + 1
        return True

    @staticmethod
    def day_of(t: float) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(t))

    def _running_s(self, started: float, now: float) -> float:
        """GPU seconds of the container that set ``started_at``, bounded by what it can still be billed for: after
        warm_until / booting_until / the boot budget have passed (+60 s) it cannot be running, even if its exit hook
        never ran. So a crashed container stops counting instead of locking the demo out forever."""
        if not started:
            return 0.0
        end = max(float(self._get("warm_until")), float(self._get("booting_until")),
                  started + self.limits.boot_budget_s) + 60
        return max(0.0, min(now, end) - started)

    def gpu_seconds_today(self) -> float:
        now = time.time()
        started = float(self._get("started_at"))
        running = self._running_s(started, now) if started and self.day_of(started) == self.day() else 0.0
        return float(self._get(f"gpu_s:{self.day()}")) + running

    def resting(self) -> bool:
        return (self.gpu_seconds_today() >= self.limits.gpu_hours_per_day * 3600
                or self._count("wakes") >= self.limits.wakes_per_day or self._count("reads") >= self.limits.reads_per_day)

    def ip_ok(self, ip: str) -> bool:
        now = time.time()
        hits = [t for t in self._ip_hits.get(ip, []) if now - t < 60]
        hits.append(now)
        self._ip_hits[ip] = hits
        return len(hits) <= self.limits.reads_per_ip_per_min

    # -- GPU container lifecycle (called by the GPU side) --
    def _fold(self, started: float, now: float) -> None:
        """Add a finished (or provably dead) container's bounded GPU time to its start day."""
        key = f"gpu_s:{self.day_of(started)}"
        self.store[key] = float(self._get(key)) + self._running_s(started, now)

    def gpu_started(self) -> None:
        """Call BEFORE vLLM starts loading, so boot time (and failed boots) are billed against the cap. A started_at
        left by a container whose exit hook never ran is folded in first (bounded)."""
        now = time.time()
        stale = float(self._get("started_at"))
        if stale:
            self._fold(stale, now)
        self.store["started_at"] = now

    def gpu_warm(self, scaledown_s: int) -> None:
        """Called after vLLM answers /health and after every request: warm until just before scale-down."""
        self.store["warm_until"] = time.time() + scaledown_s - 30
        self.store["booting_until"] = 0

    def gpu_stopped(self) -> None:
        started = float(self._get("started_at"))
        if started:
            self._fold(started, time.time())
        self.store["started_at"] = 0
        self.store["warm_until"] = 0
        self.store["booting_until"] = 0

    # -- API side --
    def warm(self) -> bool:
        return float(self._get("warm_until")) > time.time()

    def booting(self) -> bool:
        return float(self._get("booting_until")) > time.time()

    def status(self) -> str:
        if self.resting():
            return "resting"
        return "warm" if self.warm() else ("starting" if self.booting() else "cold")

    def snapshot(self) -> dict:
        return {"gpu_minutes_today": round(self.gpu_seconds_today() / 60, 1), "wakes_today": self._count("wakes"),
                "reads_today": self._count("reads"), **asdict(self.limits)}


# ---------------------------------------------------------------------------------------------------------------
# Public HTTP API (FastAPI). Same code on Modal and locally. All handlers are sync: FastAPI runs them in its thread
# pool, so blocking store and GPU calls never stall the event loop.
# ---------------------------------------------------------------------------------------------------------------
def make_api(*, cfg: DemoConfig, read_fn: Callable[[bytes], dict], wake_fn: Callable[[], None], ledger: Ledger,
             allow_origin_regex: str, mock_backend: bool = False):
    """``read_fn(jpeg) -> {model_key: ModelRead}`` runs both models on the GPU. ``wake_fn`` must return at once
    (on Modal it spawns a no-op GPU call that starts the container). GET /v1/health never wakes anything."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(CORSMiddleware, allow_origin_regex=allow_origin_regex, allow_methods=["GET", "POST"],
                       allow_headers=["content-type"], max_age=600)

    def _wake() -> str:
        if ledger.resting():
            return "resting"
        if ledger.warm():
            return "warm"
        if ledger.booting():
            return "starting"  # a wake is already in flight; do not spend another
        if not ledger.take("wakes"):
            return "resting"
        ledger.store["booting_until"] = time.time() + ledger.limits.boot_budget_s
        wake_fn()
        return "starting"

    @api.get("/v1/health")
    def health():
        return {"schema": SCHEMA, "status": ledger.status(), "models": list(MODELS), "request": contract_summary(cfg),
                "limits": ledger.snapshot()}

    @api.post("/v1/wake")
    def wake():
        s = _wake()
        return JSONResponse({"status": s}, status_code=429 if s == "resting" else 200)

    @api.post("/v1/read")
    def read(request: Request, body: dict = Body(...)):
        try:
            jpeg = prepare_upload(decode_b64(str(body.get("image_b64", ""))), cfg.upload_fit)
        except BadImage as exc:
            return JSONResponse({"status": "bad_image", "detail": str(exc)}, 422)
        s = _wake()
        if s == "resting":
            return JSONResponse({"status": "resting"}, 429)
        if s == "starting":
            return JSONResponse({"status": "starting", "retry_after_s": 10}, 503, headers={"Retry-After": "10"})
        # Count only reads that reach the GPU: 503 polls while booting must not lock a waiting visitor out.
        ip = request.client.host if request.client else "?"
        if not ledger.ip_ok(ip):
            return JSONResponse({"status": "limited", "detail": "too many reads from this address; wait a minute"}, 429)
        if not ledger.take("reads"):
            return JSONResponse({"status": "resting"}, 429)
        try:
            reads = read_fn(jpeg)
        except Exception:  # never echo internals or the image; the page shows a plain retry message
            return JSONResponse({"status": "error", "detail": "the model server failed on this request"}, 502)
        return response(reads, cfg, mock=mock_backend)

    return api
