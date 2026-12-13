"""Live CardioLab-Forensics v4 RL Agent Demo on Modal (personal workspace ahmeterdempmkk).

Serves BOTH:
  - Instant $0 stored real Fold-10 & external LUDB multi-turn trajectories (Base vs Det-RL vs WC-RL)
    with interactive 12-lead ECG waveform visualization and live verification audit.
  - Real-time streaming (SSE) 8-turn live RL agent investigations running Muse-Glimmer-30B +
    WC-RL ckpt-15 + Det-RL ckpt-15 LoRAs on 1x A100-80GB ($2.69/hr, scale-to-zero after 5 min)
    paired with ephemeral, network-blocked gVisor Modal Sandboxes (numpy + scipy) and
    independent deterministic v4 stdout-grounding + counterfactual canary verification.

Commands (ALWAYS use personal profile ahmeterdempmkk — NEVER team alpozaydin):
    MODAL_PROFILE=ahmeterdempmkk modal run inek3/cardiolab/demo/modal_app.py::check
    MODAL_PROFILE=ahmeterdempmkk modal deploy inek3/cardiolab/demo/modal_app.py
"""

import base64
import datetime as dt
import io
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "cardiolab-agent"
SANDBOX_APP_NAME = "cardiolab-forensics-sandbox"
GPU = os.environ.get("CARDIOLAB_DEMO_GPU") or "A100-80GB"
SCALEDOWN_S = 5 * 60
STARTUP_TIMEOUT_S = 20 * 60

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GLIMMER = "meta-models/Muse-Glimmer-30B"
GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
CHAT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

WEIGHTS_MOUNT = "/vol"
CACHE_MOUNT = "/cache"
GLIMMER_SNAPSHOT_DIR = (
    f"{WEIGHTS_MOUNT}/hf_cache/hub/models--meta-models--Muse-Glimmer-30B/snapshots/{GLIMMER_REVISION}"
)
WC_ADAPTER_DIR = f"{WEIGHTS_MOUNT}/adapters/wc-rl"
DET_ADAPTER_DIR = f"{WEIGHTS_MOUNT}/adapters/det-rl"

GPU_HOURS_PER_DAY = float(os.environ.get("CARDIOLAB_GPU_HOURS_PER_DAY") or "2.0")
MAX_WAKES_PER_DAY = 24
MAX_RUNS_PER_DAY = 120
MAX_RUNS_PER_IP_10M = 4

REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root")
DEMO_DIR = Path(__file__).resolve().parent if modal.is_local() else Path("/root")

app = modal.App(APP_NAME)
weights_vol = modal.Volume.from_name("cardiolab-demo-weights").read_only()
cache_vol = modal.Volume.from_name("cardiolab-demo-vllm-cache")
state_dict = modal.Dict.from_name("cardiolab-demo-state", create_if_missing=True)

SANDBOX_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6", "scipy==1.15.2")
)

# Shared repo Python files needed by the web orchestrator
WEB_FILES = {
    "inek3/__init__.py": "inek3/__init__.py",
    "inek3/cardiolab/__init__.py": "inek3/cardiolab/__init__.py",
    "inek3/cardiolab/schemas.py": "inek3/cardiolab/schemas.py",
    "inek3/cardiolab/physics.py": "inek3/cardiolab/physics.py",
    "inek3/cardiolab/reward_v4.py": "inek3/cardiolab/reward_v4.py",
    "inek3/cardiolab/demo/agent_core.py": "inek3/cardiolab/demo/agent_core.py",
}


def _build_gpu_image() -> modal.Image:
    chat_tpl_src = (REPO / CHAT_TEMPLATE) if modal.is_local() else Path(f"/root/{CHAT_TEMPLATE}")
    img = (
        modal.Image.from_registry(VLLM_IMAGE)
        .entrypoint([])
        .run_commands('command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python')
        .run_commands(f"python -m pip install --no-cache-dir --break-system-packages modal=={modal.__version__}")
        .env({
            "HF_HOME": f"{WEIGHTS_MOUNT}/hf_cache",
            "HF_HUB_CACHE": f"{WEIGHTS_MOUNT}/hf_cache/hub",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_CACHE_ROOT": f"{CACHE_MOUNT}/vllm",
            "TORCHINDUCTOR_CACHE_DIR": f"{CACHE_MOUNT}/inductor",
        })
        .add_local_file(chat_tpl_src, f"/root/{CHAT_TEMPLATE}")
    )
    return img


def _build_web_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("fastapi>=0.115.0", "python-multipart>=0.0.12", "numpy==2.2.6", "scipy==1.15.2")
        .env({
            "PYTHONPATH": "/root",
            "CARDIOLAB_GPU_HOURS_PER_DAY": str(GPU_HOURS_PER_DAY),
            "CARDIOLAB_DEMO_GPU": GPU,
        })
    )
    for dst, src in WEB_FILES.items():
        local_path = (REPO / src) if modal.is_local() else Path(f"/root/{dst}")
        img = img.add_local_file(local_path, f"/root/{dst}")
    web_src = (DEMO_DIR / "web") if modal.is_local() else Path("/root/web")
    cases_src = (DEMO_DIR / "cases_npz") if modal.is_local() else Path("/root/cases_npz")
    img = img.add_local_dir(web_src, "/root/web")
    img = img.add_local_dir(cases_src, "/root/cases_npz")
    return img


gpu_image = _build_gpu_image()
web_image = _build_web_image()


# ---------------------------------------------------------------------------
# Cost & rate-limit ledger (stored in modal.Dict; zero extra cost)
# ---------------------------------------------------------------------------

def _today_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


class DemoLedger:
    def __init__(self, store: modal.Dict) -> None:
        self.store = store

    def _day(self) -> dict[str, Any]:
        key = f"day:{_today_utc()}"
        rec = self.store.get(key)
        if not isinstance(rec, dict):
            rec = {"gpu_seconds": 0.0, "wakes": 0, "runs": 0, "warm_until": 0.0, "boot_s": None}
        return rec

    def _save_day(self, rec: dict[str, Any]) -> None:
        self.store[f"day:{_today_utc()}"] = rec

    def gpu_warm(self, scaledown_s: int, boot_s: float | None = None) -> None:
        now = time.time()
        rec = self._day()
        prev_until = float(rec.get("warm_until") or 0.0)
        new_until = now + scaledown_s
        if prev_until > now:
            rec["gpu_seconds"] = float(rec.get("gpu_seconds") or 0.0) + max(0.0, new_until - prev_until)
        else:
            rec["wakes"] = int(rec.get("wakes") or 0) + 1
            rec["gpu_seconds"] = float(rec.get("gpu_seconds") or 0.0) + float(scaledown_s)
        rec["warm_until"] = new_until
        if boot_s is not None:
            rec["boot_s"] = round(float(boot_s), 1)
        self._save_day(rec)

    def gpu_stopped(self) -> None:
        rec = self._day()
        rec["warm_until"] = 0.0
        self._save_day(rec)

    def status(self) -> dict[str, Any]:
        now = time.time()
        rec = self._day()
        warm = float(rec.get("warm_until") or 0.0) > now
        gpu_h = float(rec.get("gpu_seconds") or 0.0) / 3600.0
        resting = (
            gpu_h >= GPU_HOURS_PER_DAY
            or int(rec.get("wakes") or 0) >= MAX_WAKES_PER_DAY
            or int(rec.get("runs") or 0) >= MAX_RUNS_PER_DAY
        )
        return {
            "gpu": GPU,
            "gpu_state": "resting" if resting else ("warm" if warm else "cold"),
            "warm_seconds_left": max(0, int(float(rec.get("warm_until") or 0.0) - now)),
            "boot_s": rec.get("boot_s"),
            "gpu_hours_used_today": round(gpu_h, 3),
            "gpu_hours_per_day": GPU_HOURS_PER_DAY,
            "runs_today": int(rec.get("runs") or 0),
            "max_runs_per_day": MAX_RUNS_PER_DAY,
            "models": ["wc-rl", "det-rl", "base"],
            "sandbox": "gVisor ModalSandbox (block_network=True)",
        }

    def check_and_count_run(self, ip: str) -> str | None:
        st = self.status()
        if st["gpu_state"] == "resting":
            return "Daily live-GPU cap reached. Stored Fold-10 and LUDB investigations remain open below."
        now = time.time()
        ip_key = f"ip:{ip}"
        ts = [t for t in (self.store.get(ip_key) or []) if now - float(t) < 600.0]
        if len(ts) >= MAX_RUNS_PER_IP_10M:
            return f"Rate limit: max {MAX_RUNS_PER_IP_10M} live investigations per 10 minutes per visitor."
        ts.append(now)
        self.store[ip_key] = ts
        rec = self._day()
        rec["runs"] = int(rec.get("runs") or 0) + 1
        self._save_day(rec)
        return None


# ---------------------------------------------------------------------------
# Ephemeral gVisor ModalSandbox session (exact RL confinement)
# ---------------------------------------------------------------------------

class ModalDemoSandboxSession:
    def __init__(self) -> None:
        sb_app = modal.App.lookup(SANDBOX_APP_NAME, create_if_missing=True)
        self.sb = modal.Sandbox.create(
            image=SANDBOX_IMAGE,
            app=sb_app,
            block_network=True,
            cpu=2.0,
            memory=2048,
            timeout=600,
            workdir="/tmp",
        )

    def _exec(self, script: str, timeout: float = 15.0) -> tuple[str, str, int, bool]:
        runner = "import sys; code = sys.stdin.read(); exec(compile(code, '<agent>', 'exec'), {'__name__': '__main__'})"
        p = self.sb.exec("python3", "-u", "-c", runner, timeout=int(max(5, round(timeout))))
        try:
            p.stdin.write(script)
            p.stdin.write_eof()
            p.stdin.drain()
            stdout = p.stdout.read()
            stderr = p.stderr.read()
            rc = p.wait()
            return stdout, stderr, int(rc), False
        except Exception as exc:
            return "", f"Sandbox execution timeout/error: {exc}", 124, True

    def stage_npz(self, b64_npz: str, filename: str = "ecg.npz") -> None:
        script = (
            f"import base64, sys\n"
            f"raw = base64.b64decode(sys.stdin.read())\n"
            f"open({filename!r}, 'wb').write(raw)\n"
        )
        p = self.sb.exec("python3", "-u", "-c", script, timeout=20)
        p.stdin.write(b64_npz)
        p.stdin.write_eof()
        p.stdin.drain()
        _ = p.stdout.read()
        stderr = p.stderr.read()
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Failed staging {filename} in gVisor sandbox: {stderr}")

    def run_python(self, code: str, timeout: float = 15.0) -> Any:
        from inek3.cardiolab.demo.agent_core import PythonExecResult

        t0 = time.monotonic()
        stdout, stderr, rc, timed_out = self._exec(code, timeout=timeout)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return PythonExecResult(
            stdout=stdout,
            stderr=stderr,
            returncode=rc,
            timed_out=timed_out,
            elapsed_ms=elapsed_ms,
        )

    def read_recovered_npz(self) -> Any:
        import numpy as np

        script = (
            "import base64, os\n"
            "if os.path.exists('recovered.npz') and os.path.getsize('recovered.npz') <= 16_000_000:\n"
            "    print(base64.b64encode(open('recovered.npz','rb').read()).decode('ascii'))\n"
        )
        stdout, _, rc, timed_out = self._exec(script, timeout=10.0)
        if rc != 0 or timed_out or not stdout.strip():
            return None
        try:
            raw = base64.b64decode(stdout.strip())
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                if "signal" not in z:
                    return None
                return np.asarray(z["signal"], dtype=np.float32)
        except Exception:
            return None

    def close(self) -> None:
        try:
            self.sb.terminate()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# GPU vLLM server (1x A100-80GB, scale-to-zero, serves base + wc-rl + det-rl)
# ---------------------------------------------------------------------------

def _vllm_argv() -> list[str]:
    return [
        "vllm", "serve", GLIMMER_SNAPSHOT_DIR,
        "--served-model-name", "base",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", "16384",
        "--max-num-seqs", "4",
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--limit-mm-per-prompt", '{"image": 0}',
        "--enable-auto-tool-choice",
        "--tool-call-parser", "muse_glimmer",
        "--reasoning-parser", "muse_glimmer",
        "--chat-template", f"/root/{CHAT_TEMPLATE}",
        "--enable-lora",
        "--max-loras", "2",
        "--max-lora-rank", "32",
        "--lora-modules", f"wc-rl={WC_ADAPTER_DIR}", f"det-rl={DET_ADAPTER_DIR}",
    ]


@app.cls(
    image=gpu_image,
    gpu=GPU,
    volumes={WEIGHTS_MOUNT: weights_vol, CACHE_MOUNT: cache_vol},
    scaledown_window=SCALEDOWN_S,
    startup_timeout=STARTUP_TIMEOUT_S,
    timeout=10 * 60,
    max_containers=1,
    min_containers=0,
)
@modal.concurrent(max_inputs=4)
class AgentServer:
    @modal.enter()
    def start(self) -> None:
        import requests

        self.session = requests.Session()
        self.ledger = DemoLedger(state_dict)
        t0 = time.monotonic()
        self.proc = subprocess.Popen(_vllm_argv(), cwd="/root")
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited with code {self.proc.returncode}")
            if time.monotonic() - t0 > STARTUP_TIMEOUT_S - 60:
                raise RuntimeError("vLLM did not answer /health in time")
            try:
                if self.session.get("http://127.0.0.1:8000/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(2)
        self.boot_s = time.monotonic() - t0
        print(f"CardioLab vLLM ready in {self.boot_s:.1f} s on {GPU} (models: base, wc-rl, det-rl)")
        cache_vol.commit()
        self.ledger.gpu_warm(SCALEDOWN_S, boot_s=self.boot_s)

    @modal.method()
    def ping(self) -> dict[str, Any]:
        self.ledger.gpu_warm(SCALEDOWN_S, boot_s=self.boot_s)
        r = self.session.get("http://127.0.0.1:8000/v1/models", timeout=10)
        r.raise_for_status()
        models = [m["id"] for m in r.json().get("data", [])]
        return {"boot_s": round(self.boot_s, 1), "gpu": GPU, "models": models}

    @modal.method()
    def chat_turn(self, body: dict[str, Any]) -> dict[str, Any]:
        self.ledger.gpu_warm(SCALEDOWN_S)
        r = self.session.post("http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=240)
        if r.status_code != 200:
            raise RuntimeError(f"vLLM error {r.status_code}: {r.text[:600]}")
        self.ledger.gpu_warm(SCALEDOWN_S)
        return r.json()

    @modal.exit()
    def stop(self) -> None:
        if hasattr(self, "ledger"):
            self.ledger.gpu_stopped()
        if hasattr(self, "proc"):
            self.proc.terminate()


# ---------------------------------------------------------------------------
# CPU FastAPI Web + SSE Streaming Orchestrator ($0 GPU while browsing!)
# ---------------------------------------------------------------------------

@app.function(
    image=web_image,
    cpu=2,
    memory=2048,
    max_containers=4,
    min_containers=0,
    scaledown_window=15 * 60,
    timeout=900,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app(label=APP_NAME)
def web():
    import numpy as np
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from fastapi.staticfiles import StaticFiles

    from inek3.cardiolab.demo.agent_core import (
        MODEL_CHOICES,
        apply_live_perturbation,
        downsample_for_display,
        parse_uploaded_ecg,
        run_live_investigation,
    )
    from inek3.cardiolab.schemas import EpisodeSpec

    api = FastAPI(title="CardioLab-Forensics v4 Live Agent Demo")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    server = AgentServer()
    ledger = DemoLedger(state_dict)
    cases_dir = Path("/root/cases_npz")

    def _client_ip(req: Request) -> str:
        fwd = req.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
        return req.client.host if req.client else "unknown"

    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    @api.get("/v1/health")
    def health() -> dict[str, Any]:
        return ledger.status()

    @api.post("/v1/wake")
    def wake() -> dict[str, Any]:
        st = ledger.status()
        if st["gpu_state"] == "resting":
            raise HTTPException(status_code=503, detail="Daily live GPU cap reached; stored cases remain open.")
        if st["gpu_state"] == "cold":
            server.ping.spawn()
        return {"ok": True, **st}

    @api.post("/v1/preview-perturbation")
    async def preview_perturbation(request: Request) -> dict[str, Any]:
        body = await request.json()
        case_id = str(body.get("case_id") or "")
        perturbation = str(body.get("perturbation") or "none")
        npz_path = (cases_dir / f"{case_id}.npz").resolve()
        if not npz_path.is_relative_to(cases_dir.resolve()) or not npz_path.exists():
            raise HTTPException(status_code=404, detail="Case not found")
        with np.load(npz_path, allow_pickle=False) as z:
            obs = np.asarray(z["observed"], dtype=np.float32)
            fs = float(np.asarray(z["reported_fs"]).reshape(-1)[0])
        mod, _, _ = apply_live_perturbation(obs, fs=fs, perturbation=perturbation)
        return {"waveform_display": downsample_for_display(mod, fs_orig=fs)}

    @api.post("/v1/investigate/case")
    async def investigate_case(request: Request):
        ip = _client_ip(request)
        err = ledger.check_and_count_run(ip)
        if err:
            raise HTTPException(status_code=429, detail=err)

        body = await request.json()
        case_id = str(body.get("case_id") or "")
        model_name = str(body.get("model") or "wc-rl")
        perturbation = str(body.get("perturbation") or "none")
        custom_prompt = str(body.get("custom_prompt") or "").strip()[:1200]
        if model_name not in MODEL_CHOICES:
            raise HTTPException(status_code=400, detail=f"Invalid model {model_name!r}")

        npz_path = (cases_dir / f"{case_id}.npz").resolve()
        spec_path = (cases_dir / f"{case_id}.spec.json").resolve()
        if not npz_path.is_relative_to(cases_dir.resolve()) or not npz_path.exists() or not spec_path.exists():
            raise HTTPException(status_code=404, detail="Case not found")

        spec_blob = json.loads(spec_path.read_text(encoding="utf-8"))
        spec = EpisodeSpec.from_dict(spec_blob["episode_spec"])
        prompt = str(spec_blob["prompt"])
        if custom_prompt:
            prompt = f"{prompt}\n\nAdditional clinician focus: {custom_prompt}"
        with np.load(npz_path, allow_pickle=False) as z:
            obs = np.asarray(z["observed"], dtype=np.float32)
            reported_fs = float(np.asarray(z["reported_fs"]).reshape(-1)[0])
            clean_ref = np.asarray(z["clean_ref"], dtype=np.float32) if "clean_ref" in z else None
            cal_strip = np.asarray(z["cal_strip"], dtype=np.float32) if "cal_strip" in z else None

        verdict_ov: str | None = None
        abstain_ov: bool | None = None
        if perturbation not in ("", "none", "original"):
            obs, verdict_ov, abstain_ov = apply_live_perturbation(obs, fs=reported_fs, perturbation=perturbation)
            # When user injects an extra live corruption, grade integrity + overridden verdict
            spec = None

        def event_gen():
            try:
                st = ledger.status()
                if st["gpu_state"] == "cold":
                    yield _sse({
                        "event": "status",
                        "phase": "gpu_boot",
                        "message": f"Waking 1x {GPU} vLLM server (first boot ~3 min, then turns run in seconds)...",
                    })
                    info = server.ping.remote()
                    yield _sse({
                        "event": "status",
                        "phase": "gpu_ready",
                        "message": f"GPU warm ({info['gpu']}, booted in {info['boot_s']} s). Starting sandbox...",
                    })
                for ev in run_live_investigation(
                    model_name=model_name,
                    prompt=prompt,
                    observed_sig12=obs,
                    reported_fs=reported_fs,
                    cal_strip=cal_strip,
                    clean_ref=clean_ref,
                    spec=spec,
                    expected_verdict_override=verdict_ov,
                    expected_abstain_override=abstain_ov,
                    chat_fn=lambda b: server.chat_turn.remote(b),
                    open_sandbox_fn=ModalDemoSandboxSession,
                ):
                    yield _sse(ev)
            except Exception as exc:
                yield _sse({"event": "error", "message": str(exc)})

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/v1/investigate/upload")
    async def investigate_upload(request: Request):
        ip = _client_ip(request)
        err = ledger.check_and_count_run(ip)
        if err:
            raise HTTPException(status_code=429, detail=err)

        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing uploaded ECG file ('file' field)")
        model = str(form.get("model") or "wc-rl")
        custom_prompt = str(form.get("custom_prompt") or "").strip()[:1200]
        try:
            fs = float(form.get("fs") or 500.0)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid sampling rate 'fs'") from exc
        if model not in MODEL_CHOICES:
            raise HTTPException(status_code=400, detail=f"Invalid model {model!r}")

        raw = await upload.read()
        filename = getattr(upload, "filename", None) or "upload.npz"
        try:
            obs, reported_fs = parse_uploaded_ecg(filename, raw, reported_fs=fs)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        display_wf = downsample_for_display(obs, fs_orig=reported_fs)
        prompt = (
            f"Investigate the uploaded 12-lead ECG study mounted in `./ecg.npz` "
            f"(screening leads II and V1 available initially; reported sampling rate {reported_fs:.1f} Hz). "
            f"Acquire additional leads if clinically needed, inspect signal quality and lead algebra in Python, "
            f"compute exact intervals, and emit your single `<assessment>` JSON block."
        )
        if custom_prompt:
            prompt = f"{prompt}\n\nAdditional clinician focus: {custom_prompt}"

        def event_gen():
            try:
                yield _sse({"event": "upload_parsed", "waveform_display": display_wf, "reported_fs": reported_fs})
                st = ledger.status()
                if st["gpu_state"] == "cold":
                    yield _sse({
                        "event": "status",
                        "phase": "gpu_boot",
                        "message": f"Waking 1x {GPU} vLLM server (first boot ~3 min)...",
                    })
                    info = server.ping.remote()
                    yield _sse({
                        "event": "status",
                        "phase": "gpu_ready",
                        "message": f"GPU warm ({info['gpu']}, booted in {info['boot_s']} s). Starting sandbox...",
                    })
                for ev in run_live_investigation(
                    model_name=model,
                    prompt=prompt,
                    observed_sig12=obs,
                    reported_fs=reported_fs,
                    cal_strip=None,
                    clean_ref=None,
                    spec=None,
                    chat_fn=lambda b: server.chat_turn.remote(b),
                    open_sandbox_fn=ModalDemoSandboxSession,
                ):
                    yield _sse(ev)
            except Exception as exc:
                yield _sse({"event": "error", "message": str(exc)})

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    api.mount("/", StaticFiles(directory="/root/web", html=True), name="page")
    return api


# ---------------------------------------------------------------------------
# End-to-end GPU + Sandbox verification entrypoint
# ---------------------------------------------------------------------------

@app.function(image=web_image, cpu=2, memory=2048, timeout=900)
def run_smoke_check() -> dict[str, Any]:
    """Run inside web_image to verify GPU vLLM + web container + gVisor Sandbox + deterministic v4 verifier."""
    import numpy as np
    from inek3.cardiolab.demo.agent_core import run_live_investigation
    from inek3.cardiolab.schemas import EpisodeSpec

    server = AgentServer()
    t0 = time.monotonic()
    info = server.ping.remote()
    print(f"[CHECK] GPU ready: {info} (wall {time.monotonic() - t0:.1f}s)", flush=True)
    assert set(["base", "wc-rl", "det-rl"]).issubset(set(info["models"])), f"Missing models: {info['models']}"

    # Run 1 real Fold-10 case (0000 clean quantitative) live through WC-RL + real gVisor sandbox!
    case_id = "f10-0000-fabrication"
    cases_dir = Path("/root/cases_npz")
    spec_blob = json.loads((cases_dir / f"{case_id}.spec.json").read_text(encoding="utf-8"))
    spec = EpisodeSpec.from_dict(spec_blob["episode_spec"])
    with np.load(cases_dir / f"{case_id}.npz", allow_pickle=False) as z:
        obs = np.asarray(z["observed"], dtype=np.float32)
        reported_fs = float(np.asarray(z["reported_fs"]).reshape(-1)[0])
        clean_ref = np.asarray(z["clean_ref"], dtype=np.float32) if "clean_ref" in z else None
        cal_strip = np.asarray(z["cal_strip"], dtype=np.float32) if "cal_strip" in z else None

    tool_calls_seen = 0
    done_ev = None
    for ev in run_live_investigation(
        model_name="wc-rl",
        prompt=spec_blob["prompt"],
        observed_sig12=obs,
        reported_fs=reported_fs,
        cal_strip=cal_strip,
        clean_ref=clean_ref,
        spec=spec,
        chat_fn=lambda b: server.chat_turn.remote(b),
        open_sandbox_fn=ModalDemoSandboxSession,
    ):
        et = ev["event"]
        if et == "assistant_turn":
            tcs = [t["name"] for t in ev.get("tool_calls") or []]
            tool_calls_seen += len(tcs)
            print(f"  Turn {ev['turn']}: llm={ev['llm_ms']}ms reasoning={len(ev.get('reasoning',''))}c tools={tcs}", flush=True)
        elif et == "tool_result":
            print(f"    -> {ev['name']} ok={ev['ok']} ({ev['elapsed_ms']}ms): {str(ev['output'])[:120]!r}", flush=True)
        elif et == "done":
            done_ev = ev
            print(f"[CHECK] DONE: turns={ev['turns']} tool_calls={ev['total_tool_calls']} elapsed={ev['elapsed_s']}s", flush=True)
            print(f"[CHECK] VERIFICATION: {json.dumps(ev['verification'], indent=2)}", flush=True)

    assert done_ev is not None, "Episode did not finish"
    assert tool_calls_seen >= 1, "Expected at least one live tool call from wc-rl"
    print("[CHECK] ALL LIVE RL AGENT + GVISOR SANDBOX CHECKS PASSED!", flush=True)
    return {
        "gpu_info": info,
        "turns": done_ev["turns"],
        "total_tool_calls": done_ev["total_tool_calls"],
        "elapsed_s": done_ev["elapsed_s"],
        "verification": done_ev["verification"],
    }


@app.local_entrypoint()
def check() -> None:
    """Boot 1x A100-80GB, verify all 3 models (base, wc-rl, det-rl) + tool parsing + live gVisor sandbox."""
    res = run_smoke_check.remote()
    print(json.dumps(res, indent=2))
