#!/usr/bin/env python3
"""Zero-GPU local development server for the CardioLab-Forensics v4 RL Agent Live Demo.

Serves the exact static web UI (`web/`) plus simulated SSE streaming from the recorded
frozen Fold-10 / LUDB trajectories so every interaction, 12-lead ECG Canvas animation,
progressive lead unlock, live code/stdout reveal, and verification badge can be inspected
locally without touching any GPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from inek3.cardiolab.demo.agent_core import (
    apply_live_perturbation,
    downsample_for_display,
    parse_uploaded_ecg,
)

DEMO_DIR = Path(__file__).resolve().parent
CASES_DIR = DEMO_DIR / "cases_npz"
STORED = json.loads((DEMO_DIR / "web/data/stored_cases.json").read_text(encoding="utf-8"))
CASES_BY_ID = {c["id"]: c for c in STORED["cases"]}

app = FastAPI(title="CardioLab Local Dev Server")


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/v1/health")
def health() -> dict[str, Any]:
    return {
        "gpu": "A100-80GB (local replay mode)",
        "gpu_state": "warm",
        "warm_seconds_left": 300,
        "boot_s": 0.0,
        "gpu_hours_used_today": 0.0,
        "gpu_hours_per_day": 2.0,
        "runs_today": 0,
        "max_runs_per_day": 120,
        "models": ["wc-rl", "det-rl", "base"],
        "sandbox": "local replay (no GPU)",
    }


@app.post("/v1/wake")
def wake() -> dict[str, Any]:
    return {"ok": True, **health()}


@app.post("/v1/preview-perturbation")
async def preview_perturbation(request: Request) -> dict[str, Any]:
    body = await request.json()
    case_id = str(body.get("case_id") or "")
    perturbation = str(body.get("perturbation") or "none")
    npz_path = CASES_DIR / f"{case_id}.npz"
    if not npz_path.exists():
        raise HTTPException(status_code=404, detail="Case not found")
    with np.load(npz_path, allow_pickle=False) as z:
        obs = np.asarray(z["observed"], dtype=np.float32)
        fs = float(np.asarray(z["reported_fs"]).reshape(-1)[0])
    mod, _, _ = apply_live_perturbation(obs, fs=fs, perturbation=perturbation)
    return {"waveform_display": downsample_for_display(mod, fs_orig=fs)}


@app.post("/v1/investigate/case")
async def investigate_case(request: Request):
    body = await request.json()
    case_id = str(body.get("case_id") or "")
    model = str(body.get("model") or "wc-rl")
    key = {"wc-rl": "wc", "det-rl": "det", "base": "base"}.get(model, "wc")
    case = CASES_BY_ID.get(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    run = case["stored_runs"][key]

    def gen():
        yield _sse({"event": "status", "phase": "sandbox_boot", "message": "Starting confined gVisor Python sandbox (local replay)..."})
        time.sleep(0.25)
        yield _sse({
            "event": "sandbox_ready",
            "acquired_leads": ["II", "V1"],
            "acquired_cal_strip": False,
            "reported_fs": case["reported_fs"],
            "n_samples": 5000,
            "isolation": "gVisor ModalSandbox (local replay)",
        })
        acquired = ["II", "V1"]
        cal = False
        for step in run["steps"]:
            if step["type"] == "assistant":
                yield _sse({"event": "turn_start", "turn": step["turn"], "max_turns": 8, "model": model})
                time.sleep(0.35)
                yield _sse({
                    "event": "assistant_turn",
                    "turn": step["turn"],
                    "max_turns": 8,
                    "llm_ms": 1400,
                    "reasoning": step.get("reasoning", ""),
                    "content": step.get("content", ""),
                    "tool_calls": step.get("tool_calls", []),
                    "completion_tokens": 0,
                })
            elif step["type"] == "tool":
                time.sleep(0.2)
                if step.get("name") == "acquire_leads":
                    try:
                        parsed = json.loads(step["content"])
                        acquired = parsed.get("acquired_leads", acquired)
                        cal = bool(parsed.get("calibration_strip_available", cal))
                        yield _sse({"event": "leads_acquired", "turn": 0, "acquired_leads": acquired, "acquired_cal_strip": cal})
                    except Exception:
                        pass
                yield _sse({
                    "event": "tool_result",
                    "turn": 0,
                    "tool_call_id": step.get("tool_call_id", ""),
                    "name": step.get("name", ""),
                    "ok": True,
                    "output": step.get("content", ""),
                    "elapsed_ms": 180,
                })
        yield _sse({
            "event": "done",
            "model": model,
            "turns": run["turns"],
            "total_tool_calls": run["valid_tool_calls"],
            "acquired_leads": acquired,
            "acquired_cal_strip": cal,
            "prompt_tokens": 0,
            "completion_tokens": run["completion_tokens"],
            "elapsed_s": run["latency_s"],
            "final_response": run["final_response"],
            "verification": {
                "has_ground_truth": True,
                "completed": run["completed"],
                "objective": run["objective"],
                "schema_ok": run["completed"],
                "gate_passed": run["gate_passed"],
                "gate_failures": run["gate_failures"],
                "verdict_correct": run["verdict_correct"],
                "components": run["components"],
                "canary_checked": not case["expected_abstain"],
                "canary_passed": "counterfactual_canary_failed" not in run["gate_failures"],
                "canary_detail": "replayed from frozen eval",
            },
        })

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/v1/investigate/upload")
async def investigate_upload(file: UploadFile = File(...), model: str = Form("wc-rl"), fs: float = Form(500.0)):
    raw = await file.read()
    obs, reported_fs = parse_uploaded_ecg(file.filename or "upload.npz", raw, reported_fs=fs)
    wf = downsample_for_display(obs, fs_orig=reported_fs)

    def gen():
        yield _sse({"event": "upload_parsed", "waveform_display": wf, "reported_fs": reported_fs})
        yield _sse({"event": "error", "message": "Local dev server has no live GPU; deploy to Modal for live upload inference."})

    return StreamingResponse(gen(), media_type="text/event-stream")


app.mount("/", StaticFiles(directory=str(DEMO_DIR / "web"), html=True), name="page")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
