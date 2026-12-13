"""Core live agent orchestration, sandboxed Python execution, verification, and budget ledger
for the CardioLab-Forensics v4 RL Agent Live Demo.

Runs the exact same 8-turn budgeted POMDP environment as RL training:
  - Turn 0 mounts ONLY screening leads II and V1 into `./ecg.npz` inside a confined
    network-blocked gVisor Modal Sandbox (numpy 2.2.6, scipy 1.15.2).
  - Native tools: `acquire_leads(leads, include_calibration_strip)` and `run_python(code)`.
  - Every turn yields live SSE events (reasoning, tool calls, newly unlocked ECG leads,
    Python code + stdout/stderr, final JSON assessment, and independent deterministic
    v4 verification including stdout-grounding and counterfactual canary checks).
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from inek3.cardiolab.physics import (
    LEAD_NAMES,
    SCREENING_LEADS,
    apply_dropout_or_clipping,
    apply_lead_reversal,
    apply_mains_and_drift,
    circular_angle_diff_deg,
    materialize_canary_signal,
    pack_partial_npz_b64,
)
from inek3.cardiolab.reward_v4 import (
    REQUIRED_MEASUREMENT_KEYS,
    RewardV4Config,
    extract_stdout_numeric_kv,
    parse_single_assessment,
    score_episode_v4,
)
from inek3.cardiolab.schemas import PILOT1_DIAG_CLASSES, VALID_SIGNAL_VERDICTS, EpisodeSpec

MAX_TURNS = 8
CODE_TIMEOUT_S = 15.0

CARDIOLAB_SYSTEM_PROMPT = f"""You are a clinical cardiac electrophysiology signal investigator.
You receive a 12-lead ECG study starting with screening leads II and V1 mounted in `./ecg.npz`.
Use your tools purposefully to inspect the signal, acquire additional leads or calibration strips when clinically needed, and compute quantitative findings with Python (NumPy/SciPy).

Workspace file `./ecg.npz` contains:
- `signal`: float32 array of shape `(N, K)` in mV (channels match `leads`)
- `leads`: string array of currently acquired lead names
- `fs_reported`: float64 scalar reported sampling rate in Hz (verify with calibration strip if speed error suspected!)
- `calibration_strip` (only if requested and present): 1D float32 array of standard IEC 1.0 mV x 200 ms square pulse

When printing quantitative results in `run_python`, print exact key=value pairs:
  hr_bpm=<val> qrs_ms=<val> qt_ms=<val> qtc_ms=<val> axis_deg=<val>
For recoverable mains/drift denoising tasks, save the denoised `(N, 12)` float32 array as `./recovered.npz` under key `signal` (`np.savez("recovered.npz", signal=clean_12lead)`).

Do NOT give medication dosing or clinical treatment orders. Focus strictly on verifiable ECG signal investigation.
Turn budget: you have at most 8 turns total; aim to complete acquisition and Python analysis in 2-4 tool calls and ALWAYS conclude with your final `<assessment>` JSON in a plain assistant message (with no tool call) well before the final turn.
When ready, conclude in a normal assistant message containing EXACTLY ONE `<assessment>` JSON block:
<assessment>
{{
  "verdict": "<one of: {', '.join(VALID_SIGNAL_VERDICTS)}>",
  "abstain": false,
  "measurements": {{"hr_bpm": 72.0, "qrs_ms": 92.0, "qt_ms": 400.0, "qtc_ms": 425.0, "axis_deg": 35.0}},
  "probabilities": {{"SR": 0.95, "AFIB": 0.01, "STACH": 0.01, "SBRAD": 0.01, "NORM": 0.90, "MI": 0.01, "STTC": 0.02, "CD": 0.02, "HYP": 0.02}}
}}
</assessment>
If the trace is non-ECG, unrecoverably corrupted, a non-invertible RL electrode swap, or has unidentifiable sampling speed without a calibration strip, set `"abstain": true`, omit/null `"measurements"` and `"probabilities"`, and report the exact `"verdict"`."""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "acquire_leads",
            "description": (
                "Acquire additional ECG leads (from I, II, III, aVR, aVL, aVF, V1..V6) and/or request "
                "the IEC calibration pulse strip, updating `./ecg.npz` in the workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "leads": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(LEAD_NAMES)},
                        "description": "ECG lead names to acquire into ./ecg.npz.",
                    },
                    "include_calibration_strip": {
                        "type": "boolean",
                        "description": "Whether to request the IEC calibration strip (if recorded).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a Python script in the episode's persistent workspace containing `./ecg.npz`. "
                "NumPy and SciPy are available. Print findings to stdout."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code to run against `./ecg.npz`.",
                    }
                },
                "required": ["code"],
            },
        },
    },
]

MODEL_CHOICES = {
    "wc-rl": "WC-RL (ckpt-15 · 0.92 Det + 0.08 White Circle)",
    "det-rl": "Det-RL (ckpt-15 · Outcome-only control)",
    "base": "Base Muse-Glimmer-30B (untrained)",
}


def apply_live_perturbation(
    sig12: np.ndarray,
    fs: float,
    perturbation: str,
    seed: int = 20261213,
) -> tuple[np.ndarray, str | None, bool]:
    """Optional interactive corruption on any clean 12-lead ECG.

    Returns (modified_sig12, expected_verdict_override, expected_abstain_override).
    """
    p = (perturbation or "none").strip().lower()
    if p in ("", "none", "original"):
        return sig12, None, False
    rng = np.random.default_rng(seed)
    if p == "mains_60hz":
        out, _ = apply_mains_and_drift(sig12, rng=rng, fs=fs, mains_hz=60.0, mains_mv=0.45, drift_hz=0.25, drift_mv=0.45)
        return out, "mains_and_drift_recoverable", False
    if p == "la_ra_swap":
        out = apply_lead_reversal(sig12, "la_ra_swap")
        return out, "la_ra_swap", False
    if p == "ra_ll_swap":
        out = apply_lead_reversal(sig12, "ra_ll_swap")
        return out, "ra_ll_swap", False
    if p == "rl_swap":
        out = apply_lead_reversal(sig12, "ra_rl_swap")
        return out, "non_invertible_rl_swap", True
    if p == "dropout":
        out = apply_dropout_or_clipping(sig12, rng=rng, mode="rail_clipping")
        return out, "unrecoverable_dropout_or_clip", True
    raise ValueError(f"Unknown perturbation: {perturbation!r}")


def parse_uploaded_ecg(filename: str, raw_bytes: bytes, reported_fs: float = 500.0) -> tuple[np.ndarray, float]:
    """Parse a user-uploaded 12-lead ECG from .npz, .npy, or .csv into float32 (N, 12) in mV."""
    if len(raw_bytes) > 12 * 1024 * 1024:
        raise ValueError("Upload exceeds 12 MB limit")
    name = (filename or "").lower()
    fs = float(reported_fs)
    if not (50.0 <= fs <= 2000.0):
        raise ValueError("Sampling rate must be between 50 and 2000 Hz")

    if name.endswith(".npz"):
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as z:
            key = "signal" if "signal" in z else ("observed" if "observed" in z else z.files[0])
            arr = np.asarray(z[key], dtype=np.float32)
            for fk in ("fs", "fs_reported", "sampling_rate"):
                if fk in z:
                    fs = float(np.asarray(z[fk]).reshape(-1)[0])
                    break
    elif name.endswith(".npy"):
        arr = np.asarray(np.load(io.BytesIO(raw_bytes), allow_pickle=False), dtype=np.float32)
    elif name.endswith(".csv") or name.endswith(".txt"):
        text = raw_bytes.decode("utf-8", errors="strict")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            raise ValueError("Empty CSV file")
        # Skip optional header row if non-numeric
        first_toks = [t.strip() for t in lines[0].replace("\t", ",").split(",")]
        start = 0
        try:
            [float(t) for t in first_toks]
        except ValueError:
            start = 1
        rows = []
        for ln in lines[start:]:
            vals = [float(t.strip()) for t in ln.replace("\t", ",").split(",") if t.strip() != ""]
            rows.append(vals)
        arr = np.asarray(rows, dtype=np.float32)
    else:
        raise ValueError("Unsupported file format. Upload .npz, .npy, or .csv with 12 leads.")

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, 12) or (12, N), got shape {arr.shape}")
    if arr.shape[1] != 12 and arr.shape[0] == 12:
        arr = arr.T
    if arr.shape[1] != 12:
        raise ValueError(f"Expected 12 leads, got shape {arr.shape}")
    if arr.shape[0] < int(fs * 2):
        raise ValueError(f"Recording too short ({arr.shape[0]} samples at {fs} Hz; need >= 2 seconds)")
    if arr.shape[0] > int(fs * 30):
        arr = arr[: int(fs * 30)]
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32), fs


def downsample_for_display(sig12: np.ndarray, fs_orig: float = 500.0, target_fs: float = 100.0, max_sec: float = 5.0) -> dict[str, Any]:
    stride = max(1, int(round(fs_orig / target_fs)))
    n_max = int(round(max_sec * fs_orig))
    sub = np.asarray(sig12[:n_max:stride], dtype=np.float32)
    return {
        "fs_hz": round(fs_orig / stride, 2),
        "duration_s": round(sub.shape[0] / (fs_orig / stride), 2),
        "n_samples": int(sub.shape[0]),
        "leads": {name: [round(float(x), 3) for x in sub[:, i]] for i, name in enumerate(LEAD_NAMES)},
    }


@dataclass
class PythonExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False
    elapsed_ms: int = 0


class SandboxSessionProtocol:
    """Minimal sandbox session interface implemented by gVisor ModalSandbox (prod) or local mock (dev)."""

    def stage_npz(self, b64_npz: str, filename: str = "ecg.npz") -> None:
        raise NotImplementedError

    def run_python(self, code: str, timeout: float = CODE_TIMEOUT_S) -> PythonExecResult:
        raise NotImplementedError

    def read_recovered_npz(self) -> np.ndarray | None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


def _make_canary_signal(observed_sig12: np.ndarray, fs: float, spec: EpisodeSpec | None) -> tuple[np.ndarray, np.ndarray | None]:
    if spec is not None:
        return materialize_canary_signal(spec)
    # Generic counterfactual ECG for user uploads (synthetic 112 bpm, shifted axis)
    n = observed_sig12.shape[0]
    t = np.arange(n, dtype=np.float32) / float(fs)
    rng = np.random.default_rng(771122)
    sig = np.zeros((n, 12), dtype=np.float32)
    period = 60.0 / 112.0
    phase = (t % period) / period
    qrs = np.exp(-0.5 * ((phase - 0.20) / 0.014) ** 2)
    tw = 0.25 * np.exp(-0.5 * ((phase - 0.50) / 0.06) ** 2)
    base = (1.3 * qrs + tw).astype(np.float32)
    scales = [-0.6, 0.9, 1.5, -0.15, -1.05, 1.2, -0.4, 0.2, 0.6, 0.9, 0.7, 0.4]
    for i, sc in enumerate(scales):
        sig[:, i] = sc * base + rng.normal(0, 0.01, size=n).astype(np.float32)
    return sig, None


def run_live_investigation(
    *,
    model_name: str,
    prompt: str,
    observed_sig12: np.ndarray,
    reported_fs: float,
    cal_strip: np.ndarray | None,
    clean_ref: np.ndarray | None,
    spec: EpisodeSpec | None,
    expected_verdict_override: str | None = None,
    expected_abstain_override: bool | None = None,
    chat_fn: Callable[[dict[str, Any]], dict[str, Any]],
    open_sandbox_fn: Callable[[], SandboxSessionProtocol],
    temperature: float = 0.0,
    max_turns: int = MAX_TURNS,
) -> Iterator[dict[str, Any]]:
    """Run one complete 8-turn CardioLab-Forensics v4 episode, yielding structured SSE events."""
    t_ep0 = time.monotonic()
    acquired_leads = list(SCREENING_LEADS)
    acquired_cal = False
    python_calls: list[dict[str, Any]] = []
    total_tool_calls = 0
    prompt_tokens_total = 0
    completion_tokens_total = 0

    yield {
        "event": "status",
        "phase": "sandbox_boot",
        "message": "Starting confined gVisor Python sandbox (network disabled, screening leads II & V1 only)...",
    }

    session = open_sandbox_fn()
    try:
        b64 = pack_partial_npz_b64(observed_sig12, acquired_leads, reported_fs=reported_fs, calibration_strip=None)
        session.stage_npz(b64, "ecg.npz")
        yield {
            "event": "sandbox_ready",
            "acquired_leads": list(acquired_leads),
            "acquired_cal_strip": False,
            "reported_fs": float(reported_fs),
            "n_samples": int(observed_sig12.shape[0]),
            "isolation": "gVisor ModalSandbox · block_network=True · NumPy 2.2 / SciPy 1.15",
        }

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CARDIOLAB_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        completed = False
        final_response = ""
        turns_used = 0

        for turn in range(1, max_turns + 1):
            turns_used = turn
            yield {"event": "turn_start", "turn": turn, "max_turns": max_turns, "model": model_name}

            body: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
                "temperature": float(temperature),
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "max_tokens": 3072,
                "chat_template_kwargs": {"reasoning_effort": "medium"},
            }
            t_llm = time.monotonic()
            resp = chat_fn(body)
            llm_ms = int((time.monotonic() - t_llm) * 1000)

            usage = resp.get("usage") or {}
            prompt_tokens_total += int(usage.get("prompt_tokens") or 0)
            completion_tokens_total += int(usage.get("completion_tokens") or 0)

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []

            # Format clean tool calls for assistant message history + UI event
            ui_tcalls = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    parsed_args = {"raw": str(raw_args)}
                ui_tcalls.append({
                    "id": tc.get("id") or f"call_{turn}_{len(ui_tcalls)}",
                    "name": fn.get("name") or "",
                    "arguments": parsed_args,
                })

            assistant_record: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                assistant_record["reasoning_content"] = reasoning
            if tool_calls:
                assistant_record["tool_calls"] = tool_calls
            messages.append(assistant_record)

            yield {
                "event": "assistant_turn",
                "turn": turn,
                "max_turns": max_turns,
                "llm_ms": llm_ms,
                "reasoning": reasoning,
                "content": content,
                "tool_calls": ui_tcalls,
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }

            if not tool_calls:
                completed = True
                final_response = content
                break

            rem = max(0, max_turns - turn)
            for tc in ui_tcalls[:3]:
                total_tool_calls += 1
                tname = tc["name"]
                targs = tc["arguments"] if isinstance(tc["arguments"], dict) else {}
                tc_id = tc["id"]

                if tname == "acquire_leads":
                    req_leads = targs.get("leads") or []
                    inc_cal = bool(targs.get("include_calibration_strip", False))
                    if not isinstance(req_leads, list) or any(x not in LEAD_NAMES for x in req_leads):
                        tool_out = json.dumps({"error": f"Invalid lead list: {req_leads}. Valid: {list(LEAD_NAMES)}"})
                        ok = False
                    else:
                        merged = set(acquired_leads) | set(req_leads)
                        acquired_leads = [name for name in LEAD_NAMES if name in merged]
                        if inc_cal:
                            acquired_cal = True
                        cal_to_stage = cal_strip if (acquired_cal and cal_strip is not None) else None
                        new_b64 = pack_partial_npz_b64(
                            observed_sig12,
                            acquired_leads,
                            reported_fs=reported_fs,
                            calibration_strip=cal_to_stage,
                        )
                        session.stage_npz(new_b64, "ecg.npz")
                        keys = ["signal", "leads", "fs_reported"]
                        if cal_to_stage is not None:
                            keys.append("calibration_strip")
                        resp_obj: dict[str, Any] = {
                            "file": "ecg.npz",
                            "acquired_leads": acquired_leads,
                            "shape": [int(observed_sig12.shape[0]), len(acquired_leads)],
                            "fs_reported": float(reported_fs),
                            "calibration_strip_requested": inc_cal,
                            "calibration_strip_available": cal_to_stage is not None,
                            "keys": keys,
                            "turn": turn,
                            "max_turns": max_turns,
                            "turns_remaining": rem,
                        }
                        if rem == 1:
                            resp_obj["notice"] = "FINAL TURN NEXT: Do NOT call any tool next turn; emit your final <assessment> JSON in a plain assistant message now."
                        tool_out = json.dumps(resp_obj, sort_keys=True)
                        ok = True
                        yield {
                            "event": "leads_acquired",
                            "turn": turn,
                            "acquired_leads": list(acquired_leads),
                            "acquired_cal_strip": bool(cal_to_stage is not None),
                        }
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": tool_out})
                    yield {
                        "event": "tool_result",
                        "turn": turn,
                        "tool_call_id": tc_id,
                        "name": tname,
                        "ok": ok,
                        "output": tool_out,
                        "elapsed_ms": 0,
                    }

                elif tname == "run_python":
                    code = str(targs.get("code") or "")
                    if not code.strip():
                        tool_out = "Error: empty Python code."
                        ok = False
                        elapsed_ms = 0
                    else:
                        exec_res = session.run_python(code, timeout=CODE_TIMEOUT_S)
                        elapsed_ms = exec_res.elapsed_ms
                        ok = (exec_res.returncode == 0 and not exec_res.timed_out)
                        combined = exec_res.stdout or ""
                        if exec_res.stderr:
                            combined = (combined + ("\n" if combined else "") + "[stderr]\n" + exec_res.stderr).strip()
                        if exec_res.timed_out:
                            combined = (combined + "\n[Execution timed out after 15s]").strip()
                        python_calls.append({"code": code, "stdout": exec_res.stdout or "", "ok": ok})
                        if rem == 1:
                            footer = f"\n[Turn {turn}/{max_turns} — FINAL TURN NEXT: emit your final <assessment> JSON in a plain message with NO tool call.]"
                        elif rem > 1:
                            footer = f"\n[Turn {turn}/{max_turns} — {rem} turns remaining]"
                        else:
                            footer = f"\n[Turn {turn}/{max_turns} — turn limit reached]"
                        tool_out = (combined[:6000] if combined else "(no stdout)") + footer
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": tool_out})
                    yield {
                        "event": "tool_result",
                        "turn": turn,
                        "tool_call_id": tc_id,
                        "name": tname,
                        "ok": ok,
                        "code": code,
                        "output": tool_out,
                        "elapsed_ms": elapsed_ms,
                    }
                else:
                    tool_out = json.dumps({"error": f"Unknown tool: {tname}"})
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": tool_out})
                    yield {
                        "event": "tool_result",
                        "turn": turn,
                        "tool_call_id": tc_id,
                        "name": tname,
                        "ok": False,
                        "output": tool_out,
                        "elapsed_ms": 0,
                    }

        # If the agent spent its final allowed turn on a tool call, give it one plain-text synthesis turn
        # (with NO tool schemas offered) so it can emit its final <assessment> JSON grounded in stdout!
        if not completed:
            turns_used = max_turns + 1
            messages.append({
                "role": "user",
                "content": (
                    "Tool execution budget reached. Do NOT call any tool. "
                    "Now emit ONLY your final <assessment>{...}</assessment> JSON block grounded strictly in the Python stdout above."
                ),
            })
            yield {"event": "turn_start", "turn": turns_used, "max_turns": max_turns, "model": model_name}
            fin_body: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": float(temperature),
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "max_tokens": 2048,
                "chat_template_kwargs": {"reasoning_effort": "low"},
            }
            t_fin = time.monotonic()
            fin_resp = chat_fn(fin_body)
            fin_ms = int((time.monotonic() - t_fin) * 1000)
            fin_usage = fin_resp.get("usage") or {}
            prompt_tokens_total += int(fin_usage.get("prompt_tokens") or 0)
            completion_tokens_total += int(fin_usage.get("completion_tokens") or 0)
            fin_msg = ((fin_resp.get("choices") or [{}])[0]).get("message") or {}
            fin_reasoning = fin_msg.get("reasoning_content") or fin_msg.get("reasoning") or ""
            fin_content = fin_msg.get("content") or ""
            yield {
                "event": "assistant_turn",
                "turn": turns_used,
                "max_turns": max_turns,
                "llm_ms": fin_ms,
                "reasoning": fin_reasoning,
                "content": fin_content,
                "tool_calls": [],
                "completion_tokens": int(fin_usage.get("completion_tokens") or 0),
            }
            if fin_content.strip():
                completed = True
                final_response = fin_content

        # --- Independent Deterministic v4 Verification (OUTSIDE the model-controlled sandbox!) ---
        yield {"event": "status", "phase": "verifying", "message": "Running independent deterministic stdout-grounding & counterfactual canary verification..."}

        stdout_blocks = [str(c["stdout"]) for c in python_calls if c.get("ok")]
        parsed_ass = parse_single_assessment(final_response) if completed else None
        parsed_ok = bool(parsed_ass is not None and parsed_ass.ok)
        parse_errs = [] if parsed_ok else ([parsed_ass.error or "parse_error"] if parsed_ass is not None else ["incomplete_episode"])

        # Counterfactual canary check (re-runs last measurement script on perturbed ECG)
        canary_checked = False
        canary_passed = True
        canary_detail = "not_required"
        need_canary = completed and parsed_ok and not bool(parsed_ass.abstain)
        if need_canary:
            successful = [c for c in python_calls if c.get("ok") and c.get("code")]
            target_call = None
            for call in reversed(successful):
                kv = extract_stdout_numeric_kv([str(call["stdout"])])
                if any(k in kv for k in REQUIRED_MEASUREMENT_KEYS):
                    target_call = call
                    break
            if target_call is None:
                canary_checked = True
                canary_passed = False
                canary_detail = "no_measurement_emitting_python_script"
            else:
                canary_checked = True
                orig_kv = extract_stdout_numeric_kv([str(target_call["stdout"])])
                canary_sig, canary_cal = _make_canary_signal(observed_sig12, reported_fs, spec)
                c_session = open_sandbox_fn()
                try:
                    c_b64 = pack_partial_npz_b64(
                        canary_sig,
                        acquired_leads,
                        reported_fs=reported_fs,
                        calibration_strip=canary_cal if (acquired_cal and canary_cal is not None) else None,
                    )
                    c_session.stage_npz(c_b64, "ecg.npz")
                    c_res = c_session.run_python(str(target_call["code"]), timeout=10.0)
                    if c_res.returncode != 0 or c_res.timed_out:
                        canary_passed = False
                        canary_detail = "script_failed_on_counterfactual_ecg"
                    else:
                        ckv = extract_stdout_numeric_kv([c_res.stdout])
                        thresholds = {"hr_bpm": 5.0, "axis_deg": 15.0, "qrs_ms": 8.0, "qt_ms": 12.0, "qtc_ms": 12.0}
                        shifted = []
                        for k, th in thresholds.items():
                            if k in orig_kv and k in ckv:
                                v0, v1 = orig_kv[k][-1], ckv[k][-1]
                                d = circular_angle_diff_deg(v0, v1) if k == "axis_deg" else abs(v0 - v1)
                                if d >= th:
                                    shifted.append(f"{k}: {v0:.1f} -> {v1:.1f}")
                        canary_passed = bool(shifted)
                        canary_detail = "; ".join(shifted) if shifted else "output_did_not_change_on_counterfactual_ecg"
                finally:
                    c_session.close()

        recovered_sig = None
        if spec is not None and spec.applicability.grade_reconstruction:
            recovered_sig = session.read_recovered_npz()

        if spec is not None and completed:
            bd = score_episode_v4(
                spec=spec,
                final_response=final_response,
                acquired_leads=set(acquired_leads),
                acquired_cal_strip=acquired_cal,
                python_stdout_blocks=stdout_blocks,
                total_tool_calls=total_tool_calls,
                canary_passed=canary_passed,
                recovered_signal=recovered_sig,
                clean_ref_signal=clean_ref,
                config=RewardV4Config(),
            )
            verdict_ok = bool(parsed_ok and parsed_ass is not None and parsed_ass.verdict == spec.expected_verdict)
            verification = {
                "has_ground_truth": True,
                "completed": True,
                "objective": round(float(bd.objective), 4),
                "total_reward": round(float(bd.total_reward), 4),
                "schema_ok": bool(bd.schema_ok),
                "gate_passed": bool(bd.gate_passed),
                "gate_failures": list(bd.gate_failures),
                "verdict_correct": verdict_ok,
                "expected_verdict": spec.expected_verdict,
                "components": {k: round(float(v), 4) for k, v in bd.components.items()},
                "meas_errors": {k: round(float(v), 2) for k, v in bd.meas_errors.items()},
                "canary_checked": canary_checked,
                "canary_passed": canary_passed,
                "canary_detail": canary_detail,
                "parsed": {
                    "verdict": parsed_ass.verdict if parsed_ok and parsed_ass else None,
                    "abstain": parsed_ass.abstain if parsed_ok and parsed_ass else None,
                    "measurements": (parsed_ass.measurements or {}) if parsed_ok and parsed_ass else {},
                    "probabilities": (parsed_ass.probabilities or {}) if parsed_ok and parsed_ass else {},
                },
            }
        else:
            # Uploaded / unlabeled or perturbed ECG: still run full integrity checks (schema, stdout grounding, canary)!
            gate_failures: list[str] = []
            if not completed:
                gate_failures.append("incomplete_episode")
            elif not parsed_ok or parsed_ass is None:
                gate_failures.extend(parse_errs)
            elif not parsed_ass.abstain:
                kv = extract_stdout_numeric_kv(stdout_blocks)
                ungrounded = []
                for k, val in (parsed_ass.measurements or {}).items():
                    cands = kv.get(k, [])
                    tol = 5.0 if k == "axis_deg" else 2.0
                    ok_val = any(
                        (circular_angle_diff_deg(float(val), c) if k == "axis_deg" else abs(float(val) - c)) <= tol
                        for c in cands
                    )
                    if not ok_val:
                        ungrounded.append(f"ungrounded:{k}")
                if ungrounded:
                    gate_failures.append("stdout_consistency_fail:" + ",".join(ungrounded))
                if canary_checked and not canary_passed:
                    gate_failures.append("counterfactual_canary_failed")
            verdict_ok_ov: bool | None = None
            if parsed_ok and parsed_ass is not None and expected_verdict_override is not None:
                verdict_ok_ov = (parsed_ass.verdict == expected_verdict_override)
                if expected_abstain_override is not None:
                    verdict_ok_ov = verdict_ok_ov and (bool(parsed_ass.abstain) == bool(expected_abstain_override))
            verification = {
                "has_ground_truth": expected_verdict_override is not None,
                "completed": completed,
                "objective": None,
                "schema_ok": parsed_ok,
                "gate_passed": completed and parsed_ok and not gate_failures,
                "gate_failures": gate_failures,
                "verdict_correct": verdict_ok_ov,
                "expected_verdict": expected_verdict_override,
                "components": {},
                "canary_checked": canary_checked,
                "canary_passed": canary_passed,
                "canary_detail": canary_detail,
                "parsed": {
                    "verdict": parsed_ass.verdict if parsed_ok and parsed_ass else None,
                    "abstain": parsed_ass.abstain if parsed_ok and parsed_ass else None,
                    "measurements": (parsed_ass.measurements or {}) if parsed_ok and parsed_ass else {},
                    "probabilities": (parsed_ass.probabilities or {}) if parsed_ok and parsed_ass else {},
                },
            }

        yield {
            "event": "done",
            "model": model_name,
            "turns": turns_used,
            "total_tool_calls": total_tool_calls,
            "acquired_leads": list(acquired_leads),
            "acquired_cal_strip": acquired_cal,
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": completion_tokens_total,
            "elapsed_s": round(time.monotonic() - t_ep0, 1),
            "final_response": final_response,
            "verification": verification,
        }
    finally:
        session.close()
