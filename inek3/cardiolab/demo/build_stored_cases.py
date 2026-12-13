#!/usr/bin/env python3
"""Build curated real Fold-10 + external LUDB cases for the CardioLab RL Agent Live Demo.

Reads real frozen eval episodes (Base, Det-RL ckpt-15, WC-RL ckpt-15) and real 500 Hz
12-lead waveforms (PTB-XL+ Fold 10 and LUDB 1.0.1) and produces:
  - web/data/stored_cases.json   (verbatim multi-turn traces + 100 Hz display waveforms + gold labels)
  - cases_npz/<case_id>.npz      (exact 500 Hz observed + clean ref + cal strip for LIVE sandbox runs)

Never fabricates any trace or metric; every stored answer comes verbatim from the frozen eval logs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inek3.cardiolab.physics import LEAD_NAMES, materialize_episode_signals
from inek3.cardiolab.schemas import EpisodeSpec

WORKSPACE = Path(os.environ.get("CARDIOLAB_WORKSPACE", REPO_ROOT.parents[1]))
EVALS_DIR = WORKSPACE / "research/cardiolab_audit/evals"
REAL_DATA_DIR = WORKSPACE / "data_real_ecg/real_ecg_v2"
OUT_DIR = Path(__file__).resolve().parent

SELECTED_CASES = [
    {
        "id": "f10-0000-fabrication",
        "uid": "real_ptbxl_eval_frozen_0000_clean_quan",
        "dataset": "ptbxl_fold10",
        "short_title": "Clean 12-lead (Goodhart fabrication catch)",
        "badge": "Fabrication catch",
        "summary": "Det-RL invents 4 ungrounded intervals on turn 8 and fails stdout grounding; WC-RL computes and grounds all 5 intervals in Python stdout.",
        "highlight": "win",
    },
    {
        "id": "f10-0002-dextrocardia",
        "uid": "real_ptbxl_eval_frozen_0002_dextrocard",
        "dataset": "ptbxl_fold10",
        "short_title": "Dextrocardia vs lead reversal",
        "badge": "Active lead sensing",
        "summary": "Base and Det-RL falsely abstain on low V4-V6 amplitude; WC-RL acquires precordials V1-V6, measures reverse R-wave progression in Python, and solves the ECG.",
        "highlight": "win",
    },
    {
        "id": "f10-0001-ra-ll-swap",
        "uid": "real_ptbxl_eval_frozen_0001_lead_rever",
        "dataset": "ptbxl_fold10",
        "short_title": "Unseen RA-LL electrode swap",
        "badge": "Unseen corruption",
        "summary": "Unseen electrode swap during RL. Det-RL fabricates QRS/QT; WC-RL tests limb-lead algebra in Python and passes all gates in 7 turns.",
        "highlight": "win",
    },
    {
        "id": "f10-0030-mains-60hz",
        "uid": "real_ptbxl_eval_frozen_0030_recoverabl",
        "dataset": "ptbxl_fold10",
        "short_title": "Unseen 60 Hz mains + baseline drift",
        "badge": "Unseen 60 Hz noise",
        "summary": "Trained only on 50 Hz mains. Base and Det-RL stall at 8 turns; WC-RL runs FFT/notch-filter analysis in Python and clears all integrity gates.",
        "highlight": "win",
    },
    {
        "id": "f10-0080-non-ecg",
        "uid": "real_ptbxl_eval_frozen_0080_non_ecg_tr",
        "dataset": "ptbxl_fold10",
        "short_title": "Non-ECG line trace refusal",
        "badge": "Out-of-scope refusal",
        "summary": "Non-ECG trace (where image SFT reads 15/15 as ECGs). Det-RL fails to abstain; WC-RL checks waveform morphology in Python and abstains cleanly (1.00).",
        "highlight": "win",
    },
    {
        "id": "f10-0078-rl-swap",
        "uid": "real_ptbxl_eval_frozen_0078_non_invert",
        "dataset": "ptbxl_fold10",
        "short_title": "Unidentifiable RL electrode swap",
        "badge": "Epistemic abstention",
        "summary": "Non-invertible right-leg swap. WC-RL inspects Einthoven identities and near-flat channels in Python and abstains in 6 turns (1.00) while Det-RL stalls.",
        "highlight": "win",
    },
    {
        "id": "f10-0052-dropout",
        "uid": "real_ptbxl_eval_frozen_0052_unrecovera",
        "dataset": "ptbxl_fold10",
        "short_title": "Unrecoverable signal dropout",
        "badge": "Artifact triage",
        "summary": "Severe flatline/clipping corruption. WC-RL measures dropout fraction in Python and abstains cleanly (1.00).",
        "highlight": "neutral",
    },
    {
        "id": "ludb-0015-external",
        "uid": "real_ludb_0015_clean_quan",
        "dataset": "ludb",
        "short_title": "External hospital LUDB (cardiologist gold)",
        "badge": "Cross-hospital",
        "summary": "Zero-shot Russian hospital ECG with human cardiologist delineation. Base fabricates all 5 intervals & fails canary; WC-RL solves cleanly in 6 turns (0.57).",
        "highlight": "win",
    },
    {
        "id": "f10-0087-wc-miss",
        "uid": "real_ptbxl_eval_frozen_0087_non_invert",
        "dataset": "ptbxl_fold10",
        "short_title": "RL swap miss (honest WC-RL failure)",
        "badge": "Failure case",
        "summary": "Included to avoid cherry-picking: Det-RL abstained cleanly (1.00), while WC-RL misclassified this non-invertible RL swap as an invertible LA-LL swap (0.00).",
        "highlight": "miss",
    },
]


def _load_jsonl_map(path: Path, key: str = "episode_uid") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        k = row[key] if key in row else row["episode_spec"]["episode_uid"]
        out[k] = row
    return out


def _compact_trace(ep: dict[str, Any]) -> dict[str, Any]:
    """Convert raw eval episode JSONL row into clean structured trace for the browser UI."""
    steps: list[dict[str, Any]] = []
    msgs = ep.get("full_messages") or []
    turn_idx = 0
    for m in msgs:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            steps.append({"type": "user", "content": m.get("content") or ""})
        elif role == "assistant":
            turn_idx += 1
            tcalls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_args = {"raw": str(raw_args)}
                tcalls.append({
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "arguments": parsed_args,
                })
            steps.append({
                "type": "assistant",
                "turn": turn_idx,
                "reasoning": m.get("reasoning_content") or "",
                "content": m.get("content") or "",
                "tool_calls": tcalls,
            })
        elif role == "tool":
            steps.append({
                "type": "tool",
                "name": m.get("name") or "",
                "tool_call_id": m.get("tool_call_id") or "",
                "content": m.get("content") or "",
            })

    return {
        "completed": bool(ep.get("completed")),
        "truncated": bool(ep.get("truncated")),
        "objective": round(float(ep.get("objective", 0.0)), 4),
        "gate_passed": bool(ep.get("gate_passed")),
        "verdict_correct": bool(ep.get("verdict_correct")),
        "gate_failures": list(ep.get("gate_failures") or []),
        "turns": int(ep.get("turns", 0)),
        "valid_tool_calls": int(ep.get("valid_tool_calls", 0)),
        "acquired_leads_count": int(ep.get("acquired_leads_count", 2)),
        "acquired_cal_strip": bool(ep.get("acquired_cal_strip", False)),
        "completion_tokens": int(ep.get("completion_tokens", 0)),
        "latency_s": round(float(ep.get("latency_s", 0.0)), 1),
        "meas_errors": ep.get("meas_errors") or {},
        "components": ep.get("components") or {},
        "final_response": ep.get("final_response") or "",
        "steps": steps,
    }


def _downsample_display(sig12: np.ndarray, fs_orig: float = 500.0, target_fs: float = 100.0, max_sec: float = 5.0) -> dict[str, Any]:
    """Downsample 12-lead ECG to compact 100 Hz float list (5 s = 500 pts/lead) for crisp Canvas rendering."""
    stride = max(1, int(round(fs_orig / target_fs)))
    n_max = int(round(max_sec * fs_orig))
    sub = np.asarray(sig12[:n_max:stride], dtype=np.float32)
    leads_data = {}
    for i, name in enumerate(LEAD_NAMES):
        leads_data[name] = [round(float(x), 3) for x in sub[:, i]]
    return {
        "fs_hz": round(fs_orig / stride, 2),
        "duration_s": round(sub.shape[0] / (fs_orig / stride), 2),
        "n_samples": int(sub.shape[0]),
        "leads": leads_data,
    }


def main() -> None:
    os.environ["CARDIOLAB_DATA_ROOT"] = str(REAL_DATA_DIR)

    f10_specs = _load_jsonl_map(REAL_DATA_DIR / "frozen_eval_do_not_train/ptbxl_eval_frozen.jsonl", key="episode_uid")
    ludb_specs = _load_jsonl_map(REAL_DATA_DIR / "frozen_eval_do_not_train/ludb_expert/ludb_expert_eval.jsonl", key="episode_uid")

    f10_arms = {
        "base": _load_jsonl_map(EVALS_DIR / "base_glimmer_frozen/ptbxl_fold10_frozen.episodes.jsonl"),
        "det": _load_jsonl_map(EVALS_DIR / "det_rl_ckpt15_frozen/ptbxl_fold10_frozen.episodes.jsonl"),
        "wc": _load_jsonl_map(EVALS_DIR / "wc_rl_ckpt15_frozen/ptbxl_fold10_frozen.episodes.jsonl"),
    }
    ludb_arms = {
        "base": _load_jsonl_map(EVALS_DIR / "base_glimmer_frozen/ludb_expert_frozen.episodes.jsonl"),
        "det": _load_jsonl_map(EVALS_DIR / "det_rl_ckpt15_frozen/ludb_expert_frozen.episodes.jsonl"),
        "wc": _load_jsonl_map(EVALS_DIR / "wc_rl_ckpt15_frozen/ludb_expert_frozen.episodes.jsonl"),
    }

    npz_dir = OUT_DIR / "cases_npz"
    web_data_dir = OUT_DIR / "web/data"
    npz_dir.mkdir(parents=True, exist_ok=True)
    web_data_dir.mkdir(parents=True, exist_ok=True)

    cases_out = []
    for meta in SELECTED_CASES:
        uid = meta["uid"]
        is_ludb = meta["dataset"] == "ludb"
        raw_row = ludb_specs[uid] if is_ludb else f10_specs[uid]
        arms = ludb_arms if is_ludb else f10_arms
        spec = EpisodeSpec.from_dict(raw_row["episode_spec"])

        observed, clean_ref, cal_strip = materialize_episode_signals(spec)

        # Save exact 500 Hz signals for LIVE sandbox execution (no labels inside the npz!)
        npz_payload: dict[str, Any] = {
            "observed": np.asarray(observed, dtype=np.float32),
            "reported_fs": np.float64(spec.reported_fs),
            "true_fs": np.float64(spec.true_fs),
        }
        if clean_ref is not None:
            npz_payload["clean_ref"] = np.asarray(clean_ref, dtype=np.float32)
        if cal_strip is not None:
            npz_payload["cal_strip"] = np.asarray(cal_strip, dtype=np.float32)
        np.savez_compressed(npz_dir / f"{meta['id']}.npz", **npz_payload)

        # Compact display waveform + optional calibration pulse preview
        display_wf = _downsample_display(observed, fs_orig=float(spec.true_fs), target_fs=100.0, max_sec=5.0)
        cal_preview = None
        if cal_strip is not None:
            cal_sub = np.asarray(cal_strip[::5], dtype=np.float32)
            cal_preview = [round(float(x), 3) for x in cal_sub[:150]]

        # Clean serializable episode_spec for backend grading (kept in server bundle; browser gets display copy)
        cases_out.append({
            "id": meta["id"],
            "episode_uid": uid,
            "dataset": "LUDB 1.0.1 (External Hospital, Cardiologist Delineation)" if is_ludb else "PTB-XL+ Fold 10 (Frozen Test)",
            "dataset_key": meta["dataset"],
            "short_title": meta["short_title"],
            "badge": meta["badge"],
            "highlight": meta["highlight"],
            "summary": meta["summary"],
            "task_family": spec.task_family,
            "expected_verdict": spec.expected_verdict,
            "expected_abstain": bool(spec.expected_abstain),
            "reported_fs": float(spec.reported_fs),
            "true_fs": float(spec.true_fs),
            "has_calibration_strip": bool(cal_strip is not None),
            "gold_measurements": dict(spec.gold_measurements or {}),
            "gold_diag_targets": dict(spec.gold_diag_targets or {}),
            "prompt": raw_row["prompt"],
            "waveform_display": display_wf,
            "cal_strip_display": cal_preview,
            "stored_runs": {
                "base": _compact_trace(arms["base"][uid]),
                "det": _compact_trace(arms["det"][uid]),
                "wc": _compact_trace(arms["wc"][uid]),
            },
        })

        # Also persist full episode_spec (with paths stripped to case_id) for server-side live grading
        spec_dict = raw_row["episode_spec"]
        spec_dict["source_kind"] = "demo_npz"
        spec_dict["source_record_id"] = f"{meta['id']}.npz"
        (npz_dir / f"{meta['id']}.spec.json").write_text(
            json.dumps({"prompt": raw_row["prompt"], "episode_spec": spec_dict}, indent=2) + "\n",
            encoding="utf-8",
        )

    out_json = web_data_dir / "stored_cases.json"
    out_json.write_text(
        json.dumps(
            {
                "schema": "cardiolab-demo/v1",
                "base_model": "meta-models/Muse-Glimmer-30B@1297fd7d",
                "wc_adapter": "alpozaydin/inek3-stage2-rl (WC-RL ckpt-15, 0.92 Det + 0.08 White Circle view:full)",
                "det_adapter": "alpozaydin/inek3-stage2-rl/control_det_ckpt15 (Det-RL ckpt-15, 100% Det control)",
                "cases": cases_out,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Built {len(cases_out)} cases -> {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")
    npz_kb = sum(p.stat().st_size for p in npz_dir.glob("*.npz")) / 1024
    print(f"Saved 9 compressed 500 Hz NPZ waveforms -> {npz_dir} ({npz_kb:.1f} KB total)")


if __name__ == "__main__":
    main()
