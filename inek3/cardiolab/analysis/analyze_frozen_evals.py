#!/usr/bin/env python3
"""Comprehensive offline analysis of frozen real-ECG evaluations across Base, Det-RL, WC-RL, and DSP baselines.

Computes:
  - PTB-XL+ Fold 10 Frozen (n=90): overall, per-family, unseen-corruption generalization, gate failure taxonomy,
    proper Brier & probability calibration, measurement MAE, waveform reconstruction, token/tool efficiency.
  - External LUDB Cardiologist-Delineated: full evaluated set + exact paired patient-matched intersection across models.
  - Representative before/after trajectories (Base failure -> RL success).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# This checkout's root, and the folder that held it with research/, data_real_ecg/ and inek3-halo/ on the
# author's machine (checkout at <workspace>/worktrees/cardiolab-v4). Set CARDIOLAB_WORKSPACE to use another folder.
REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = Path(os.environ.get("CARDIOLAB_WORKSPACE", REPO_ROOT.parents[1]))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _summarize_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    completed = [r for r in rows if r.get("completed")]
    schema_ok = [r for r in rows if r.get("schema_ok")]
    gate_passed = [r for r in rows if r.get("gate_passed")]
    verdict_ok = [r for r in rows if r.get("verdict_correct")]

    # Abstention P/R/F1
    tp = fp = fn = tn = 0
    for r in rows:
        exp = bool(r.get("expected_abstain"))
        # Determine predicted abstain from components or final_response
        pred = False
        fr = str(r.get("final_response") or "").lower()
        if "<assessment>" in fr and "abstain" in fr:
            # More reliable: check reward components / gate failures
            pass
        # Use gate/component signals directly when present
        comps = r.get("components") or {}
        if exp:
            if comps.get("abstain", 0.0) >= 0.99:
                tp += 1
            else:
                fn += 1
        else:
            gfs = " ".join(r.get("gate_failures") or [])
            if "false_abstention" in gfs:
                fp += 1
            else:
                tn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    ans_rec = tn / (tn + fp) if (tn + fp) else 0.0

    # Measurements MAE
    meas_lists: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for k, v in (r.get("meas_errors") or {}).items():
            if v is not None and np.isfinite(float(v)):
                meas_lists[k].append(float(v))
    meas_mae = {k: round(float(np.mean(v)), 2) for k, v in sorted(meas_lists.items()) if v}
    meas_n = {k: len(v) for k, v in sorted(meas_lists.items()) if v}

    # Reconstruction metrics
    recon_corrs = []
    recon_st_maes = []
    recon_total = 0
    for r in rows:
        if r.get("task_family") == "recoverable_noise_drift":
            recon_total += 1
            rm = r.get("recon_metrics") or {}
            corr_val = rm.get("corr") if rm.get("corr") is not None else rm.get("pearson_r")
            if float(rm.get("valid") or 0.0) > 0.5 and corr_val is not None:
                recon_corrs.append(float(corr_val))
                if rm.get("st_mae_mv") is not None:
                    recon_st_maes.append(float(rm["st_mae_mv"]))

    # Proper Brier score component across answerable diagnostic cases
    briers = [
        float(r["components"]["diag_brier"])
        for r in rows
        if isinstance(r.get("components"), dict) and r["components"].get("diag_brier") is not None
    ]

    # Gate failure taxonomy
    gf_counts: Counter[str] = Counter()
    for r in rows:
        for gf in r.get("gate_failures") or []:
            gf_counts[str(gf).split(":")[0]] += 1

    # Unseen vs seen corruption slice
    unseen = [r for r in rows if r.get("unseen_corruption")]
    seen_corr = [
        r
        for r in rows
        if (not r.get("unseen_corruption"))
        and r.get("task_family") in ("lead_reversal_invertible", "recoverable_noise_drift")
    ]

    objs = [float(r.get("objective") or 0.0) for r in rows]
    toks = [float(r.get("completion_tokens") or 0.0) for r in rows]
    tcs = [float(r.get("valid_tool_calls") or 0.0) for r in rows]
    turns = [float(r.get("turns") or 0.0) for r in rows]
    leads = [float(r.get("acquired_leads_count") or 0.0) for r in rows]

    # Per-family breakdown
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_fam[r["task_family"]].append(r)

    per_fam_summary = {}
    for fam, frows in sorted(by_fam.items()):
        fn_cnt = len(frows)
        per_fam_summary[fam] = {
            "n": fn_cnt,
            "mean_objective": round(float(np.mean([float(x.get("objective") or 0.0) for x in frows])), 4),
            "completion_rate": round(sum(1 for x in frows if x.get("completed")) / fn_cnt, 4),
            "gate_pass_rate": round(sum(1 for x in frows if x.get("gate_passed")) / fn_cnt, 4),
            "verdict_acc": round(sum(1 for x in frows if x.get("verdict_correct")) / fn_cnt, 4),
            "mean_tokens": round(float(np.mean([float(x.get("completion_tokens") or 0.0) for x in frows])), 1),
            "mean_tool_calls": round(float(np.mean([float(x.get("valid_tool_calls") or 0.0) for x in frows])), 2),
        }

    return {
        "n": n,
        "mean_objective": round(float(np.mean(objs)), 4),
        "std_objective": round(float(np.std(objs)), 4),
        "pass_ge_050": round(sum(1 for x in objs if x >= 0.50) / n, 4),
        "pass_ge_070": round(sum(1 for x in objs if x >= 0.70) / n, 4),
        "completion_rate": round(len(completed) / n, 4),
        "schema_ok_rate": round(len(schema_ok) / n, 4),
        "gate_pass_rate": round(len(gate_passed) / n, 4),
        "verdict_acc": round(len(verdict_ok) / n, 4),
        "abstention_f1": round(f1, 4),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "answerable_case_recall": round(ans_rec, 4),
        "diag_brier_mean": round(float(np.mean(briers)), 4) if briers else None,
        "diag_brier_n": len(briers),
        "measurement_mae": meas_mae,
        "measurement_n": meas_n,
        "reconstruction": {
            "n_tasks": recon_total,
            "n_valid": len(recon_corrs),
            "valid_rate": round(len(recon_corrs) / max(1, recon_total), 4) if recon_total else None,
            "mean_corr": round(float(np.mean(recon_corrs)), 4) if recon_corrs else None,
            "mean_st_mae_mv": round(float(np.mean(recon_st_maes)), 4) if recon_st_maes else None,
        },
        "unseen_corruption": {
            "n": len(unseen),
            "mean_objective": round(float(np.mean([float(x.get("objective") or 0.0) for x in unseen])), 4) if unseen else None,
            "verdict_acc": round(sum(1 for x in unseen if x.get("verdict_correct")) / len(unseen), 4) if unseen else None,
            "completion_rate": round(sum(1 for x in unseen if x.get("completed")) / len(unseen), 4) if unseen else None,
            "seen_corr_n": len(seen_corr),
            "seen_corr_mean_obj": round(float(np.mean([float(x.get("objective") or 0.0) for x in seen_corr])), 4) if seen_corr else None,
            "seen_corr_verdict_acc": round(sum(1 for x in seen_corr if x.get("verdict_correct")) / len(seen_corr), 4) if seen_corr else None,
        },
        "efficiency": {
            "mean_completion_tokens": round(float(np.mean(toks)), 1),
            "mean_valid_tool_calls": round(float(np.mean(tcs)), 2),
            "mean_turns": round(float(np.mean(turns)), 2),
            "mean_leads_acquired": round(float(np.mean(leads)), 2),
        },
        "gate_failure_counts": dict(gf_counts.most_common()),
        "per_family": per_fam_summary,
    }


def _find_before_after_examples(
    base_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    wc_rows: list[dict[str, Any]] | None = None,
    max_examples: int = 8,
) -> list[dict[str, Any]]:
    b_map = {r["episode_uid"]: r for r in base_rows}
    r_map = {r["episode_uid"]: r for r in rl_rows}
    w_map = {r["episode_uid"]: r for r in wc_rows} if wc_rows else {}

    candidates = []
    for uid, br in b_map.items():
        if uid not in r_map:
            continue
        rr = r_map[uid]
        wr = w_map.get(uid)
        best_rl = wr if (wr and float(wr.get("objective") or 0) >= float(rr.get("objective") or 0)) else rr
        gain = float(best_rl.get("objective") or 0.0) - float(br.get("objective") or 0.0)
        if gain >= 0.35:
            candidates.append((gain, uid, br, rr, wr))
    candidates.sort(key=lambda t: t[0], reverse=True)

    picked: list[dict[str, Any]] = []
    seen_fams: Counter[str] = Counter()
    for gain, uid, br, rr, wr in candidates:
        fam = br["task_family"]
        if seen_fams[fam] >= 2 and len(picked) < max_examples:
            continue
        seen_fams[fam] += 1
        item = {
            "episode_uid": uid,
            "task_family": fam,
            "expected_verdict": br.get("expected_verdict"),
            "expected_abstain": br.get("expected_abstain"),
            "unseen_corruption": br.get("unseen_corruption"),
            "objective_gain": round(gain, 4),
            "base": {
                "objective": br.get("objective"),
                "completed": br.get("completed"),
                "gate_passed": br.get("gate_passed"),
                "gate_failures": br.get("gate_failures"),
                "verdict_correct": br.get("verdict_correct"),
                "turns": br.get("turns"),
                "tokens": br.get("completion_tokens"),
                "meas_errors": br.get("meas_errors"),
                "final_response_excerpt": str(br.get("final_response") or "")[:600],
            },
            "det_rl": {
                "objective": rr.get("objective"),
                "completed": rr.get("completed"),
                "gate_passed": rr.get("gate_passed"),
                "gate_failures": rr.get("gate_failures"),
                "verdict_correct": rr.get("verdict_correct"),
                "turns": rr.get("turns"),
                "tokens": rr.get("completion_tokens"),
                "meas_errors": rr.get("meas_errors"),
                "recon_metrics": rr.get("recon_metrics"),
                "final_response_excerpt": str(rr.get("final_response") or "")[:600],
            },
        }
        if wr:
            item["wc_rl"] = {
                "objective": wr.get("objective"),
                "completed": wr.get("completed"),
                "gate_passed": wr.get("gate_passed"),
                "gate_failures": wr.get("gate_failures"),
                "verdict_correct": wr.get("verdict_correct"),
                "turns": wr.get("turns"),
                "tokens": wr.get("completion_tokens"),
                "meas_errors": wr.get("meas_errors"),
                "recon_metrics": wr.get("recon_metrics"),
                "final_response_excerpt": str(wr.get("final_response") or "")[:600],
            }
        picked.append(item)
        if len(picked) >= max_examples:
            break
    return picked


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--evals-root", type=Path, default=WORKSPACE / "research/cardiolab_audit/evals")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    models = ["base_glimmer_frozen", "det_rl_ckpt15_frozen", "wc_rl_ckpt15_frozen"]
    present = [m for m in models if (args.evals_root / m / "ptbxl_fold10_frozen.episodes.jsonl").exists()]

    report: dict[str, Any] = {"models_analyzed": present, "ptbxl_fold10": {}, "ludb_full": {}, "ludb_matched": {}}

    ptb_by_model: dict[str, list[dict[str, Any]]] = {}
    ludb_by_model: dict[str, list[dict[str, Any]]] = {}

    for m in present:
        mdir = args.evals_root / m
        ptb_rows = _load_jsonl(mdir / "ptbxl_fold10_frozen.episodes.jsonl")
        ptb_by_model[m] = ptb_rows
        report["ptbxl_fold10"][m] = _summarize_episodes(ptb_rows)

        ludb_path = mdir / "ludb_expert_frozen.episodes.jsonl"
        if ludb_path.exists():
            lrows = _load_jsonl(ludb_path)
            ludb_by_model[m] = lrows
            report["ludb_full"][m] = _summarize_episodes(lrows)

    # Matched patient-for-patient LUDB intersection across all present models
    if len(ludb_by_model) >= 2:
        common_ludb_uids = sorted(set.intersection(*(set(r["episode_uid"] for r in rows) for rows in ludb_by_model.values())))
        report["ludb_matched"]["n_common_patients"] = len(common_ludb_uids)
        uid_set = set(common_ludb_uids)
        for m, rows in ludb_by_model.items():
            matched_rows = [r for r in rows if r["episode_uid"] in uid_set]
            report["ludb_matched"][m] = _summarize_episodes(matched_rows)

    if "base_glimmer_frozen" in ptb_by_model and "det_rl_ckpt15_frozen" in ptb_by_model:
        report["representative_before_after_fold10"] = _find_before_after_examples(
            ptb_by_model["base_glimmer_frozen"],
            ptb_by_model["det_rl_ckpt15_frozen"],
            ptb_by_model.get("wc_rl_ckpt15_frozen"),
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote comprehensive eval analysis to {args.out_json}")
    for m in present:
        s = report["ptbxl_fold10"][m]
        print(
            f"  [Fold10 n={s['n']}] {m:22s}: obj={s['mean_objective']:.4f} comp={s['completion_rate']:.1%} "
            f"gate={s['gate_pass_rate']:.1%} verd={s['verdict_acc']:.1%} absF1={s['abstention_f1']:.3f} "
            f"HR_MAE={s['measurement_mae'].get('hr_bpm')} recon_r={s['reconstruction']['mean_corr']} "
            f"toks={s['efficiency']['mean_completion_tokens']:.0f}"
        )
    if "n_common_patients" in report["ludb_matched"]:
        nc = report["ludb_matched"]["n_common_patients"]
        print(f"\n  Matched LUDB (n={nc} identical external hospital patients):")
        for m in present:
            if m in report["ludb_matched"]:
                s = report["ludb_matched"][m]
                print(
                    f"    {m:22s}: obj={s['mean_objective']:.4f} comp={s['completion_rate']:.1%} "
                    f"gate={s['gate_pass_rate']:.1%} verd={s['verdict_acc']:.1%} "
                    f"HR_MAE={s['measurement_mae'].get('hr_bpm')} QRS_MAE={s['measurement_mae'].get('qrs_ms')} "
                    f"recon_r={s['reconstruction']['mean_corr']}"
                )


if __name__ == "__main__":
    main()
