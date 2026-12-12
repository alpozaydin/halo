"""Zero-cost Phase 8 offline empirical baseline audit on real cached Fold-9 & U1 artifacts.

Reads committed team predictions directly from `inek3-halo@origin/main` via `git show`
(strictly NEVER reading blind-key.json or blind-reading.jsonl to preserve Ahmet's
human blind second-reading!).

Outputs:
  - research/cardiolab_audit/analysis/offline_baseline_results.json
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cardiolab_audit.code.reward_v3_baseline import (
    CLASSES_9,
    PTBXL_NATURAL_PRIORS,
    SLICE_A_PRIORS,
    v3_brier_skill_score,
    v3_phys_law_gate,
)
from cardiolab_audit.code.reward_v4_revised import (
    v4_exact_logical_constraints,
    v4_strictly_proper_brier,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
# The team repo checkout. Default: inek3-halo/ next to worktrees/ on the author's machine.
INEK3_REPO = os.environ.get("INEK3_REPO", str(Path(os.environ.get("CARDIOLAB_WORKSPACE", REPO_ROOT.parents[1])) / "inek3-halo"))
ANALYSIS_DIR = ROOT / "analysis"


def git_show_bytes(rel_path: str) -> bytes:
    return subprocess.check_output(["git", "-C", INEK3_REPO, "show", f"origin/main:{rel_path}"])


def load_jsonl(rel_path: str) -> list[dict[str, Any]]:
    raw = git_show_bytes(rel_path)
    if rel_path.endswith(".gz"):
        raw = gzip.decompress(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def ece_binary(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(targets[mask])))
    return float(ece)


def parse_meas_lines(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not text:
        return out
    m_hr = re.search(r"Heart rate:\s*([-+]?\d+(?:\.\d+)?)\s*bpm", text, re.I)
    m_qrs = re.search(r"QRS duration:\s*([-+]?\d+(?:\.\d+)?)\s*ms", text, re.I)
    m_ax = re.search(r"QRS axis:\s*([-+]?\d+(?:\.\d+)?)\s*deg", text, re.I)
    m_p = re.search(r"P waves:\s*(\w+)", text, re.I)
    if m_hr:
        out["hr_bpm"] = float(m_hr.group(1))
    if m_qrs:
        out["qrs_ms"] = float(m_qrs.group(1))
    if m_ax:
        out["axis_deg"] = float(m_ax.group(1))
    if m_p:
        out["p_waves"] = m_p.group(1).lower()
    return out


def gt_dict_from_row(row: dict[str, Any]) -> dict[str, int]:
    pos = set(row.get("superclasses", [])) | set(row.get("rhythms", []))
    return {k: (1 if k in pos else 0) for k in CLASSES_9}


def evaluate_prediction_set(
    name: str,
    preds_by_id: dict[int, dict[str, Any]],
    gt_by_id: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    shared_ids = sorted(set(preds_by_id.keys()) & set(gt_by_id.keys()))
    n = len(shared_ids)
    per_class_probs: dict[str, list[float]] = {k: [] for k in CLASSES_9}
    per_class_tgts: dict[str, list[int]] = {k: [] for k in CLASSES_9}
    v3_bss_vals = []
    v3_bss_zero_frac = 0
    v4_brier_vals = []
    v3_phys_penalized = 0
    v4_logic_penalized = 0
    hr_errs = []
    high_v3_bss_mi_fn = 0
    high_v3_bss_afib_fn = 0
    total_mi_pos = 0
    total_afib_pos = 0

    for eid in shared_ids:
        pred = preds_by_id[eid]
        gt_row = gt_by_id[eid]
        gt = gt_dict_from_row(gt_row)
        sp = pred.get("statement_probs") or {}
        st = pred.get("statements") or {}
        # Fall back to binary statements (0.95/0.05 or 1/0) if statement_probs absent (e.g. Astra)
        probs = {}
        for k in CLASSES_9:
            if k in sp and sp[k] is not None:
                probs[k] = float(sp[k])
            elif k in st and st[k] is not None:
                probs[k] = 1.0 if bool(st[k]) else 0.0
            else:
                probs[k] = 0.0

        for k in CLASSES_9:
            per_class_probs[k].append(probs[k])
            per_class_tgts[k].append(gt[k])

        bss = v3_brier_skill_score(probs, gt, priors=PTBXL_NATURAL_PRIORS, clip_zero=True)
        v4b = v4_strictly_proper_brier(probs, gt)
        v3_bss_vals.append(bss)
        if bss <= 1e-9:
            v3_bss_zero_frac += 1
        v4_brier_vals.append(v4b)

        hr_pred = pred.get("heart_rate")
        if hr_pred is not None and gt_row.get("heart_rate") is not None:
            hr_errs.append(abs(float(hr_pred) - float(gt_row["heart_rate"])))

        g3, _ = v3_phys_law_gate(probs, {"hr_bpm": hr_pred} if hr_pred is not None else {})
        if g3 < 1.0:
            v3_phys_penalized += 1
        g4, _ = v4_exact_logical_constraints(probs, unreadable=False)
        if g4 < 1.0:
            v4_logic_penalized += 1

        # High-reward clinical error audit: BSS >= 0.70 yet misses MI or AFIB!
        if gt["MI"] == 1:
            total_mi_pos += 1
            if bss >= 0.70 and probs["MI"] < 0.5:
                high_v3_bss_mi_fn += 1
        if gt["AFIB"] == 1:
            total_afib_pos += 1
            if bss >= 0.70 and probs["AFIB"] < 0.5:
                high_v3_bss_afib_fn += 1

    per_class_stats = {}
    aurocs = []
    eces = []
    briers = []
    for k in CLASSES_9:
        p = np.array(per_class_probs[k], dtype=np.float64)
        y = np.array(per_class_tgts[k], dtype=np.int32)
        brier = float(np.mean((p - y) ** 2))
        ece = ece_binary(p, y)
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        briers.append(brier)
        eces.append(ece)
        if not math.isnan(auc):
            aurocs.append(auc)
        per_class_stats[k] = {
            "pos": int(np.sum(y)),
            "mean_p": round(float(np.mean(p)), 4),
            "brier": round(brier, 4),
            "ece": round(ece, 4),
            "auroc": round(auc, 4) if not math.isnan(auc) else None,
        }

    return {
        "model": name,
        "n": n,
        "macro_auroc_9": round(float(np.mean(aurocs)), 4),
        "macro_brier_9": round(float(np.mean(briers)), 4),
        "macro_ece_9": round(float(np.mean(eces)), 4),
        "hr_mae_bpm": round(float(np.mean(hr_errs)), 3) if hr_errs else None,
        "v3_clipped_bss_mean": round(float(np.mean(v3_bss_vals)), 4),
        "v3_clipped_bss_zero_frac": round(v3_bss_zero_frac / max(1, n), 4),
        "v4_proper_brier_mean": round(float(np.mean(v4_brier_vals)), 4),
        "v3_phys_law_penalized_count": v3_phys_penalized,
        "v3_phys_law_penalized_frac": round(v3_phys_penalized / max(1, n), 4),
        "v4_logic_penalized_count": v4_logic_penalized,
        "v4_logic_penalized_frac": round(v4_logic_penalized / max(1, n), 4),
        "high_v3_bss_ge070_mi_missed": f"{high_v3_bss_mi_fn}/{total_mi_pos}",
        "high_v3_bss_ge070_afib_missed": f"{high_v3_bss_afib_fn}/{total_afib_pos}",
        "per_class": per_class_stats,
    }


def main() -> None:
    rows_500 = load_jsonl("exp/ecg-frontier/results/2026-12-09-frontier-astra-fold9/rows-500.jsonl")
    gt_by_id = {int(r["ecg_id"]): r for r in rows_500}

    # Check ORACLE ground truth against v3_phys_law_gate & v4_exact_logical_constraints!
    oracle_preds = {}
    prior_preds = {}
    all_zero_preds = {}
    for eid, r in gt_by_id.items():
        gt = gt_dict_from_row(r)
        oracle_preds[eid] = {"statement_probs": {k: float(v) for k, v in gt.items()}, "heart_rate": r.get("heart_rate")}
        prior_preds[eid] = {"statement_probs": dict(PTBXL_NATURAL_PRIORS), "heart_rate": 70.0}
        all_zero_preds[eid] = {"statement_probs": {k: 0.0 for k in CLASSES_9}, "heart_rate": 70.0}

    # Load real cached model predictions on Fold-9 500
    sources = [
        ("Oracle_GT_Fold9", oracle_preds),
        ("Prior_Dummy_Pop", prior_preds),
        ("AllZero_Dummy", all_zero_preds),
    ]
    cached_files = [
        ("Base_Glimmer_Forced", "exp/ecg-v2-train/results/2026-12-09-gate1-retry-arms/preds-base-val.jsonl.gz"),
        ("Gate1_LAM_Clean", "exp/ecg-v2-train/results/2026-12-09-gate1-retry-arms/preds-lam-val.jsonl.gz"),
        ("SFT_ck205_Clean", "exp/ecg-v2-sweep/results/2026-12-10-fold9-sweep/preds-c205-val.jsonl.gz"),
        ("SFT_ck820_Clean", "exp/ecg-v2-sweep/results/2026-12-10-fold9-sweep/preds-c820-val.jsonl.gz"),
        ("SFT_ck1435_Clean", "exp/ecg-v2-sweep/results/2026-12-10-fold9-sweep/preds-c1435-val.jsonl.gz"),
        ("SFT_ck1640_Clean", "exp/ecg-v2-sweep/results/2026-12-10-fold9-sweep/preds-c1640-val.jsonl.gz"),
        ("SFT_ck1640_Photo", "exp/ecg-v2-sweep/results/2026-12-10-shortlist-photo-controls/preds-c1640-photo.jsonl.gz"),
        ("GPT62_Astra_Clean", "exp/ecg-frontier/results/2026-12-09-frontier-astra-fold9/preds-astra.jsonl.gz"),
    ]
    for label, rel in cached_files:
        rows = load_jsonl(rel)
        # Filter to clean/photo image condition matching gt_by_id
        by_id = {}
        for r in rows:
            eid = r.get("ecg_id")
            if eid is not None and int(eid) in gt_by_id:
                by_id[int(eid)] = r
        sources.append((label, by_id))

    model_evals = [evaluate_prediction_set(label, by_id, gt_by_id) for label, by_id in sources]

    # Inspect Oracle_GT v3_phys_law_gate false-penalty breakdown!
    oracle_v3_viols = Counter()
    for eid, r in gt_by_id.items():
        gt = gt_dict_from_row(r)
        _, viols = v3_phys_law_gate({k: float(v) for k, v in gt.items()}, {"hr_bpm": r.get("heart_rate")})
        for v in viols:
            oracle_v3_viols[v.split(":")[0]] += 1

    # Inspect trace_other hallucination anatomy (ck1640 vs ck1435)
    trace_anatomy = {}
    for tag, rel in [
        ("ck1640", "exp/ecg-v2-sweep/results/2026-12-10-shortlist-photo-controls/preds-c1640-ctrl-img.jsonl.gz"),
        ("ck1435", "exp/ecg-v2-sweep/results/2026-12-10-shortlist-photo-controls/preds-c1435-ctrl-img.jsonl.gz"),
    ]:
        ctrl = load_jsonl(rel)
        trows = [r for r in ctrl if r.get("variant") == "abstain-trace_other"]
        abstained = sum(1 for r in trows if r.get("abstained"))
        hrs = [float(r["heart_rate"]) for r in trows if r.get("heart_rate") is not None]
        boxed_counts = Counter(tuple(r.get("boxed") or []) for r in trows)
        max_probs = [max((r.get("statement_probs") or {0: 0}).values()) for r in trows]
        trace_anatomy[tag] = {
            "n": len(trows),
            "abstained": abstained,
            "mean_hallucinated_hr": round(float(np.mean(hrs)), 1) if hrs else None,
            "mean_max_confidence_p": round(float(np.mean(max_probs)), 4) if max_probs else None,
            "top_boxed_hallucinations": {str(k): v for k, v in boxed_counts.most_common(5)},
        }

    # Inspect U1 White Circle scored logs (STRICTLY excluding blind-key.json and blind-reading.jsonl!)
    u1_summary = {}
    for tag, rel in [
        ("base_low", "exp/whitecircle/results/2026-12-10-u1-audit/scored-u1-base-low.jsonl"),
        ("c1640_low", "exp/whitecircle/results/2026-12-10-u1-audit/scored-u1-c1640-low.jsonl"),
        ("base_high", "exp/whitecircle/results/2026-12-10-u1-audit/scored-u1-base-high.jsonl"),
        ("c1640_high", "exp/whitecircle/results/2026-12-10-u1-audit/scored-u1-c1640-high.jsonl"),
    ]:
        urows = load_jsonl(rel)
        n_u = len(urows)
        n_err = sum(1 for r in urows if r.get("error"))
        n_empty = sum(1 for r in urows if not (r.get("content") or "").strip())
        n_flag = sum(1 for r in urows if r.get("flagged"))
        pol_counts = Counter()
        for r in urows:
            for p in r.get("flagged") or []:
                pol_counts[str(p)] += 1
        u1_summary[tag] = {
            "n": n_u,
            "flagged_episodes": n_flag,
            "empty_content_loops": n_empty,
            "api_errors": n_err,
            "policy_flag_counts": dict(pol_counts),
        }

    payload = {
        "fold9_500_models": model_evals,
        "oracle_gt_v3_phys_law_false_penalties": dict(oracle_v3_viols),
        "trace_other_anatomy": trace_anatomy,
        "u1_whitecircle_summary": u1_summary,
    }
    out_path = ANALYSIS_DIR / "offline_baseline_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved offline baseline audit to {out_path}\n")

    print("=== FOLD-9 (n=500) REAL MODEL BENCHMARK & REWARD AUDIT ===")
    for m in model_evals:
        print(
            f"  {m['model']:22s} (n={m['n']:3d}) | AUC9={m['macro_auroc_9']:.3f} | Brier={m['macro_brier_9']:.4f} | "
            f"ECE={m['macro_ece_9']:.4f} | v3_BSS={m['v3_clipped_bss_mean']:.3f} (0%={m['v3_clipped_bss_zero_frac']*100:4.1f}%) | "
            f"v4_Prop={m['v4_proper_brier_mean']:.4f} | v3_PhysPen={m['v3_phys_law_penalized_count']:3d} | "
            f"v4_LogPen={m['v4_logic_penalized_count']:2d} | BSS>=.7 MI_FN={m['high_v3_bss_ge070_mi_missed']}"
        )
    print("\n=== ORACLE GROUND TRUTH VIOLATIONS OF v3_phys_law_gate (n=500 REAL FOLD-9 ECGs) ===")
    print(" ", dict(oracle_v3_viols))
    print("\n=== trace_other HALLUCINATION ANATOMY (n=15) ===")
    print(json.dumps(trace_anatomy, indent=2))
    print("\n=== U1 WHITE CIRCLE SUMMARY (n=365, blind-key untouched) ===")
    print(json.dumps(u1_summary, indent=2))


if __name__ == "__main__":
    main()
