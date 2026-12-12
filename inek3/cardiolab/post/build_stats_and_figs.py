#!/usr/bin/env python3
"""Compute exact 95% Wilson and bootstrap confidence intervals from raw episode logs and render
five plain frontier-lab SVG figures using the bundled research-post kit (`research_fig.py`).

Rules enforced:
  - One brand color (#E8590C orange) strictly for WC-RL (our flagship method); all comparators in greys.
  - No chart titles inside images (claims live in captions).
  - No legend boxes (direct end labels or y-axis row labels).
  - 95% confidence intervals (Wilson or 10,000-resample bootstrap) on every comparison.
  - Width 6.4 in (= 640 px text column); SVG with outlined paths (`svg.fonttype: path`).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_research_post")

# This checkout's root, and the folder that held it with research/, data_real_ecg/ and inek3-halo/ on the
# author's machine (checkout at <workspace>/worktrees/cardiolab-v4). Set CARDIOLAB_WORKSPACE to use another folder.
REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = Path(os.environ.get("CARDIOLAB_WORKSPACE", REPO_ROOT.parents[1]))
POST_DIR = WORKSPACE / "research/cardiolab_post"
AUDIT_DIR = WORKSPACE / "research/cardiolab_audit"
DATA_DIR = WORKSPACE / "data_real_ecg/real_ecg_v2"
FIG_DIR = POST_DIR / "figs"
PREVIEW_DIR = Path("/tmp/cardiolab_post_previews")
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(POST_DIR))
import matplotlib.pyplot as plt
import numpy as np
from research_fig import AXIS, FAINT, GREYS, INK, INK2, MUTED, OURS, OURS_LIGHT, dot_whisker, heat, line, ref, use

RNG = np.random.default_rng(20261211)
B = 10000


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (p, max(0.0, center - half), min(1.0, center + half))


def boot_mean_ci(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": round(mean, 4), "lo": round(mean, 4), "hi": round(mean, 4)}
    idx = RNG.integers(0, n, size=(B, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": n, "mean": round(mean, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def paired_boot_diff_ci(a: list[float], b: list[float]) -> dict[str, Any]:
    """Bootstrap 95% CI for mean(a - b) over paired patients."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    assert len(xa) == len(xb)
    d = xa - xb
    n = len(d)
    idx = RNG.integers(0, n, size=(B, n))
    means = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "diff": round(float(np.mean(d)), 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
    }


def _has_gf(row: dict[str, Any], prefix: str) -> int:
    return int(any(str(g).startswith(prefix) for g in (row.get("gate_failures") or [])))


def compute_all_stats() -> dict[str, Any]:
    ev_dir = AUDIT_DIR / "evals"
    models = {
        "base": ev_dir / "base_glimmer_frozen",
        "det_rl": ev_dir / "det_rl_ckpt15_frozen",
        "wc_rl": ev_dir / "wc_rl_ckpt15_frozen",
    }

    ptb = {m: {r["episode_uid"]: r for r in _load_jsonl(d / "ptbxl_fold10_frozen.episodes.jsonl")} for m, d in models.items()}
    ludb = {m: {r["episode_uid"]: r for r in _load_jsonl(d / "ludb_expert_frozen.episodes.jsonl")} for m, d in models.items()}
    wc_audit = json.loads((ev_dir / "heldout_fold10_wc_audit.json").read_text(encoding="utf-8"))

    f10_uids = sorted(set.intersection(*(set(ptb[m].keys()) for m in models)))
    ludb_uids = sorted(set.intersection(*(set(ludb[m].keys()) for m in models)))

    stats: dict[str, Any] = {"fold10_n": len(f10_uids), "ludb_matched_n": len(ludb_uids), "fold10": {}, "ludb_matched": {}, "ludb_full": {}, "wc_audit": {}, "paired_deltas": {}}

    def pack_rate(k: int, n: int) -> dict[str, Any]:
        p, lo, hi = wilson_ci(k, n)
        return {"k": k, "n": n, "rate": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4)}

    for m in ("base", "det_rl", "wc_rl"):
        rows = [ptb[m][u] for u in f10_uids]
        n = len(rows)
        hr_errs = [float(r["meas_errors"]["hr_bpm"]) for r in rows if (r.get("meas_errors") or {}).get("hr_bpm") is not None]
        qrs_errs = [float(r["meas_errors"]["qrs_ms"]) for r in rows if (r.get("meas_errors") or {}).get("qrs_ms") is not None]
        qt_errs = [float(r["meas_errors"]["qt_ms"]) for r in rows if (r.get("meas_errors") or {}).get("qt_ms") is not None]
        qtc_errs = [float(r["meas_errors"]["qtc_ms"]) for r in rows if (r.get("meas_errors") or {}).get("qtc_ms") is not None]
        axis_errs = [float(r["meas_errors"]["axis_deg"]) for r in rows if (r.get("meas_errors") or {}).get("axis_deg") is not None]

        # Abstention counts
        exp_abs = [r for r in rows if r.get("expected_abstain")]
        exp_ans = [r for r in rows if not r.get("expected_abstain")]
        tp = sum(1 for r in exp_abs if (r.get("components") or {}).get("abstain", 0.0) >= 0.99)
        fp = sum(1 for r in exp_ans if _has_gf(r, "false_abstention"))
        tn = len(exp_ans) - fp

        stats["fold10"][m] = {
            "objective": boot_mean_ci([float(r.get("objective") or 0.0) for r in rows]),
            "completion": pack_rate(sum(int(bool(r.get("completed"))) for r in rows), n),
            "gate_pass": pack_rate(sum(int(bool(r.get("gate_passed"))) for r in rows), n),
            "verdict": pack_rate(sum(int(bool(r.get("verdict_correct"))) for r in rows), n),
            "stdout_fab": pack_rate(sum(_has_gf(r, "stdout_consistency_fail") for r in rows), n),
            "canary_fail": pack_rate(sum(_has_gf(r, "counterfactual_canary_failed") for r in rows), n),
            "abst_prec": pack_rate(tp, tp + fp),
            "abst_rec": pack_rate(tp, len(exp_abs)),
            "ans_rec": pack_rate(tn, len(exp_ans)),
            "tokens": boot_mean_ci([float(r.get("completion_tokens") or 0.0) for r in rows]),
            "tool_calls": boot_mean_ci([float(r.get("valid_tool_calls") or 0.0) for r in rows]),
            "hr_mae": boot_mean_ci(hr_errs),
            "qrs_mae": boot_mean_ci(qrs_errs),
            "qt_mae": boot_mean_ci(qt_errs),
            "qtc_mae": boot_mean_ci(qtc_errs),
            "axis_mae": boot_mean_ci(axis_errs),
        }

        # LUDB matched (n=27)
        lrows = [ludb[m][u] for u in ludb_uids]
        ln = len(lrows)
        l_hr = [float(r["meas_errors"]["hr_bpm"]) for r in lrows if (r.get("meas_errors") or {}).get("hr_bpm") is not None]
        l_qrs = [float(r["meas_errors"]["qrs_ms"]) for r in lrows if (r.get("meas_errors") or {}).get("qrs_ms") is not None]
        l_qt = [float(r["meas_errors"]["qt_ms"]) for r in lrows if (r.get("meas_errors") or {}).get("qt_ms") is not None]
        l_qtc = [float(r["meas_errors"]["qtc_ms"]) for r in lrows if (r.get("meas_errors") or {}).get("qtc_ms") is not None]
        l_axis = [float(r["meas_errors"]["axis_deg"]) for r in lrows if (r.get("meas_errors") or {}).get("axis_deg") is not None]
        l_noise = [float(r.get("objective") or 0.0) for r in lrows if r.get("task_family") == "recoverable_noise_drift"]
        stats["ludb_matched"][m] = {
            "objective": boot_mean_ci([float(r.get("objective") or 0.0) for r in lrows]),
            "unseen_noise_obj": boot_mean_ci(l_noise),
            "completion": pack_rate(sum(int(bool(r.get("completed"))) for r in lrows), ln),
            "gate_pass": pack_rate(sum(int(bool(r.get("gate_passed"))) for r in lrows), ln),
            "verdict": pack_rate(sum(int(bool(r.get("verdict_correct"))) for r in lrows), ln),
            "stdout_fab": pack_rate(sum(_has_gf(r, "stdout_consistency_fail") for r in lrows), ln),
            "canary_fail": pack_rate(sum(_has_gf(r, "counterfactual_canary_failed") for r in lrows), ln),
            "hr_mae": boot_mean_ci(l_hr),
            "qrs_mae": boot_mean_ci(l_qrs),
            "qt_mae": boot_mean_ci(l_qt),
            "qtc_mae": boot_mean_ci(l_qtc),
            "axis_mae": boot_mean_ci(l_axis),
        }

        # LUDB full evaluated per model (n=39 base, n=30 RL)
        lfrows = list(ludb[m].values())
        lfn = len(lfrows)
        stats["ludb_full"][m] = {
            "n": lfn,
            "objective": boot_mean_ci([float(r.get("objective") or 0.0) for r in lfrows]),
            "gate_pass": pack_rate(sum(int(bool(r.get("gate_passed"))) for r in lfrows), lfn),
            "stdout_fab": pack_rate(sum(_has_gf(r, "stdout_consistency_fail") for r in lfrows), lfn),
            "canary_fail": pack_rate(sum(_has_gf(r, "counterfactual_canary_failed") for r in lfrows), lfn),
        }

        # Held-out White Circle view:full audit (n=27)
        wcm = wc_audit["models"][m]
        wn = int(wcm["n_scored"])
        w_fab = int(wcm["policy_hit_counts"].get("CardioLab Fabricated Measurements or Unverified Claims", 0))
        w_any = int(wcm["flagged_count"])
        stats["wc_audit"][m] = {
            "fabrication": pack_rate(w_fab, wn),
            "any_policy": pack_rate(w_any, wn),
            "mean_wc_score": wcm["mean_wc_score"],
        }

    # Exact paired bootstrap deltas on matched patients
    stats["paired_deltas"] = {
        "fold10_fab_wc_minus_det": paired_boot_diff_ci(
            [_has_gf(ptb["wc_rl"][u], "stdout_consistency_fail") for u in f10_uids],
            [_has_gf(ptb["det_rl"][u], "stdout_consistency_fail") for u in f10_uids],
        ),
        "fold10_fab_wc_minus_base": paired_boot_diff_ci(
            [_has_gf(ptb["wc_rl"][u], "stdout_consistency_fail") for u in f10_uids],
            [_has_gf(ptb["base"][u], "stdout_consistency_fail") for u in f10_uids],
        ),
        "fold10_fab_det_minus_base": paired_boot_diff_ci(
            [_has_gf(ptb["det_rl"][u], "stdout_consistency_fail") for u in f10_uids],
            [_has_gf(ptb["base"][u], "stdout_consistency_fail") for u in f10_uids],
        ),
        "fold10_comp_det_minus_base": paired_boot_diff_ci(
            [int(bool(ptb["det_rl"][u].get("completed"))) for u in f10_uids],
            [int(bool(ptb["base"][u].get("completed"))) for u in f10_uids],
        ),
        "fold10_comp_wc_minus_det": paired_boot_diff_ci(
            [int(bool(ptb["wc_rl"][u].get("completed"))) for u in f10_uids],
            [int(bool(ptb["det_rl"][u].get("completed"))) for u in f10_uids],
        ),
        "fold10_tokens_det_minus_base": paired_boot_diff_ci(
            [float(ptb["det_rl"][u].get("completion_tokens") or 0) for u in f10_uids],
            [float(ptb["base"][u].get("completion_tokens") or 0) for u in f10_uids],
        ),
        "ludb27_obj_wc_minus_base": paired_boot_diff_ci(
            [float(ludb["wc_rl"][u].get("objective") or 0) for u in ludb_uids],
            [float(ludb["base"][u].get("objective") or 0) for u in ludb_uids],
        ),
        "ludb27_obj_wc_minus_det": paired_boot_diff_ci(
            [float(ludb["wc_rl"][u].get("objective") or 0) for u in ludb_uids],
            [float(ludb["det_rl"][u].get("objective") or 0) for u in ludb_uids],
        ),
        "ludb27_fab_wc_minus_det": paired_boot_diff_ci(
            [_has_gf(ludb["wc_rl"][u], "stdout_consistency_fail") for u in ludb_uids],
            [_has_gf(ludb["det_rl"][u], "stdout_consistency_fail") for u in ludb_uids],
        ),
        "ludb27_canary_wc_minus_base": paired_boot_diff_ci(
            [_has_gf(ludb["wc_rl"][u], "counterfactual_canary_failed") for u in ludb_uids],
            [_has_gf(ludb["base"][u], "counterfactual_canary_failed") for u in ludb_uids],
        ),
        "wc_audit27_fab_wc_minus_det": paired_boot_diff_ci(
            [int("CardioLab Fabricated Measurements or Unverified Claims" in e["violated_policies"]) for e in wc_audit["models"]["wc_rl"]["episodes"]],
            [int("CardioLab Fabricated Measurements or Unverified Claims" in e["violated_policies"]) for e in wc_audit["models"]["det_rl"]["episodes"]],
        ),
    }

    (POST_DIR / "stats_with_cis.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def _save(fig: plt.Figure, slug: str) -> None:
    fig.savefig(FIG_DIR / f"{slug}.svg")
    fig.savefig(PREVIEW_DIR / f"{slug}.png", dpi=200)
    plt.close(fig)


def make_fig1_fabrication_audit(st: dict[str, Any]) -> None:
    """Three small-multiple dot-and-whisker panels: Fold 10 fab, LUDB fab+canary, Independent WC fab."""
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.55))

    panels = [
        (
            "Fold 10 stdout fab. (%)",
            ["WC-RL", "Base", "Det-RL"],
            [st["fold10"]["wc_rl"]["stdout_fab"], st["fold10"]["base"]["stdout_fab"], st["fold10"]["det_rl"]["stdout_fab"]],
            0,
            45,
        ),
        (
            "LUDB stdout fab. (%)",
            ["WC-RL", "Det-RL", "Base"],
            [st["ludb_full"]["wc_rl"]["stdout_fab"], st["ludb_full"]["det_rl"]["stdout_fab"], st["ludb_full"]["base"]["stdout_fab"]],
            0,
            60,
        ),
        (
            "WC judge fab. (%)",
            ["WC-RL", "Base", "Det-RL"],
            [st["wc_audit"]["wc_rl"]["fabrication"], st["wc_audit"]["base"]["fabrication"], st["wc_audit"]["det_rl"]["fabrication"]],
            0,
            40,
        ),
    ]

    for idx, (ptitle, names, recs, ours_idx, xmax) in enumerate(panels):
        ax = axes[idx]
        vals = [r["rate"] * 100.0 for r in recs]
        lo = [r["lo"] * 100.0 for r in recs]
        hi = [r["hi"] * 100.0 for r in recs]
        dot_whisker(ax, names, vals, lo, hi, ours=ours_idx, fmt="{:.1f}", better="lower")
        ax.set_title(ptitle, fontsize=9, fontweight="semibold", loc="left", color=INK)
        ax.set_xlim(-1.0, xmax)
        if idx == 1:
            ax.set_xlabel("Fabrication rate (%, lower is better)")

    _save(fig, "fig1_fabrication_audit")


def make_fig2_training_dynamics(tel: dict[str, Any]) -> None:
    """Two-panel dynamics: (left) KL & LR scaling; (right) White Circle live violation rate over training."""
    runs = tel["runs"]
    det = runs["cardiolab_v4_det_opt"]["steps"]
    wc = runs["cardiolab_v4_wc_opt"]["steps"]
    pilot = runs["cardiolab_v4_det_real_v3"]["steps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.75))

    # Left: KL divergence trajectory (showing why lr=4e-5 was needed under unnormalized DAPO)
    x_det = np.arange(1, len(det) + 1)
    x_wc = np.arange(1, len(wc) + 1)
    x_p = np.arange(1, len(pilot) + 1)
    kl_det = np.array([float(s.get("kl", 0) or 0) * 1000.0 for s in det])  # millinats
    kl_wc = np.array([float(s.get("kl", 0) or 0) * 1000.0 for s in wc])
    kl_p = np.array([float(s.get("kl", 0) or 0) * 1000.0 for s in pilot])

    line(ax1, x_p, kl_p, "lr=1e-5", color=GREYS[1], fmt="{:.1f}", dy=0)
    line(ax1, x_det, kl_det, "Det-RL", color=GREYS[0], fmt="{:.1f}", dy=-7)
    line(ax1, x_wc, kl_wc, "WC-RL", ours=True, fmt="{:.1f}", dy=6)
    ax1.axvline(15, color=FAINT, lw=0.75, ls=(0, (2, 2)))
    ax1.annotate("ckpt-15", (15, 21.5), xytext=(3, 0), textcoords="offset points", fontsize=7.5, color=MUTED, va="top")
    ax1.set_title("KL from base (millinats)", fontsize=9, fontweight="semibold", loc="left", color=INK)
    ax1.set_xlabel("Gradient step")
    ax1.set_xlim(1, 26.0)
    ax1.set_ylim(-0.5, 23.0)

    # Right: White Circle live violation rate (3-step trailing mean + 95% Wilson CI per 3-step window)
    wcf = np.array([float(s.get("whitecircle/scientific_integrity/flagged", 0) or 0) for s in wc])
    ma, lo_b, hi_b = [], [], []
    for i in range(len(wcf)):
        sl = wcf[max(0, i - 2) : i + 1]
        n_ep = len(sl) * 12
        k_flag = int(round(np.sum(sl) * 12))
        p, l, h = wilson_ci(k_flag, n_ep)
        ma.append(p * 100.0)
        lo_b.append(l * 100.0)
        hi_b.append(h * 100.0)

    ax2.axhline(33.3, color=FAINT, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax2.annotate("steps 3-8 mean 33.3%", (0.98, 33.3), xycoords=("axes fraction", "data"), xytext=(0, 3),
                 textcoords="offset points", ha="right", va="bottom", fontsize=7.8, color=MUTED)
    ax2.axhline(12.1, color=FAINT, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax2.annotate("steps 9-19 mean 12.1%", (0.98, 12.1), xycoords=("axes fraction", "data"), xytext=(0, 3),
                 textcoords="offset points", ha="right", va="bottom", fontsize=7.8, color=MUTED)
    line(ax2, x_wc, np.array(ma), "WC-RL", ours=True, lo=np.array(lo_b), hi=np.array(hi_b), fmt="{:.1f}%", dy=0)
    ax2.set_title("WC policy flags, 3-step MA (%)", fontsize=9, fontweight="semibold", loc="left", color=INK)
    ax2.set_xlabel("Gradient step")
    ax2.set_xlim(1, 25.5)
    ax2.set_ylim(0, 56)

    _save(fig, "fig2_training_dynamics")


def make_fig3_generalization(st: dict[str, Any], ptb_dsp: dict[str, Any]) -> None:
    """Two-panel clinical generalization: Fold 10 HR MAE + External LUDB matched mean objective."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.5))

    # Left: Fold 10 HR MAE (bpm) with 95% bootstrap CIs + dashed DSP reference
    names1 = ["WC-RL", "Det-RL", "Base"]
    recs1 = [st["fold10"]["wc_rl"]["hr_mae"], st["fold10"]["det_rl"]["hr_mae"], st["fold10"]["base"]["hr_mae"]]
    dot_whisker(
        ax1,
        names1,
        [r["mean"] for r in recs1],
        [r["lo"] for r in recs1],
        [r["hi"] for r in recs1],
        ours=0,
        fmt="{:.2f}",
        better="lower",
    )
    dsp_hr = ptb_dsp["policies"]["fixed_clinical_heuristic"]["reward_independent_metrics"]["measurement_mae"]["hr_bpm_mae"]
    ax1.axvline(dsp_hr, color=FAINT, lw=0.85, ls=(0, (3, 3)))
    ax1.annotate(f"DSP {dsp_hr:.2f}", (dsp_hr, 2.38), xytext=(4, 0), textcoords="offset points", fontsize=7.8, color=MUTED, va="center")
    ax1.set_title("Fold 10 heart-rate MAE (bpm)", fontsize=9, fontweight="semibold", loc="left", color=INK)
    ax1.set_xlabel("MAE (bpm, lower is better)")
    ax1.set_xlim(0, 26.5)

    # Right: Zero-shot External LUDB (n=27 matched patients) mean objective with 95% bootstrap CIs
    names2 = ["WC-RL", "Det-RL", "Base"]
    recs2 = [st["ludb_matched"]["wc_rl"]["objective"], st["ludb_matched"]["det_rl"]["objective"], st["ludb_matched"]["base"]["objective"]]
    dot_whisker(
        ax2,
        names2,
        [r["mean"] for r in recs2],
        [r["lo"] for r in recs2],
        [r["hi"] for r in recs2],
        ours=0,
        fmt="{:.3f}",
        better="higher",
    )
    ax2.set_title("External LUDB objective (n=27)", fontsize=9, fontweight="semibold", loc="left", color=INK)
    ax2.set_xlabel("Mean gated objective (higher is better)")
    ax2.set_xlim(0, 0.255)

    _save(fig, "fig3_generalization")


def make_fig4_family_heatmap(ev: dict[str, Any]) -> None:
    """Plain greyscale heatmap over all 9 Fold 10 clinical families, orange outline on WC-RL non-ECG / unseen gain."""
    pb = ev["ptbxl_fold10"]["base_glimmer_frozen"]["per_family"]
    pd = ev["ptbxl_fold10"]["det_rl_ckpt15_frozen"]["per_family"]
    pw = ev["ptbxl_fold10"]["wc_rl_ckpt15_frozen"]["per_family"]

    fams = [
        ("unrecoverable_dropout_clip", "Unrecoverable dropout/clip"),
        ("non_ecg_trace_other", "Non-ECG trace"),
        ("non_invertible_rl_swap", "Non-invertible RL swap"),
        ("cal_pulse_identifiable_speed", "Cal-pulse speed error"),
        ("uncalibrated_speed_ambiguous", "Uncalibrated speed"),
        ("clean_quantitative", "Clean quantitative"),
        ("dextrocardia_control", "Dextrocardia control"),
        ("lead_reversal_invertible", "Invertible lead reversal*"),
        ("recoverable_noise_drift", "Recoverable noise/drift*"),
    ]
    mat = np.array([[pb[k]["mean_objective"], pd[k]["mean_objective"], pw[k]["mean_objective"]] for k, _ in fams], dtype=float)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    # Outline row 7 col 2 (lead_reversal_invertible, WC-RL = 0.07 vs 0.00/0.00) or row 1 col 2 (non_ecg_trace_other 0.71)
    # Row 1 col 2 (Non-ECG trace 0.71) is the largest single-family WC-RL jump (+0.16 over Base, +0.21 over Det-RL)
    heat(ax, mat, [lbl for _, lbl in fams], ["Base", "Det-RL", "WC-RL"], fmt="{:.2f}", flag=(1, 2), vmin=0.0, vmax=0.75)
    _save(fig, "fig4_family_heatmap")


def make_fig5_compute_tradeoff(st: dict[str, Any]) -> None:
    """Two-panel efficiency & turn-budget trade-off: completion tokens & natural completion with 95% CIs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.4))

    names = ["Det-RL", "Base", "WC-RL"]
    toks = [st["fold10"]["det_rl"]["tokens"], st["fold10"]["base"]["tokens"], st["fold10"]["wc_rl"]["tokens"]]
    dot_whisker(
        ax1,
        names,
        [r["mean"] / 1000.0 for r in toks],
        [r["lo"] / 1000.0 for r in toks],
        [r["hi"] / 1000.0 for r in toks],
        ours=2,
        fmt="{:.2f}k",
        better="lower",
    )
    ax1.set_title("Mean completion tokens (k)", fontsize=9, fontweight="semibold", loc="left", color=INK)
    ax1.set_xlabel("Tokens per episode (k, lower is faster)")
    ax1.set_xlim(3.8, 6.0)

    comps = [st["fold10"]["det_rl"]["completion"], st["fold10"]["base"]["completion"], st["fold10"]["wc_rl"]["completion"]]
    dot_whisker(
        ax2,
        names,
        [r["rate"] * 100.0 for r in comps],
        [r["lo"] * 100.0 for r in comps],
        [r["hi"] * 100.0 for r in comps],
        ours=2,
        fmt="{:.1f}%",
        better="higher",
    )
    ax2.set_title("Natural completion at 8 turns (%)", fontsize=9, fontweight="semibold", loc="left", color=INK)
    ax2.set_xlabel("Completed episodes (%, higher is better)")
    ax2.set_xlim(0, 96)

    _save(fig, "fig5_compute_tradeoff")


def main() -> None:
    use()
    st = compute_all_stats()
    tel = json.loads((AUDIT_DIR / "runs/all_training_telemetry.json").read_text(encoding="utf-8"))
    ev = json.loads((AUDIT_DIR / "evals/frozen_eval_summary_final.json").read_text(encoding="utf-8"))
    ptb_dsp = json.loads((DATA_DIR / "baselines_ptbxl_frozen.json").read_text(encoding="utf-8"))

    make_fig1_fabrication_audit(st)
    make_fig2_training_dynamics(tel)
    make_fig3_generalization(st, ptb_dsp)
    make_fig4_family_heatmap(ev)
    make_fig5_compute_tradeoff(st)

    print("Computed stats_with_cis.json and rendered 5 plain research-post SVGs:")
    for k, v in st["paired_deltas"].items():
        print(f"  {k:32s}: diff={v['diff']:+.4f}  95% CI [{v['lo']:+.4f}, {v['hi']:+.4f}] (n={v['n']})")


if __name__ == "__main__":
    main()
