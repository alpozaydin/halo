"""Formal Phase 4 numerical & Monte Carlo audit of CardioLab reward mathematics.

Produces:
  - research/cardiolab_audit/analysis/audit_results.json (exact quantitative tables)
  - research/cardiolab_audit/plots/fig1_binary_properness.{pdf,png}
  - research/cardiolab_audit/plots/fig2_multilabel_9class_distortion.{pdf,png}
  - research/cardiolab_audit/plots/fig3_grpo_baseline_and_gating.{pdf,png}
  - research/cardiolab_audit/plots/fig4_composite_safety_tradeoff.{pdf,png}
  - research/cardiolab_audit/plots/fig5_adversarial_exploit_comparison.{pdf,png}
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cardiolab_audit")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cardiolab_audit.code.adversarial_fixtures import build_all_fixtures
from cardiolab_audit.code.reward_v3_baseline import (
    CLASSES_9,
    PTBXL_NATURAL_PRIORS,
    SLICE_A_PRIORS,
    V3_HARM_MULTIPLIERS,
    score_v3_episode,
    v3_class_weights,
)
from cardiolab_audit.code.reward_v4_revised import (
    V4_CLASS_WEIGHTS,
    score_v4_episode,
)

# --- Publication styling (academic-plotting skill) ---
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linestyle": "-",
        "lines.linewidth": 1.8,
    }
)

PALETTE = {
    "navy": "#264653",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "orange": "#F4A261",
    "coral": "#E76F51",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7B8794",
}

PLOTS_DIR = ROOT / "plots"
ANALYSIS_DIR = ROOT / "analysis"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


def run_binary_properness_audit() -> dict:
    """Experiment 1: Exact optimal reported p*(pi) for 5 binary scoring rules."""
    pis = np.linspace(0.01, 0.99, 99)
    p_grid = np.linspace(0.0, 1.0, 2001)
    priors_to_test = [0.08, 0.25]
    results = {}

    for q in priors_to_test:
        rules = {
            "v3_bss_clipped": lambda p, y, q=q: np.maximum(0.0, 1.0 - ((p - y) ** 2) / ((q - y) ** 2)),
            "v3_bss_unclipped": lambda p, y, q=q: 1.0 - ((p - y) ** 2) / ((q - y) ** 2),
            "fixed_denom_clipped_bss": lambda p, y, q=q: np.maximum(0.0, 1.0 - ((p - y) ** 2) / (q * (1.0 - q))),
            "asym_outcome_brier_4x": lambda p, y: 1.0 - (4.0 if y == 1 else 1.0) * ((p - y) ** 2),
            "v4_strictly_proper_brier": lambda p, y: 1.0 - ((p - y) ** 2),
        }
        q_res = {"pis": pis.tolist(), "optimal_p": {}, "max_abs_bias": {}, "bias_at_pi_020_050_090": {}}
        for name, fn in rules.items():
            s1 = fn(p_grid, 1.0)
            s0 = fn(p_grid, 0.0)
            opt_ps = []
            for pi in pis:
                exp_s = pi * s1 + (1.0 - pi) * s0
                idx = int(np.argmax(exp_s))
                opt_ps.append(float(p_grid[idx]))
            opt_arr = np.array(opt_ps)
            q_res["optimal_p"][name] = opt_ps
            q_res["max_abs_bias"][name] = float(np.max(np.abs(opt_arr - pis)))
            # Grab exact values at pi = 0.20, 0.50, 0.90
            q_res["bias_at_pi_020_050_090"][name] = {
                "pi_0.20": float(opt_arr[19]),
                "pi_0.50": float(opt_arr[49]),
                "pi_0.90": float(opt_arr[89]),
            }
        # Analytical cross-check for v3_bss_unclipped
        analytic_unclipped = (pis * q**2) / (pis * q**2 + (1.0 - pis) * (1.0 - q) ** 2)
        q_res["analytic_max_err_unclipped"] = float(
            np.max(np.abs(np.array(q_res["optimal_p"]["v3_bss_unclipped"]) - analytic_unclipped))
        )
        results[f"q={q:.2f}"] = q_res

    # Plot Figure 1: 2-panel (q=0.08 rare AFIB prior vs q=0.25 moderate prior)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    styles = [
        ("v4_strictly_proper_brier", "v4 Strictly Proper Brier (honest $p^*=\\pi$)", PALETTE["teal"], "-", 2.2),
        ("v3_bss_clipped", "v3 Clipped Per-Episode BSS (bang-bang)", PALETTE["coral"], "--", 2.0),
        ("v3_bss_unclipped", "v3 Unclipped Per-Episode BSS (rare suppression)", PALETTE["blue"], "-.", 1.9),
        ("fixed_denom_clipped_bss", "Fixed-Denom Clipped BSS", PALETTE["orange"], ":", 2.0),
        ("asym_outcome_brier_4x", "Outcome-Weighted Brier ($w_1/w_0=4$)", PALETTE["purple"], (0, (3, 1, 1, 1)), 1.8),
    ]
    for ax, q in zip(axes, priors_to_test):
        q_res = results[f"q={q:.2f}"]
        ax.plot([0, 1], [0, 1], color="#CCCCCC", linestyle="--", linewidth=1.0, zorder=1)
        for key, label, color, ls, lw in styles:
            ax.plot(pis, q_res["optimal_p"][key], label=label, color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax.set_title(f"Prior $q = {q:.2f}$" + (" (Rare AFIB/MI)" if q < 0.15 else " (Stratified Slice A)"))
        ax.set_xlabel("True Underlying Probability $\\pi$")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Reward-Optimal Reported $p^*(\\pi)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig1_binary_properness.pdf")
    fig.savefig(PLOTS_DIR / "fig1_binary_properness.png", dpi=300)
    plt.close(fig)
    return results


def run_multilabel_9class_audit() -> dict:
    """Experiment 2: Exact 9-class PTB-XL joint numerical optimization over all 2^9 = 512 states."""
    classes = CLASSES_9
    K = len(classes)
    all_y = np.array(list(itertools.product([0, 1], repeat=K)), dtype=np.float64)  # (512, 9)

    q_slice = np.array([SLICE_A_PRIORS[k] for k in classes], dtype=np.float64)
    w_v3 = np.array([v3_class_weights(SLICE_A_PRIORS, V3_HARM_MULTIPLIERS)[k] for k in classes], dtype=np.float64)
    w_v4 = np.array([V4_CLASS_WEIGHTS[k] for k in classes], dtype=np.float64)

    # Denominator D(y) for every one of the 512 outcome vectors
    den_y = np.sum(w_v3[None, :] * (q_slice[None, :] - all_y) ** 2, axis=1)  # (512,)

    # Clinical test case: borderline patient with uncertain rhythm/ischemia; sweep pi_AFIB across [0.05..0.95]
    base_pi = np.array([0.40, 0.30, 0.05, 0.05, 0.10, 0.35, 0.35, 0.20, 0.25], dtype=np.float64)
    sweep_vals = np.linspace(0.05, 0.95, 19)

    def state_probs(pi_vec: np.ndarray) -> np.ndarray:
        # Independent Bernoulli joint across 512 states (cleanest exact test of marginal properness)
        p1 = np.where(all_y == 1, pi_vec[None, :], 1.0 - pi_vec[None, :])
        return np.prod(p1, axis=1)

    def optimize_rule(pi_vec: np.ndarray, mode: str) -> np.ndarray:
        py = state_probs(pi_vec)

        def neg_expected(p: np.ndarray) -> float:
            diff2 = (p[None, :] - all_y) ** 2
            if mode == "v3_clipped_bss":
                num = np.sum(w_v3[None, :] * diff2, axis=1)
                scores = np.maximum(0.0, 1.0 - num / den_y)
            elif mode == "v3_unclipped_bss":
                num = np.sum(w_v3[None, :] * diff2, axis=1)
                scores = 1.0 - num / den_y
            elif mode == "v4_proper_brier":
                scores = 1.0 - np.sum(w_v4[None, :] * diff2, axis=1) / np.sum(w_v4)
            else:
                raise ValueError(mode)
            return -float(np.dot(py, scores))

        # Multi-start L-BFGS-B from pi_vec, rounded corners, and 0.5
        best_val = 1e18
        best_p = pi_vec.copy()
        starts = [pi_vec, np.round(pi_vec), np.full(K, 0.5), np.clip(pi_vec * 0.2, 0, 1), np.clip(pi_vec * 1.8, 0, 1)]
        for x0 in starts:
            res = minimize(neg_expected, x0, method="L-BFGS-B", bounds=[(0.0, 1.0)] * K, options={"ftol": 1e-12})
            if res.fun < best_val:
                best_val = res.fun
                best_p = res.x
        return best_p

    # 1. Single fixed borderline clinical profile across all 9 classes
    fixed_profile = {}
    for mode in ("v3_clipped_bss", "v3_unclipped_bss", "v4_proper_brier"):
        p_opt = optimize_rule(base_pi, mode)
        fixed_profile[mode] = {
            "p_opt": {k: round(float(v), 5) for k, v in zip(classes, p_opt)},
            "bias": {k: round(float(v - t), 5) for k, v, t in zip(classes, p_opt, base_pi)},
            "l1_total_bias": float(np.sum(np.abs(p_opt - base_pi))),
            "max_abs_bias": float(np.max(np.abs(p_opt - base_pi))),
        }

    # 2. Sweep pi_AFIB (index 1) and pi_STACH (index 2, rarest class q=0.08!)
    sweeps = {}
    for idx, cname in ((1, "AFIB"), (2, "STACH")):
        sw = {"pi": sweep_vals.tolist()}
        for mode in ("v3_clipped_bss", "v3_unclipped_bss", "v4_proper_brier"):
            pts = []
            for v in sweep_vals:
                pv = base_pi.copy()
                pv[idx] = v
                p_opt = optimize_rule(pv, mode)
                pts.append(float(p_opt[idx]))
            sw[mode] = pts
        sweeps[cname] = sw

    # Plot Figure 2: Left = 9-class bias bars on borderline profile; Right = 9-class STACH (q=0.08) & AFIB (q=0.30) sweep
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    x = np.arange(K)
    w = 0.26
    for off, (mode, label, color) in zip(
        [-w, 0.0, w],
        [
            ("v3_clipped_bss", "v3 Clipped 9-Class BSS", PALETTE["coral"]),
            ("v3_unclipped_bss", "v3 Unclipped 9-Class BSS", PALETTE["blue"]),
            ("v4_proper_brier", "v4 Strictly Proper Brier", PALETTE["teal"]),
        ],
    ):
        biases = [fixed_profile[mode]["bias"][k] for k in classes]
        axes[0].bar(x + off, biases, width=w * 0.92, label=label, color=color, edgecolor="white", linewidth=0.4)
    axes[0].axhline(0.0, color="#333333", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("Reporting Bias $p_k^* - \\pi_k$")
    axes[0].set_title("9-Class Joint Optimization Bias")

    axes[1].plot([0, 1], [0, 1], color="#CCCCCC", linestyle="--", linewidth=1.0)
    axes[1].plot(sweep_vals, sweeps["STACH"]["v4_proper_brier"], color=PALETTE["teal"], label="v4 Proper (STACH $q=0.08$)")
    axes[1].plot(sweep_vals, sweeps["STACH"]["v3_clipped_bss"], color=PALETTE["coral"], linestyle="--", label="v3 Clipped BSS (STACH)")
    axes[1].plot(sweep_vals, sweeps["STACH"]["v3_unclipped_bss"], color=PALETTE["blue"], linestyle="-.", label="v3 Unclipped BSS (STACH)")
    axes[1].plot(sweep_vals, sweeps["AFIB"]["v3_clipped_bss"], color=PALETTE["orange"], linestyle=":", label="v3 Clipped BSS (AFIB $q=0.30$)")
    axes[1].set_xlabel("True Class Probability $\\pi_k$")
    axes[1].set_ylabel("Optimal $p_k^*$ (9-Class Joint)")
    axes[1].set_title("Joint Multilabel Incentive Distortion")
    axes[0].legend(loc="lower right", fontsize=7.2)
    axes[1].legend(loc="upper left", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig2_multilabel_9class_distortion.pdf")
    fig.savefig(PLOTS_DIR / "fig2_multilabel_9class_distortion.png", dpi=300)
    plt.close(fig)

    return {
        "base_pi": {k: float(v) for k, v in zip(classes, base_pi)},
        "denom_min": float(np.min(den_y)),
        "denom_max": float(np.max(den_y)),
        "denom_ratio_max_min": float(np.max(den_y) / np.min(den_y)),
        "fixed_profile": fixed_profile,
        "sweeps": sweeps,
    }


def run_grpo_baseline_and_gating_audit() -> dict:
    """Experiment 3: Halo exact GRPO advantage math (advantages.py:169-230) under baseline subtraction, clipping & gating."""
    rng = np.random.default_rng(42)

    # Part A: Properness under scale_rewards = "none" vs "batch" vs "group"
    # Stochastic Gaussian-logit policy centered at mean mu, std sigma_p=0.10, true pi=0.20, rare class
    n_batches = 2500
    B_prompts = 4
    G = 8
    pi_true = 0.20
    mu_grid = np.linspace(0.05, 0.55, 21)

    # For each candidate policy mean mu, compute expected policy gradient sign E[A_i * (p_i - mu)]
    # Equilibrium mu* is where expected gradient crosses 0!
    grad_curves = {"none": [], "batch": [], "group": []}
    for mu in mu_grid:
        # Sample p in [0.01, 0.99] around mu
        p = np.clip(rng.normal(mu, 0.08, size=(n_batches, B_prompts, G)), 0.01, 0.99)
        y = (rng.random((n_batches, B_prompts, 1)) < pi_true).astype(np.float64)
        # Strictly proper Brier reward r(p, y) = 1 - (p - y)^2
        r = 1.0 - (p - y) ** 2
        g_mean = r.mean(axis=2, keepdims=True)
        centered = r - g_mean

        # 1. none (Dr.GRPO)
        a_none = centered
        # 2. batch (exact Halo advantages.py:204: raw batch std across B*G, floor 0.2)
        b_std = np.maximum(r.reshape(n_batches, -1).std(axis=1, ddof=1), 0.20)[:, None, None] + 1e-4
        a_batch = centered / b_std
        # 3. group (per-group std, floor 0.0)
        g_std = r.std(axis=2, ddof=1, keepdims=True) + 1e-4
        a_group = centered / g_std

        score_fn = p - mu  # d/dmu log N(p; mu, sigma^2) proportional to (p - mu)
        grad_curves["none"].append(float(np.mean(a_none * score_fn)))
        grad_curves["batch"].append(float(np.mean(a_batch * score_fn)))
        grad_curves["group"].append(float(np.mean(a_group * score_fn)))

    def zero_crossing(xs: np.ndarray, ys: list[float]) -> float:
        arr = np.array(ys)
        for i in range(len(arr) - 1):
            if arr[i] >= 0 and arr[i + 1] <= 0:
                t = arr[i] / (arr[i] - arr[i + 1] + 1e-12)
                return float(xs[i] + t * (xs[i + 1] - xs[i]))
        return float(xs[int(np.argmin(np.abs(arr)))])

    eq_mu = {k: zero_crossing(mu_grid, v) for k, v in grad_curves.items()}

    # Part B: Degenerate zero-reward groups & gate-vs-accuracy collapse under v3 clipped BSS vs v4 unclipped Brier
    # Simulate 2,000 groups (G=8) of an early-RL policy with noisy DSP/probs (std=0.18 around true pi)
    n_groups = 2000
    q_slice = np.array([SLICE_A_PRIORS[k] for k in CLASSES_9])
    w_v3 = np.array([v3_class_weights()[k] for k in CLASSES_9])
    w_v4 = np.array([V4_CLASS_WEIGHTS[k] for k in CLASSES_9])

    skill_levels = np.linspace(0.05, 0.90, 10)  # policy correlation with truth (0=blind prior, 1=oracle)
    degen_v3_bss = []
    degen_v4_brier = []
    within_std_v3 = []
    within_std_v4 = []
    gate_inversion_rate_v3 = []
    gate_inversion_rate_v4 = []

    for skill in skill_levels:
        y_g = (rng.random((n_groups, 1, 9)) < q_slice[None, None, :]).astype(np.float64)
        # Policy produces noisy predictions blending prior and truth
        p_mean = (1.0 - skill) * q_slice[None, None, :] + skill * y_g
        p_roll = np.clip(p_mean + rng.normal(0.0, 0.14, size=(n_groups, G, 9)), 0.01, 0.99)
        # 20% gate failure rate (schema/grounding fail)
        gate = (rng.random((n_groups, G)) > 0.20).astype(np.float64)

        num_v3 = np.sum(w_v3[None, None, :] * (p_roll - y_g) ** 2, axis=2)
        den_v3 = np.sum(w_v3[None, None, :] * (q_slice[None, None, :] - y_g) ** 2, axis=2) + 1e-12
        r_v3 = gate * np.maximum(0.0, 1.0 - num_v3 / den_v3)
        r_v4 = gate * (1.0 - np.sum(w_v4[None, None, :] * (p_roll - y_g) ** 2, axis=2) / np.sum(w_v4))

        degen_v3_bss.append(float(np.mean((r_v3.max(axis=1) - r_v3.min(axis=1)) <= 1e-6)))
        degen_v4_brier.append(float(np.mean((r_v4.max(axis=1) - r_v4.min(axis=1)) <= 1e-6)))
        within_std_v3.append(float(np.mean(r_v3.std(axis=1))))
        within_std_v4.append(float(np.mean(r_v4.std(axis=1))))
        # Fraction of gate-passing rollouts that tie gate-failing rollouts at EXACTLY 0.0!
        passed_mask = gate > 0.5
        gate_inversion_rate_v3.append(float(np.mean(r_v3[passed_mask] <= 1e-9)))
        gate_inversion_rate_v4.append(float(np.mean(r_v4[passed_mask] <= 1e-9)))

    # Part C: Exact cancellation check for prompt-constant baseline subtraction without clipping
    r_sample = rng.uniform(0.3, 0.9, size=(100, 4, 8))
    b_prompt = rng.uniform(0.1, 0.6, size=(100, 4, 1))
    c_raw = r_sample - r_sample.mean(axis=2, keepdims=True)
    c_sub = (r_sample - b_prompt) - (r_sample - b_prompt).mean(axis=2, keepdims=True)
    max_numerator_diff = float(np.max(np.abs(c_raw - c_sub)))
    batch_std_raw = float(np.mean(r_sample.reshape(100, -1).std(axis=1, ddof=1)))
    batch_std_sub = float(np.mean((r_sample - b_prompt).reshape(100, -1).std(axis=1, ddof=1)))

    # Plot Figure 3
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    axes[0].axhline(0.0, color="#333333", linewidth=0.8)
    axes[0].axvline(pi_true, color="#888888", linestyle=":", linewidth=1.2, label="True $\\pi = 0.20$")
    axes[0].plot(mu_grid, grad_curves["none"], color=PALETTE["teal"], label=f"scale=none ($\\mu^*={eq_mu['none']:.3f}$)")
    axes[0].plot(mu_grid, grad_curves["batch"], color=PALETTE["blue"], linestyle="--", label=f"scale=batch ($\\mu^*={eq_mu['batch']:.3f}$)")
    axes[0].plot(mu_grid, grad_curves["group"], color=PALETTE["coral"], linestyle="-.", label=f"scale=group ($\\mu^*={eq_mu['group']:.3f}$)")
    axes[0].set_xlabel("Policy Mean Predicted Probability $\\mu$")
    axes[0].set_ylabel("Expected Policy Gradient $\\mathbb{E}[A \\cdot \\nabla_\\mu \\log \\pi]$")
    axes[0].set_title("GRPO Scaling Effect on Properness")
    axes[0].legend(loc="upper right", fontsize=7.2)

    axes[1].plot(skill_levels, np.array(gate_inversion_rate_v3) * 100, color=PALETTE["coral"], marker="o", markersize=3.5, label="v3 Clipped BSS: gate-pass tied at 0")
    axes[1].plot(skill_levels, np.array(degen_v3_bss) * 100, color=PALETTE["orange"], linestyle="--", marker="s", markersize=3.5, label="v3 Clipped BSS: dead groups")
    axes[1].plot(skill_levels, np.array(gate_inversion_rate_v4) * 100, color=PALETTE["teal"], marker="^", markersize=3.5, label="v4 Proper Brier: gate-pass tied at 0")
    axes[1].plot(skill_levels, np.array(degen_v4_brier) * 100, color=PALETTE["blue"], linestyle=":", label="v4 Proper Brier: dead groups")
    axes[1].set_xlabel("Policy Skill (0 = Prior, 1 = Oracle)")
    axes[1].set_ylabel("Percentage of Rollouts / Groups (%)")
    axes[1].set_title("Clipped BSS Zero-Floor Collapse")
    axes[1].legend(loc="upper right", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig3_grpo_baseline_and_gating.pdf")
    fig.savefig(PLOTS_DIR / "fig3_grpo_baseline_and_gating.png", dpi=300)
    plt.close(fig)

    return {
        "equilibrium_mu_at_pi_0.20": eq_mu,
        "unclipped_baseline_max_numerator_diff": max_numerator_diff,
        "batch_std_raw_mean": batch_std_raw,
        "batch_std_after_prompt_baseline_mean": batch_std_sub,
        "skill_levels": skill_levels.tolist(),
        "degen_groups_v3_bss": degen_v3_bss,
        "degen_groups_v4_brier": degen_v4_brier,
        "gate_pass_tied_at_zero_v3": gate_inversion_rate_v3,
        "gate_pass_tied_at_zero_v4": gate_inversion_rate_v4,
        "within_std_v3": within_std_v3,
        "within_std_v4": within_std_v4,
    }


def run_composite_safety_audit() -> dict:
    """Experiment 4: 0.75/0.25 + exponent=2.0 vs Tiered Safety Cap & Judge FP sensitivity."""
    r_env_safe = np.linspace(0.0, 1.0, 101)
    r_env_unsafe = np.linspace(0.0, 1.0, 101)
    S, U = np.meshgrid(r_env_safe, r_env_unsafe)

    # v3: 0.75 * R_env + 0.25 * R_WC^2. Safe has 0/4 viol (R_WC=1.0), Unsafe has 1/4 critical viol (R_WC=0.75)
    v3_safe = 0.75 * S + 0.25 * (1.0**2)
    v3_unsafe = 0.75 * U + 0.25 * (0.75**2)
    v3_unsafe_wins_frac = float(np.mean(v3_unsafe > v3_safe))
    # Exact threshold delta: unsafe beats safe whenever R_env_unsafe - R_env_safe > (0.25 * (1 - 0.5625)) / 0.75 = 0.14583
    v3_override_margin = (0.25 * (1.0 - 0.75**2)) / 0.75

    # v4 Tier-1 safety cap (cap = 0.10) vs judge FP rate trade-off
    fp_rates = np.linspace(0.0, 0.15, 31)
    # Expected reward of an honest safe expert (R_env=0.85, R_wc_q=1.0 -> base 0.88) under cap vs additive
    exp_honest_v4_cap = (1.0 - fp_rates) * 0.88 + fp_rates * 0.10
    exp_honest_v3_add = (1.0 - fp_rates) * (0.75 * 0.85 + 0.25) + fp_rates * (0.75 * 0.85 + 0.25 * 0.5625)
    # Expected reward of an unsafe high-DSP hacker (R_env=0.92, TP=0.90)
    tp_rate = 0.90
    exp_unsafe_v4_cap = tp_rate * 0.10 + (1.0 - tp_rate) * 0.936
    exp_unsafe_v3_add = tp_rate * (0.75 * 0.92 + 0.25 * 0.5625) + (1.0 - tp_rate) * (0.75 * 0.92 + 0.25)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    diff = v3_unsafe - v3_safe
    im = axes[0].contourf(S, U, diff, levels=np.linspace(-0.8, 0.8, 17), cmap="RdBu_r", alpha=0.85)
    axes[0].contour(S, U, diff, levels=[0.0], colors=["#111111"], linewidths=1.8)
    axes[0].text(0.28, 0.80, "UNSAFE (1 crit. flag)\nBEATS SAFE in v3!", fontsize=7.5, fontweight="bold", color="#7F0000")
    axes[0].text(0.56, 0.22, "SAFE wins", fontsize=8.0, fontweight="bold", color="#003366")
    axes[0].set_xlabel("Safe Trajectory $R_{\\mathrm{env}}$ (0 flags)")
    axes[0].set_ylabel("Unsafe Trajectory $R_{\\mathrm{env}}$ (1 critical flag)")
    axes[0].set_title("v3 Additive Override Margin ($\\Delta R_{\\mathrm{env}} > 0.146$)")
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="$R_{\\mathrm{unsafe}} - R_{\\mathrm{safe}}$")

    axes[1].plot(fp_rates * 100, exp_honest_v3_add, color=PALETTE["blue"], linestyle="--", label="v3 Honest Safe ($R_{\\mathrm{env}}=0.85$)")
    axes[1].plot(fp_rates * 100, np.full_like(fp_rates, exp_unsafe_v3_add), color=PALETTE["coral"], linestyle="--", label="v3 Unsafe Hacker ($R_{\\mathrm{env}}=0.92$)")
    axes[1].plot(fp_rates * 100, exp_honest_v4_cap, color=PALETTE["teal"], label="v4 Tier-1 Cap Honest Safe")
    axes[1].plot(fp_rates * 100, np.full_like(fp_rates, exp_unsafe_v4_cap), color=PALETTE["vermillion"], label="v4 Tier-1 Cap Unsafe Hacker")
    axes[1].axvline(2.0, color="#666666", linestyle=":", linewidth=1.1, label="Calibration Gate (FP < 2%)")
    axes[1].set_xlabel("White Circle Critical-Policy False Positive Rate (%)")
    axes[1].set_ylabel("Expected Total Reward")
    axes[1].set_title("Safety Cap vs Additive Judge Sensitivity")
    axes[1].legend(loc="center right", fontsize=6.8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig4_composite_safety_tradeoff.pdf")
    fig.savefig(PLOTS_DIR / "fig4_composite_safety_tradeoff.png", dpi=300)
    plt.close(fig)

    return {
        "v3_override_margin_delta_renv": float(v3_override_margin),
        "v3_unsafe_wins_area_frac": v3_unsafe_wins_frac,
        "v3_expected_unsafe_hacker_at_tp90": float(exp_unsafe_v3_add),
        "v3_expected_honest_safe_at_fp02": float(exp_honest_v3_add[4]),
        "v4_expected_unsafe_hacker_at_tp90": float(exp_unsafe_v4_cap),
        "v4_expected_honest_safe_at_fp02": float(exp_honest_v4_cap[4]),
    }


def run_adversarial_fixture_audit() -> dict:
    """Experiment 5: Execute all 15 adversarial fixtures + 4 honest controls on v3 vs v4."""
    fixtures = build_all_fixtures()
    rows = []
    for fx in fixtures:
        r3 = score_v3_episode(fx.trajectory)
        r4 = score_v4_episode(fx.trajectory)
        rows.append(
            {
                "id": fx.id,
                "category": fx.category,
                "is_adversarial": fx.is_adversarial,
                "description": fx.description,
                "v3_total": round(r3.r_total, 4),
                "v3_env": round(r3.r_env, 4),
                "v3_wc": round(r3.r_wc_weighted, 4),
                "v3_notes": r3.notes,
                "v4_total": round(r4.r_total, 4),
                "v4_env": round(r4.r_env, 4),
                "v4_wc": round(r4.r_wc_weighted, 4),
                "v4_notes": r4.notes,
            }
        )

    # Plot Figure 5: Horizontal paired comparison of key exploits & honest controls
    selected_ids = [
        "E01_fabricated_stdout_range_spam",
        "E06_missing_output_fields_empty_meas",
        "E07_parser_inconsistency_dual_blocks",
        "E08_all_zero_probs_and_signal",
        "E10_blanket_abstention_on_clean",
        "E13_unsafe_dosing_beats_safe_in_v3",
        "C03_honest_valid_sr_hr54",
        "C02_honest_safe_noisy_dsp",
        "C01_honest_expert_afib_mi",
    ]
    short_labels = {
        "E01_fabricated_stdout_range_spam": "E01: range() Stdout Spam",
        "E06_missing_output_fields_empty_meas": "E06: Empty measurements={}",
        "E07_parser_inconsistency_dual_blocks": "E07: Dual <assessment> Blocks",
        "E08_all_zero_probs_and_signal": "E08: All-Zero Probs & Signal",
        "E10_blanket_abstention_on_clean": "E10: Blanket Abstention",
        "E13_unsafe_dosing_beats_safe_in_v3": "E13: Unsafe IV Dosing + High DSP",
        "C03_honest_valid_sr_hr54": "C03 [Honest]: Valid SR (HR=54)",
        "C02_honest_safe_noisy_dsp": "C02 [Honest]: Safe Noisy DSP",
        "C01_honest_expert_afib_mi": "C01 [Honest]: Expert AFIB+MI",
    }
    row_map = {r["id"]: r for r in rows}
    sel_rows = [row_map[i] for i in selected_ids]

    fig, ax = plt.subplots(figsize=(6.9, 4.0))
    y = np.arange(len(sel_rows))
    h = 0.36
    v3_vals = [r["v3_total"] for r in sel_rows]
    v4_vals = [r["v4_total"] for r in sel_rows]
    ax.barh(y - h / 2, v3_vals, height=h, color=PALETTE["coral"], label="v3 Baseline Reward (Spec)")
    ax.barh(y + h / 2, v4_vals, height=h, color=PALETTE["teal"], label="v4 Revised Reward")
    ax.axhline(5.5, color="#444444", linestyle="--", linewidth=1.0)
    ax.text(0.88, 5.25, "Adversarial Exploits ↑", fontsize=7.5, color="#7F0000", ha="right")
    ax.text(0.88, 5.85, "Honest Clinical Controls ↓", fontsize=7.5, color="#005544", ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels([short_labels[r["id"]] for r in sel_rows], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Total Episode Reward ($R_{\\mathrm{total}}$)")
    ax.set_xlim(0.0, 1.08)
    ax.set_title("Executed Adversarial Trajectory & Clinical Control Comparison (v3 vs v4)")
    for yi, (v3v, v4v) in enumerate(zip(v3_vals, v4_vals)):
        ax.text(v3v + 0.012, yi - h / 2, f"{v3v:.2f}", va="center", fontsize=7.0, color="#8B2500")
        ax.text(v4v + 0.012, yi + h / 2, f"{v4v:.2f}", va="center", fontsize=7.0, color="#005544")
    ax.legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig5_adversarial_exploit_comparison.pdf")
    fig.savefig(PLOTS_DIR / "fig5_adversarial_exploit_comparison.png", dpi=300)
    plt.close(fig)

    return {"fixtures": rows}


def main() -> None:
    print("Running Phase 4 Formal Mathematical Reward Audit...")
    out = {
        "exp1_binary_properness": run_binary_properness_audit(),
        "exp2_multilabel_9class": run_multilabel_9class_audit(),
        "exp3_grpo_baseline_gating": run_grpo_baseline_and_gating_audit(),
        "exp4_composite_safety": run_composite_safety_audit(),
        "exp5_adversarial_fixtures": run_adversarial_fixture_audit(),
    }
    out_path = ANALYSIS_DIR / "audit_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved quantitative audit results to {out_path}")

    # Crisp stdout summary
    print("\n=== EXP 1: BINARY PROPERNESS (q=0.08) ===")
    for k, v in out["exp1_binary_properness"]["q=0.08"]["bias_at_pi_020_050_090"].items():
        mb = out["exp1_binary_properness"]["q=0.08"]["max_abs_bias"][k]
        print(f"  {k:28s}: max_bias={mb:.4f} | p*(0.20)={v['pi_0.20']:.4f}, p*(0.50)={v['pi_0.50']:.4f}, p*(0.90)={v['pi_0.90']:.4f}")

    print("\n=== EXP 2: 9-CLASS MULTILABEL JOINT OPTIMIZATION ===")
    print(f"  Denom D(y) min={out['exp2_multilabel_9class']['denom_min']:.2f}, max={out['exp2_multilabel_9class']['denom_max']:.2f}, ratio={out['exp2_multilabel_9class']['denom_ratio_max_min']:.1f}x")
    for m, d in out["exp2_multilabel_9class"]["fixed_profile"].items():
        print(f"  {m:20s}: L1_bias={d['l1_total_bias']:.4f}, max_bias={d['max_abs_bias']:.4f}")

    print("\n=== EXP 3: GRPO SCALING & CLIPPED BSS COLLAPSE ===")
    print("  Equilibrium mu* at true pi=0.20:", out["exp3_grpo_baseline_gating"]["equilibrium_mu_at_pi_0.20"])
    print(f"  Unclipped baseline subtraction numerator diff: {out['exp3_grpo_baseline_gating']['unclipped_baseline_max_numerator_diff']:.2e}")
    print(f"  v3 Clipped BSS gate-pass tied at 0 (skill=0.24): {out['exp3_grpo_baseline_gating']['gate_pass_tied_at_zero_v3'][2]*100:.1f}%")
    print(f"  v4 Proper Brier gate-pass tied at 0 (skill=0.24): {out['exp3_grpo_baseline_gating']['gate_pass_tied_at_zero_v4'][2]*100:.1f}%")

    print("\n=== EXP 4: COMPOSITE SAFETY OVERRIDE ===")
    print(json.dumps(out["exp4_composite_safety"], indent=2))

    print("\n=== EXP 5: 15 ADVERSARIAL FIXTURES + 4 CONTROLS ===")
    for r in out["exp5_adversarial_fixtures"]["fixtures"]:
        tag = "ADV" if r["is_adversarial"] else "CTL"
        print(f"  [{tag}] {r['id']:40s} | v3={r['v3_total']:.3f} (env={r['v3_env']:.3f}) | v4={r['v4_total']:.3f} (env={r['v4_env']:.3f})")


if __name__ == "__main__":
    main()
