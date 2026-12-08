"""Q3b: (1) does the tuned model's heart rate shrink toward the mean at the tails (why STACH/SBRAD fail)?
(2) POST HOC split-half thresholds on P(yes) for every statement (fit on one patient half of fold 9, score the
other half): what sensitivity and macro-F1 would a tuned threshold give? (3) POST HOC de-shrunk HR rule for D7.

Usage: python3 -I q3b_hr_thresholds.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RHYTHMS, STATEMENTS, SUPERCLASSES, joined  # noqa: E402
from q3_rare import balanced, gate_rows  # noqa: E402


def hr_shrinkage(model, variant):
    pairs = joined(model, "image", variant)
    t = np.array([a["heart_rate"] for a, _ in pairs], float)
    p = np.array([np.nan if q["heart_rate"] is None else q["heart_rate"] for _, q in pairs], float)
    ok = ~np.isnan(p)
    t, p = t[ok], p[ok]
    slope, icpt = np.polyfit(t, p, 1)
    print(f"\n== {model} {variant}: HR, n={len(t)}, MAE={np.mean(np.abs(p - t)):.2f}, OLS pred = {icpt:.1f} + "
          f"{slope:.3f} x true (1.0 = no shrinkage); corr={np.corrcoef(t, p)[0, 1]:.3f}")
    for lo, hi in ((0, 60), (60, 100), (100, 400)):
        m = (t >= lo) & (t < hi)
        if m.any():
            print(f"   true HR in [{lo},{hi}): n={m.sum():3d} MAE={np.mean(np.abs(p[m] - t[m])):5.2f} "
                  f"mean signed error={np.mean(p[m] - t[m]):+6.2f}  share predicted on the right side of the cut="
                  f"{np.mean((p[m] < 60) if hi == 60 else (p[m] >= 100) if lo == 100 else ((p[m] >= 60) & (p[m] < 100))):.2f}")


def halves(pids, seed):
    u = sorted(set(pids))
    random.Random(seed).shuffle(u)
    a = set(u[: len(u) // 2])
    return np.array([x in a for x in pids])


def f1(t, d):
    tp, fp, fn = (t & d).sum(), (~t & d).sum(), (t & ~d).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def thresholds(model, variant):
    pairs = joined(model, "image", variant)
    pids = [a["patient_id"] for a, _ in pairs]
    T = np.array([[n in set(a["rhythms"]) | set(a["superclasses"]) for n in STATEMENTS] for a, _ in pairs])
    P = np.array([[q["statement_probs"][n] for n in STATEMENTS] for _, q in pairs], float)
    D = np.array([[bool(q["statements"][n]) for n in STATEMENTS] for _, q in pairs])
    cand = np.unique(np.concatenate([[0.5], np.quantile(P, np.linspace(0, 1, 201))]))
    res = {n: {"sens": [], "spec": [], "f1": []} for n in STATEMENTS}
    for seed in range(10):
        A = halves(pids, seed)
        for fit, test in ((A, ~A), (~A, A)):
            for j, n in enumerate(STATEMENTS):
                best = max(cand, key=lambda c: f1(T[fit, j], P[fit, j] >= c))
                d = P[test, j] >= best
                t = T[test, j]
                res[n]["sens"].append((t & d).sum() / max(t.sum(), 1))
                res[n]["spec"].append((~t & ~d).sum() / max((~t).sum(), 1))
                res[n]["f1"].append(f1(t, d))
    print(f"\n== {model} {variant}: POST HOC split-half F1-optimal thresholds (10 patient splits x 2, mean on "
          f"held-out half) vs the model's own yes/no on the full 500 ==")
    for j, n in enumerate(STATEMENTS):
        own_f1 = f1(T[:, j], D[:, j])
        own_sens = (T[:, j] & D[:, j]).sum() / T[:, j].sum()
        print(f"  {n:5s} own: sens={own_sens:.2f} F1={own_f1:.2f} | tuned thr: sens={np.mean(res[n]['sens']):.2f} "
              f"spec={np.mean(res[n]['spec']):.2f} F1={np.mean(res[n]['f1']):.2f}")
    for group, names in (("superclass", SUPERCLASSES), ("rhythm", RHYTHMS)):
        own = np.mean([f1(T[:, STATEMENTS.index(n)], D[:, STATEMENTS.index(n)]) for n in names])
        thr = np.mean([np.mean(res[n]["f1"]) for n in names])
        print(f"  macro-F1 {group}: own {own:.3f} -> split-half thresholds {thr:.3f}")


def deshrunk_gate(variant):
    """POST HOC: fit true HR = a + b * model HR on one patient half, apply on the other, then the HR rule."""
    rows = gate_rows("tuned", variant)
    pairs = joined("tuned", "image", variant)
    pids_all = [a["patient_id"] for a, _ in pairs]
    t_all = np.array([a["heart_rate"] for a, _ in pairs], float)
    p_all = np.array([q["heart_rate"] for _, q in pairs], float)
    outs = []
    for seed in range(10):
        A = halves(pids_all, seed)
        a_ids = {pid for pid, m in zip(pids_all, A) if m}
        for fit_mask, test_side in ((A, False), (~A, True)):
            b, a = np.polyfit(p_all[fit_mask], t_all[fit_mask], 1)
            test = [r for r in rows if (r["pid"] in a_ids) == test_side]
            pred = []
            for r in test:
                hr = a + b * r["hr"]
                pred.append("AFIB" if r["dec"][1] else "STACH" if hr > 100 else "SBRAD" if hr < 60 else "SR")
            outs.append(balanced(pred, [r["truth"] for r in test]))
    bal = [o[0] for o in outs]
    per = {c: np.mean([o[1].get(c, np.nan) for o in outs]) for c in RHYTHMS}
    print(f"\n== tuned {variant}: POST HOC D7 rhythm with linearly de-shrunk own HR (fit on half, score other half, "
          f"10x2): balanced mean={np.mean(bal):.3f} min={np.min(bal):.3f} max={np.max(bal):.3f} per-class "
          + " ".join(f"{c}={v:.2f}" for c, v in per.items()))


def main():
    for model in ("base", "tuned"):
        for variant in ("clean", "photo"):
            hr_shrinkage(model, variant)
    for variant in ("clean", "photo"):
        thresholds("tuned", variant)
        deshrunk_gate(variant)


if __name__ == "__main__":
    main()
