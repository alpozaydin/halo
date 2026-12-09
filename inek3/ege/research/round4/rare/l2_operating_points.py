"""L2: POST HOC operating points on R (and pilot for comparison) from the inline P(yes). R has no reasoning turn, so
its inline P(yes) is not saturated by reasoning (share in (0.02,0.98) printed). Split-half by patient on fold 9:
fit a threshold on one half (F1-optimal, and also 'smallest threshold giving spec >= 0.90 on the fit half'),
report sensitivity / specificity on the other half; 10 splits x 2. Also per-class AUROC of inline P(yes), and the
consistency of R's own STACH/SBRAD lines with its own HR line, and the AFIB x STACH confusion.
Usage: python3 -I l2_operating_points.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common4 as c  # noqa: E402

S = c.STATEMENTS


def f1(t, d):
    tp, fp, fn = (t & d).sum(), (~t & d).sum(), (t & ~d).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def auroc(t, s):
    return float(c.alp_metrics.macro_auroc(t[:, None].astype(int), s[:, None]))


def run(model, variant):
    pairs = c.joined(model, "image", variant)
    pids = [a["patient_id"] for a, _ in pairs]
    T = np.array([[n in set(a["rhythms"]) | set(a["superclasses"]) for n in S] for a, _ in pairs])
    P = np.array([[q["statement_probs"][n] for n in S] for _, q in pairs], float)
    D = np.array([[bool(q["statements"][n]) for n in S] for _, q in pairs])
    mid = ((P > 0.02) & (P < 0.98)).mean()
    print(f"\n== {model} {variant}: inline P(yes) share in (0.02,0.98) = {mid:.1%}; P>0.5 vs line disagreements = "
          f"{((P > 0.5) != D).sum()}")
    cand = np.unique(np.concatenate([[0.5], np.quantile(P, np.linspace(0, 1, 401))]))
    res = {n: {k: [] for k in ("sF", "pF", "fF", "sS", "pS", "fS", "thrF")} for n in S}
    for seed in range(10):
        A = c.halves(pids, seed)
        for fit, test in ((A, ~A), (~A, A)):
            for j, n in enumerate(S):
                tf, pf = T[fit, j], P[fit, j]
                bF = max(cand, key=lambda k: f1(tf, pf >= k))
                ok = [k for k in cand if (~tf & (pf < k)).sum() / max((~tf).sum(), 1) >= 0.90]
                bS = min(ok) if ok else 1.0
                for tag, b in (("F", bF), ("S", bS)):
                    d, t = P[test, j] >= b, T[test, j]
                    res[n]["s" + tag].append((t & d).sum() / max(t.sum(), 1))
                    res[n]["p" + tag].append((~t & ~d).sum() / max((~t).sum(), 1))
                    res[n]["f" + tag].append(f1(t, d))
                res[n]["thrF"].append(bF)
    print(f"  {'cls':5s} pos  AUROC | own: sens  spec   F1 | F1-thr held-out: sens (min-max) spec F1 | spec>=.90-thr: sens spec F1")
    for j, n in enumerate(S):
        t = T[:, j]
        own_s = (t & D[:, j]).sum() / t.sum()
        own_p = (~t & ~D[:, j]).sum() / (~t).sum()
        r = res[n]
        print(f"  {n:5s} {t.sum():3d}  {auroc(t, P[:, j]):.3f} | {own_s:.2f} {own_p:.3f} {f1(t, D[:, j]):.2f} | "
              f"{np.mean(r['sF']):.2f} ({np.min(r['sF']):.2f}-{np.max(r['sF']):.2f}) {np.mean(r['pF']):.3f} {np.mean(r['fF']):.2f} | "
              f"{np.mean(r['sS']):.2f} {np.mean(r['pS']):.3f} {np.mean(r['fS']):.2f}   thrF median {np.median(r['thrF']):.3g}")
    return pairs


def consistency(model):
    pairs = c.joined(model, "image", "clean")
    hr = np.array([q["heart_rate"] for _, q in pairs], float)
    st = np.array([bool(q["statements"]["STACH"]) for _, q in pairs])
    sb = np.array([bool(q["statements"]["SBRAD"]) for _, q in pairs])
    af = np.array([bool(q["statements"]["AFIB"]) for _, q in pairs])
    sr = np.array([bool(q["statements"]["SR"]) for _, q in pairs])
    print(f"\n== {model} clean: own-line consistency with own HR line")
    print(f"  STACH yes: {st.sum()}, of which own HR>100: {(st & (hr > 100)).sum()}; own HR>100: {(hr > 100).sum()}, "
          f"of which STACH yes {(st & (hr > 100)).sum()}, AFIB yes {(af & (hr > 100)).sum()}, SR yes {(sr & (hr > 100)).sum()}")
    print(f"  SBRAD yes: {sb.sum()}; own HR<60: {(hr < 60).sum()}, of which SR yes {(sr & (hr < 60)).sum()}")
    T = {n: np.array([n in a["rhythms"] for a, _ in pairs]) for n in c.RHYTHMS}
    print(f"  AFIB line yes on true STACH: {(af & T['STACH']).sum()}/{T['STACH'].sum()}; on true SR: {(af & T['SR']).sum()}/"
          f"{T['SR'].sum()}; AFIB FP total: {(af & ~T['AFIB']).sum()}")
    print(f"  true AFIB (n={T['AFIB'].sum()}): own HR>100 {(T['AFIB'] & (hr > 100)).sum()}, true 12SL HR>100 "
          f"{sum(1 for a, _ in pairs if 'AFIB' in a['rhythms'] and a['heart_rate'] > 100)}")


def main():
    for m in ("R", "pilot"):
        for v in ("clean", "photo"):
            run(m, v)
    for m in ("R", "pilot", "M"):
        consistency(m)


if __name__ == "__main__":
    main()
