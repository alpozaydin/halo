"""Q3: rare classes and gate D7. Prevalence (pilot train sample, all of folds 1-8, fold-9 val, fold 10), per-class
sensitivity/specificity with Wilson CIs, and gate-D7 rhythm balanced accuracy under POST-HOC decision rules computed
from the existing fold-9 preds. Everything chosen on fold 9 is post hoc; the split-half rule is cross-fitted by
patient so its number is at least out-of-half.

Usage: python3 -I q3_rare.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RHYTHMS, STATEMENTS, SUPERCLASSES, alp_labels, joined, records_by_id  # noqa: E402

HERE = Path(__file__).parent


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def prevalence():
    recs = records_by_id()
    train_ids = [int(x) for x in (HERE / "pilot_train_ids.txt").read_text().split()]
    sets = {
        "pilot train (2,000)": [recs[i] for i in train_ids],
        "folds 1-8 eligible": [r for r in recs.values() if r.fold <= 8 and r.superclasses and r.heart_rate is not None],
        "fold 9 val (500)": [recs[int(i)] for i in (HERE / "pilot_val_ids.txt").read_text().split()],
        "fold 10 eligible": [r for r in recs.values() if r.fold == 10 and r.superclasses and r.heart_rate is not None],
    }
    print("== prevalence (count, share) ==")
    print("set".ljust(22), " ".join(n.rjust(12) for n in STATEMENTS), " no-rhythm")
    for name, rs in sets.items():
        cells = []
        for n in STATEMENTS:
            k = sum(n in (r.rhythms | r.superclasses) for r in rs)
            cells.append(f"{k:5d} {k / len(rs):5.1%}")
        nr = sum(not r.rhythms for r in rs)
        print(name.ljust(22), " ".join(c.rjust(12) for c in cells), f"{nr:5d}", f"n={len(rs)}")
    return sets


def per_class(model, variant):
    pairs = joined(model, "image", variant)
    print(f"\n== {model} {variant}: per-class sensitivity / specificity at the model's own yes/no ==")
    for n in STATEMENTS:
        t = np.array([n in set(a["rhythms"]) | set(a["superclasses"]) for a, _ in pairs])
        d = np.array([bool(p["statements"].get(n)) for _, p in pairs])
        tp, fn, tn, fp = (t & d).sum(), (t & ~d).sum(), (~t & ~d).sum(), (~t & d).sum()
        lo, hi = wilson(tp, tp + fn)
        print(f"  {n:5s} pos={t.sum():3d} sens={tp / max(tp + fn, 1):.3f} [{lo:.2f},{hi:.2f}] "
              f"spec={tn / max(tn + fp, 1):.3f} yes-rate={d.mean():.3f}")


def gate_rows(model, variant):
    """Single-rhythm rows as Alp's resolve_gate defines them (evaluate.py:110-120)."""
    pairs = joined(model, "image", variant)
    rows = []
    for a, p in pairs:
        r = set(a["rhythms"])
        if len(r) != 1:
            continue
        probs = [p["statement_probs"].get(n) for n in RHYTHMS]
        dec = [p["statements"].get(n) for n in RHYTHMS]
        rows.append({"truth": next(iter(r)), "probs": probs, "dec": dec, "hr": p["heart_rate"],
                     "hr_true": a["heart_rate"], "pid": a["patient_id"]})
    return rows


def balanced(pred, truth):
    labels = sorted(set(truth))
    per = {c: np.mean([p == c for p, t in zip(pred, truth) if t == c]) for c in labels}
    return float(np.mean(list(per.values()))), per


def rule_alp(r):
    """Alp's gate: argmax of P(yes) (falls back to decision), unique top, every line answered."""
    if any(d is None for d in r["dec"]):
        return None
    s = [p if p is not None else float(d) for p, d in zip(r["probs"], r["dec"])]
    m = max(s)
    if sum(x == m for x in s) != 1:
        return None
    return RHYTHMS[int(np.argmax(s))]


def rule_hr(r, lo=60, hi=100):
    """AFIB from its yes line; else STACH if own HR > hi, SBRAD if own HR < lo; else SR."""
    if r["dec"][1]:
        return "AFIB"
    if r["hr"] is not None and r["hr"] > hi:
        return "STACH"
    if r["hr"] is not None and r["hr"] < lo:
        return "SBRAD"
    return "SR"


def rule_scaled(r, w):
    s = np.array([p if p is not None else float(d) for p, d in zip(r["probs"], r["dec"])]) * w
    return RHYTHMS[int(np.argmax(s))]


def rule_logit_adjust(r, prior):
    """Divide out the training prior (logit adjustment, Menon et al. 2021): argmax of logit(P) - logit(prior)."""
    eps = 1e-9
    s = []
    for p, d, pi in zip(r["probs"], r["dec"], prior):
        p = p if p is not None else float(d)
        p = min(max(p, eps), 1 - eps)
        s.append(math.log(p / (1 - p)) - math.log(pi / (1 - pi)))
    return RHYTHMS[int(np.argmax(s))]


def fit_weights(rows, grid):
    best = (-1, None)
    for w1 in grid:
        for w2 in grid:
            for w3 in grid:
                w = np.array([1.0, w1, w2, w3])
                b, _ = balanced([rule_scaled(r, w) for r in rows], [r["truth"] for r in rows])
                if b > best[0]:
                    best = (b, w)
    return best[1]


def split_half(rows, seed=0):
    pids = sorted({r["pid"] for r in rows})
    random.Random(seed).shuffle(pids)
    a = set(pids[: len(pids) // 2])
    return [r for r in rows if r["pid"] in a], [r for r in rows if r["pid"] not in a]


def gate(model, variant, prior):
    rows = gate_rows(model, variant)
    truth = [r["truth"] for r in rows]
    print(f"\n== gate D7 rhythm, {model} {variant}, n={len(rows)} single-rhythm ECGs "
          f"({ {c: truth.count(c) for c in RHYTHMS} }) ==")
    for name, fn in [
        ("Alp's rule (argmax P(yes))", rule_alp),
        ("POST HOC: AFIB line, then own HR >100 / <60", rule_hr),
        ("POST HOC: AFIB line, then own HR >=100 / <=60", lambda r: rule_hr(r, 60.5, 99.5)),
        ("POST HOC: logit-adjusted by pilot-train prior", lambda r: rule_logit_adjust(r, prior)),
    ]:
        b, per = balanced([fn(r) for r in rows], truth)
        print(f"  {name:48s} balanced={b:.3f}  " + " ".join(f"{c}={v:.2f}" for c, v in per.items()))
    # cross-fitted split half: fit per-class multipliers on half A, score half B, and the reverse
    grid = [1, 2, 5, 10, 20, 50, 100, 300, 1000, 3000, 10000]
    outs = []
    for seed in range(5):
        A, B = split_half(rows, seed)
        for fit, test in ((A, B), (B, A)):
            w = fit_weights(fit, grid)
            b, _ = balanced([rule_scaled(r, w) for r in test], [r["truth"] for r in test])
            outs.append(b)
    print(f"  POST HOC split-half (fit P(yes) multipliers on half, score other half; 5 patient splits x 2): "
          f"mean={np.mean(outs):.3f} min={np.min(outs):.3f} max={np.max(outs):.3f}")
    # STACH miss analysis
    st = [r for r in rows if r["truth"] == "STACH"]
    print("  true STACH: (12SL HR, model HR):", [(round(r["hr_true"]), r["hr"]) for r in st])
    sb = [r for r in rows if r["truth"] == "SBRAD"]
    print("  true SBRAD: (12SL HR, model HR):", [(round(r["hr_true"]), r["hr"]) for r in sb])


def main():
    sets = prevalence()
    train = sets["pilot train (2,000)"]
    prior = [sum(n in r.rhythms for r in train) / len(train) for n in RHYTHMS]
    for model in ("base", "tuned"):
        for variant in ("clean", "photo"):
            per_class(model, variant)
    for variant in ("clean", "photo"):
        gate("tuned", variant, prior)
    gate("base", "clean", prior)


if __name__ == "__main__":
    main()
