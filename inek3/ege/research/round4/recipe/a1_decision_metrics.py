"""A1 (review 19 B3): saturation of inline P(yes) and decision-only metrics for base/pilot/R/M on fold 9.

Decision-only metrics need no probabilities, so they compare a reasoning model (M, base) and a direct model (R,
pilot) like for like. Paired patient bootstrap R vs M (and pilot vs R) on Jaccard, macro balanced accuracy, HR MAE.
Usage: python3 -I a1_decision_metrics.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rc_common as C  # noqa: E402

MODELS = ("base", "pilot", "R", "M")
NB = 2000


def table(model, variant):
    preds = C.load_preds(model, "image", variant)
    rec = C.records()
    ids = [p["ecg_id"] for p in preds]
    T = np.array([[n in C.truth(i) for n in C.STATEMENTS] for i in ids], int)
    D = np.array([[bool(p["statements"].get(n)) for n in C.STATEMENTS] for p in preds], int)
    P = np.array([[np.nan if p["statement_probs"].get(n) is None else p["statement_probs"][n] for n in C.STATEMENTS]
                  for p in preds], float)
    J = np.array([0.0 if p["boxed"] is None else (lambda t, b: len(t & b) / len(t | b) if (t | b) else 1.0)(
        set(rec[p["ecg_id"]].superclasses), set(p["boxed"])) for p in preds])
    hr_t = np.array([np.nan if rec[i].heart_rate is None else rec[i].heart_rate for i in ids])
    hr_p = np.array([np.nan if p["heart_rate"] is None else p["heart_rate"] for p in preds])
    G = np.array([rec[i].patient_id for i in ids])
    return dict(ids=ids, T=T, D=D, P=P, J=J, hr_t=hr_t, hr_p=hr_p, G=G)


def bal(T, D, cols):
    out = []
    for j in cols:
        t, d = T[:, j], D[:, j]
        if t.sum() == 0 or (1 - t).sum() == 0:
            continue
        out.append(0.5 * (d[t == 1].mean() + (1 - d[t == 0]).mean()))
    return float(np.mean(out))


def hrmae(tb, idx=None):
    idx = np.arange(len(tb["ids"])) if idx is None else idx
    v = ~np.isnan(tb["hr_t"][idx]) & ~np.isnan(tb["hr_p"][idx])
    return float(np.abs(tb["hr_t"][idx][v] - tb["hr_p"][idx][v]).mean())


SUP = [C.STATEMENTS.index(n) for n in C.SUPERCLASSES]
RHY = [C.STATEMENTS.index(n) for n in C.RHYTHMS]
STATS = {
    "jaccard": lambda tb, i: float(tb["J"][i].mean()),
    "sup_bal": lambda tb, i: bal(tb["T"][i], tb["D"][i], SUP),
    "rhy_bal": lambda tb, i: bal(tb["T"][i], tb["D"][i], RHY),
    "hr_mae": lambda tb, i: hrmae(tb, i),
}


def resamples(G, n, seed=0):
    _, inv = np.unique(G, return_inverse=True)
    clusters = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([clusters[k] for k in rng.integers(len(clusters), size=len(clusters))])


def main():
    for variant in ("clean", "photo"):
        tabs = {m: table(m, variant) for m in MODELS}
        assert all(tabs[m]["ids"] == tabs["base"]["ids"] for m in MODELS)
        print(f"\n===== fold 9, {variant}, n={len(tabs['base']['ids'])}")
        print("-- inline P(yes) saturation: share of known P(yes) in (0.02, 0.98); share of P missing")
        for m in MODELS:
            P = tabs[m]["P"]
            k = ~np.isnan(P)
            mid = ((P > 0.02) & (P < 0.98) & k).sum() / max(k.sum(), 1)
            per = " ".join(f"{n}={(((P[:, j] > .02) & (P[:, j] < .98)).sum() / max((~np.isnan(P[:, j])).sum(), 1)):.3f}"
                           for j, n in enumerate(C.STATEMENTS))
            print(f"  {m:5s} mid={mid:.3f} missing={1 - k.mean():.3f} | {per}")
        print("-- per class decision: sens / spec / balanced acc (prevalence n_pos)")
        for m in MODELS:
            T, D = tabs[m]["T"], tabs[m]["D"]
            parts = []
            for j, n in enumerate(C.STATEMENTS):
                t, d = T[:, j], D[:, j]
                se = d[t == 1].mean() if t.sum() else np.nan
                sp = (1 - d[t == 0]).mean()
                parts.append(f"{n}:{se:.2f}/{sp:.2f}/{0.5 * (se + sp):.2f}")
            print(f"  {m:5s} " + " ".join(parts))
        print("  n_pos: " + " ".join(f"{n}={int(tabs['base']['T'][:, j].sum())}" for j, n in enumerate(C.STATEMENTS)))
        print("-- headline decision metrics")
        for m in MODELS:
            tb = tabs[m]
            i = np.arange(len(tb["ids"]))
            print(f"  {m:5s} " + " ".join(f"{k}={f(tb, i):.3f}" for k, f in STATS.items()))
        print("-- paired patient bootstrap (b - a), 95% CI, n_boot=2000")
        for a, b in (("R", "M"), ("pilot", "R"), ("pilot", "M")):
            ta, tb = tabs[a], tabs[b]
            for k, f in STATS.items():
                full = f(tb, np.arange(len(tb["ids"]))) - f(ta, np.arange(len(ta["ids"])))
                ds = [f(tb, i) - f(ta, i) for i in resamples(ta["G"], NB)]
                lo, hi = np.quantile(ds, [.025, .975])
                print(f"  {b}-{a} {k:8s} {full:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
