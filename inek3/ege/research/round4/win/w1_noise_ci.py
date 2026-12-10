"""Agent W, round 4: run-to-run noise and confidence intervals for the ECG eval metrics.

For base, pilot, R and M on fold 9 (n=500, clean):
  1. every candidate headline metric on run 1 (`image`) and run 2 (`shuffled`, re-keyed to its source image; the
     request is byte-identical to run 1, so it is a second greedy run; see r3-ecg-quality.md:49);
  2. patient-cluster bootstrap 95% CIs at n=500 and the half-width scaled to n=1000 and n=870 (sqrt rule);
  3. paired base->model differences with CIs (Jaccard, macro-F1, AUROC, mean sensitivity).
Read-only. Run: python3 -I w1_noise_ci.py
"""

from __future__ import annotations

import gzip
import json
import sys

sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

sys.path.insert(0, "~/Developer/halo-competition/research/deep/r3/ecg-quality")
import common  # noqa: E402  (Q's loader: PTB-XL truth rows with Alp's label code)

from common import RHYTHMS, STATEMENTS, SUPERCLASSES, alp_metrics, alp_report  # noqa: E402

EXP = Path("~/Developer/halo-competition/team-repos/inek3-halo/exp")
FILES = {
    "base": EXP / "ecg-pilot/results/2026-12-08-pilot-lora-sft/preds-base.jsonl.gz",
    "pilot": EXP / "ecg-pilot/results/2026-12-08-pilot-lora-sft/preds-tuned.jsonl.gz",
    "R": EXP / "ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval/preds-tuned-R.jsonl.gz",
    "M": EXP / "ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval/preds-tuned-M.jsonl.gz",
}
N_BOOT = 1000


def load(model):
    with gzip.open(FILES[model], "rt") as f:
        preds = [json.loads(line) for line in f if line.strip()]
    for p in preds:
        parsed = alp_report.parse_answer(p["content"])
        p["statements"], p["heart_rate"] = parsed.statements, parsed.heart_rate
        p["boxed"] = None if parsed.boxed is None else set(parsed.boxed)
    return preds


def runs(model, variant="clean"):
    preds = load(model)
    img = {p["ecg_id"]: p for p in preds if p["condition"] == "image" and p["variant"] == variant}
    sh = {p["image_from_ecg_id"]: p for p in preds if p["condition"] == "shuffled" and p["variant"] == variant}
    ids = sorted(img)
    return ids, [img[i] for i in ids], [sh.get(i) for i in ids]


def table(ids, preds):
    truth_rows = [common.truth_row(i) for i in ids]
    T = np.array([[n in set(r["rhythms"]) | set(r["superclasses"]) for n in STATEMENTS] for r in truth_rows], int)
    D = np.array([[bool(p["statements"].get(n)) for n in STATEMENTS] for p in preds], int)

    def score(p, n):
        v = (p.get("statement_probs") or {}).get(n)
        if v is not None:
            return v
        d = p["statements"].get(n)
        return 0.5 if d is None else float(d)

    S = np.array([[score(p, n) for n in STATEMENTS] for p in preds], float)
    true_sets = [set(r["superclasses"]) for r in truth_rows]
    J = np.array([0.0 if p["boxed"] is None else alp_metrics.jaccard(t, p["boxed"]) for t, p in zip(true_sets, preds)])
    hr_t = np.array([np.nan if r["heart_rate"] is None else r["heart_rate"] for r in truth_rows], float)
    hr_p = np.array([np.nan if p["heart_rate"] is None else p["heart_rate"] for p in preds], float)
    groups = np.array([r["patient_id"] for r in truth_rows])
    return dict(T=T, D=D, S=S, J=J, hr_t=hr_t, hr_p=hr_p, groups=groups)


SUP = [STATEMENTS.index(n) for n in SUPERCLASSES]
RHY = [STATEMENTS.index(n) for n in RHYTHMS]


def metrics(t, idx=None):
    if idx is None:
        idx = np.arange(len(t["J"]))
    T, D, S = t["T"][idx], t["D"][idx], t["S"][idx]
    out = {
        "jaccard": float(t["J"][idx].mean()),
        "sup_auroc": alp_metrics.macro_auroc(T[:, SUP], S[:, SUP]),
        "rhy_auroc": alp_metrics.macro_auroc(T[:, RHY], S[:, RHY]),
        "sup_f1": alp_metrics.macro_f1(T[:, SUP], D[:, SUP]),
        "rhy_f1": alp_metrics.macro_f1(T[:, RHY], D[:, RHY]),
    }
    sens = {}
    for j, n in enumerate(STATEMENTS):
        pos = T[:, j] == 1
        sens[n] = float(D[pos, j].mean()) if pos.any() else np.nan
    out["mean_sens9"] = float(np.nanmean(list(sens.values())))
    # balanced accuracy per class = (sens+spec)/2, macro over 9 statements
    bal = []
    for j in range(len(STATEMENTS)):
        pos, neg = T[:, j] == 1, T[:, j] == 0
        if pos.any() and neg.any():
            bal.append((D[pos, j].mean() + (1 - D[neg, j]).mean()) / 2)
    out["macro_bal_acc9"] = float(np.mean(bal))
    hv = ~np.isnan(t["hr_t"][idx]) & ~np.isnan(t["hr_p"][idx])
    out["hr_mae"] = float(np.abs(t["hr_t"][idx][hv] - t["hr_p"][idx][hv]).mean()) if hv.any() else np.nan
    for n in ("HYP", "SBRAD", "STACH", "AFIB"):
        out["sens_" + n] = sens[n]
    return out


def resamples(groups, n_boot, seed=0):
    _, inv, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    clusters = np.split(order, sizes.cumsum()[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])


def main():
    data = {}
    for m in FILES:
        ids, r1, r2 = runs(m)
        data[m] = (ids, table(ids, r1), table(ids, [p if p is not None else r1[k] for k, p in enumerate(r2)]),
                   sum(p is None for p in r2))
    ids0 = data["base"][0]
    assert all(data[m][0] == ids0 for m in data), "models cover different ECGs"
    keys = list(metrics(data["base"][1]).keys())

    print("== 1. run 1 vs run 2 (byte-identical greedy requests), fold 9 clean n=500")
    print(f"{'metric':16s}" + "".join(f"{m+' r1':>10s}{m+' r2':>10s}{'|d|':>7s}" for m in FILES))
    for k in keys:
        line = f"{k:16s}"
        for m in FILES:
            a, b = metrics(data[m][1])[k], metrics(data[m][2])[k]
            line += f"{a:10.3f}{b:10.3f}{abs(a-b):7.3f}"
        print(line)
    print("missing run-2 rows:", {m: data[m][3] for m in FILES})

    print("\n== 2. patient-cluster bootstrap 95% CI (run 1), half-width at n=500 and scaled to n=1000 / n=870")
    groups = data["base"][1]["groups"]
    boots = {m: [] for m in FILES}
    for idx in resamples(groups, N_BOOT):
        for m in FILES:
            boots[m].append(metrics(data[m][1], idx))
    for m in FILES:
        print(f"-- {m}")
        for k in keys:
            vals = np.array([b[k] for b in boots[m]], float)
            vals = vals[np.isfinite(vals)]
            lo, hi = np.quantile(vals, [0.025, 0.975])
            hw = (hi - lo) / 2
            print(f"   {k:16s} est {metrics(data[m][1])[k]:.3f}  CI [{lo:.3f}, {hi:.3f}]  hw500 {hw:.3f}"
                  f"  hw1000 {hw*np.sqrt(500/1000):.3f}  hw870 {hw*np.sqrt(500/870):.3f}")

    print("\n== 3. paired difference model - base (same bootstrap draws), 95% CI")
    for m in ("pilot", "R", "M"):
        print(f"-- {m} - base")
        for k in keys:
            d = np.array([b[k] - a[k] for a, b in zip(boots["base"], boots[m])], float)
            d = d[np.isfinite(d)]
            lo, hi = np.quantile(d, [0.025, 0.975])
            est = metrics(data[m][1])[k] - metrics(data["base"][1])[k]
            print(f"   {k:16s} diff {est:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  hw1000 {(hi-lo)/2*np.sqrt(0.5):.3f}")

    print("\n== 4. positives per class on fold 9 (n=500) and expected at n=1000 / 870")
    T = data["base"][1]["T"]
    for j, n in enumerate(STATEMENTS):
        k = int(T[:, j].sum())
        print(f"   {n:6s} {k:4d}  ->  ~{round(k*2)} / ~{round(k*870/500)}")


if __name__ == "__main__":
    main()
