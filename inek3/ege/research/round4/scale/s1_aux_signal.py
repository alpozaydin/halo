"""S1: how much label signal do the 12SL global measurements carry that an auxiliary target line would make the model
state? Univariate AUROC (rank-based, max(AUC, 1-AUC) is NOT taken: direction is printed) of each global measurement
for each of our 9 labels, on PTB-XL folds 1-8 (training pool) and fold 9 (eval), with Alp's labels (Q's loader,
r3/ecg-quality/common.py). numpy only. Usage: python3 -I s1_aux_signal.py
"""
import csv
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r3/ecg-quality")
import numpy as np  # noqa: E402

import common  # noqa: E402

FEATS = ["HR_Ventr_Global", "RR_StdDev_Global", "HR_Var_Global", "P_Found_Global", "PR_Int_Global",
         "QRS_Dur_Global", "QT_IntCorr_Global", "R_AxisFrontal_Global", "QRS_AxisFront_Global", "T_AxisFront_Global",
         "LVH_Strain_Global"]


def auroc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan"), int(n1)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(xs):  # average ranks for ties
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), int(n1)


def main():
    feats = {}
    with open(common.PTBXL_PLUS / "12sl_features.csv") as f:
        rd = csv.DictReader(f)
        cols = [c for c in FEATS if c in rd.fieldnames]
        missing_cols = [c for c in FEATS if c not in rd.fieldnames]
        for row in rd:
            feats[int(row["ecg_id"])] = [float(row[c]) if row[c] not in ("", "nan", "NaN") else np.nan for c in cols]
    print("missing columns:", missing_cols)
    recs = common.records_by_id()
    for split, folds in (("folds 1-8", set(range(1, 9))), ("fold 9", {9})):
        ids = [i for i, r in recs.items() if r.fold in folds and i in feats]
        X = np.array([feats[i] for i in ids])
        print(f"\n== {split}: {len(ids)} records with 12SL features; missing share per feature:",
              {c: round(float(np.isnan(X[:, k]).mean()), 3) for k, c in enumerate(cols)})
        print(f"{'label':6s} {'n_pos':>6s} " + " ".join(f"{c.replace('_Global', '')[:12]:>12s}" for c in cols))
        for lab in common.STATEMENTS:
            y = [lab in (recs[i].rhythms | recs[i].superclasses) for i in ids]
            vals = [auroc(X[:, k], y) for k in range(len(cols))]
            print(f"{lab:6s} {vals[0][1]:6d} " + " ".join(f"{v[0]:12.3f}" for v in vals))
        # axis deviation as |axis - 45| (normal ~ -30..90): a two-sided feature
        k = cols.index("R_AxisFrontal_Global") if "R_AxisFrontal_Global" in cols else None
        if k is not None:
            dev = np.where(np.isnan(X[:, k]), np.nan, np.abs(((X[:, k] + 180) % 360 - 180) - 30))
            print("  |R axis - 30 deg| AUROC:", {lab: round(auroc(dev, [lab in (recs[i].rhythms | recs[i].superclasses)
                                                                        for i in ids])[0], 3)
                                               for lab in common.STATEMENTS})


if __name__ == "__main__":
    main()
