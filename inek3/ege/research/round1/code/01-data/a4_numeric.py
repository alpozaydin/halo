"""Q4: HR / PR / QRS / QT / QTc / axis distributions in PTB-XL+ (GE 12SL and Uni-G),
inter-algorithm agreement (sets a floor for any answer tolerance), and bin counts.

Convention used everywhere: "agree within k" means |12SL - UniG| <= k.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common import args, load_ptbxl, load_plus, rhythms_of, Report

ptbxl_dir, plus_dir, out_dir = args()
df, st = load_ptbxl(ptbxl_dir)
R = Report(out_dir, "a4_numeric.md")
rh = rhythms_of(df)

sl = load_plus(plus_dir, "12sl", ["HR_Ventr_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_Int_Global",
                                  "QT_IntCorr_Global", "QT_IntBazett_Global", "QT_IntFridericia_Global",
                                  "R_AxisFrontal_Global", "P_Found_Global"])
ug = load_plus(plus_dir, "unig", ["HR_Ventr_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_Int_Global",
                                  "QT_IntCorr_Global", "QT_IntBazett_Global", "QT_IntFridericia_Global",
                                  "QRS_AxisFront_Global", "QRS_AxisIndet_Global", "P_Found_Global"])
pairs = {
    "HR (bpm)": ("HR_Ventr_Global", "HR_Ventr_Global"),
    "PR (ms)": ("PR_Int_Global", "PR_Int_Global"),
    "QRS (ms)": ("QRS_Dur_Global", "QRS_Dur_Global"),
    "QT (ms)": ("QT_Int_Global", "QT_Int_Global"),
    "QTc Bazett (ms)": ("QT_IntBazett_Global", "QT_IntBazett_Global"),
    "QTc Fridericia (ms)": ("QT_IntFridericia_Global", "QT_IntFridericia_Global"),
    "QTc 'used' (ms)": ("QT_IntCorr_Global", "QT_IntCorr_Global"),
    "QRS axis (deg)": ("R_AxisFrontal_Global", "QRS_AxisFront_Global"),
}

def wrap(d):
    return (d + 180) % 360 - 180

def diff(name, a, b):
    x = sl[a].reindex(df.index); y = ug[b].reindex(df.index)
    if "PR" in name:
        x = x.where(x > 0)
    if "axis" in name:
        x = wrap(x); y = wrap(y)
        d = wrap(x - y)
    else:
        d = x - y
    return x, y, d

R.h("Distributions and 12SL vs Uni-G agreement (|12SL - UniG| <= k)")
rows = {}
for name, (a, b) in pairs.items():
    x, y, d = diff(name, a, b)
    d = d.dropna(); ad = d.abs()
    rows[name] = {
        "12SL n": int(x.notna().sum()), "UniG n": int(y.notna().sum()),
        "12SL p5": x.quantile(.05), "12SL p50": x.median(), "12SL p95": x.quantile(.95),
        "UniG p50": y.median(),
        "bias 12SL-UniG": d.mean(), "MAE": ad.mean(), "p90 |d|": ad.quantile(.9),
        "|d|<=5 %": 100 * (ad <= 5).mean(), "|d|<=10 %": 100 * (ad <= 10).mean(),
        "|d|<=20 %": 100 * (ad <= 20).mean(), "|d|<=40 %": 100 * (ad <= 40).mean(),
    }
t = pd.DataFrame(rows).T; t.index.name = "measure"
R.t(t)
R.p("PR row: 12SL PR==0 treated as missing. Zero / non-physiologic values: " + str({
    "12SL PR==0 or NaN": int(((sl.PR_Int_Global == 0) | sl.PR_Int_Global.isna()).sum()),
    "UniG PR NaN": int(ug.PR_Int_Global.isna().sum()),
    "12SL P_Found==0": int((sl.P_Found_Global == 0).sum()),
    "UniG P_Found==0": int((ug.P_Found_Global == 0).sum()),
    "UniG QRS axis indeterminate": int((ug.QRS_AxisIndet_Global == 1).sum()),
}))

R.h("PR availability by rhythm (PR is undefined in AF/flutter/paced)", 3)
rows = {}
for k in ["SR", "SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "PACE"]:
    m = rh.apply(lambda x, k=k: x == frozenset({k}))
    pr12 = sl.PR_Int_Global.reindex(df.index)[m]; prug = ug.PR_Int_Global.reindex(df.index)[m]
    rows[k] = {"n": int(m.sum()), "12SL PR>0 %": 100 * (pr12 > 0).mean(), "UniG PR present %": 100 * prug.notna().mean(),
               "12SL median PR": pr12[pr12 > 0].median()}
t = pd.DataFrame(rows).T; t.index.name = "rhythm"
R.t(t)

R.h("Bin counts (consensus = mean of 12SL and Uni-G, record kept only if |12SL-UniG| <= tol)")
specs = {
    "HR (bpm)": (5, [0, 50, 60, 80, 100, 120, 150, 400]),
    "PR (ms)": (20, [1, 120, 160, 200, 240, 1000]),
    "QRS (ms)": (12, [0, 100, 110, 120, 140, 400]),
    "QT (ms)": (20, [0, 350, 400, 450, 500, 1000]),
    "QTc Bazett (ms)": (20, [0, 400, 440, 460, 480, 500, 1000]),
    "QRS axis (deg)": (15, [-180, -90, -30, 90, 180.01]),
}
for name, (tol, edges) in specs.items():
    a, b = pairs[name]
    x, y, d = diff(name, a, b)
    cons = wrap(y + d / 2) if "axis" in name else (x + y) / 2
    ok = d.abs() <= tol
    c = pd.cut(cons[ok], edges, right=False)
    tab = pd.DataFrame({"all folds": c.value_counts().sort_index(),
                        "folds 1-8": c[df.strat_fold[ok] <= 8].value_counts().sort_index(),
                        "fold 9": c[df.strat_fold[ok] == 9].value_counts().sort_index(),
                        "fold 10": c[df.strat_fold[ok] == 10].value_counts().sort_index()})
    tab.index = tab.index.astype(str); tab.index.name = f"{name} bin"
    R.p(f"**{name}**: agreement tol {tol}: kept {ok.sum()} / {(x.notna() & y.notna()).sum()} with both values")
    R.t(tab)

out = df[["strat_fold"]].copy()
for name, (a, b) in pairs.items():
    out["12sl_" + a] = sl[a].reindex(df.index)
    out["unig_" + b] = ug[b].reindex(df.index)
out.loc[:, ~out.columns.duplicated()].to_csv(os.path.join(out_dir, "numeric_table.csv"))
R.save()
