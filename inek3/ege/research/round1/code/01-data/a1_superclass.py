"""Q1: diagnostic superclass counts per fold, single vs multi vs none, likelihood effects."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections
import pandas as pd
from common import SUPERS, args, load_ptbxl, supers_at, diag_map, Report

ptbxl_dir, plus_dir, out_dir = args()
df, st = load_ptbxl(ptbxl_dir)
R = Report(out_dir, "a1_superclass.md")
folds = list(range(1, 11))

# --- likelihood value usage
dm = diag_map(st)
kind_lik = collections.Counter()
for codes in df.scp:
    for c, v in codes.items():
        kind = "diagnostic" if c in dm else ("rhythm" if st.loc[c, "rhythm"] == 1 else "form")
        kind_lik[(kind, v)] += 1
R.h("Likelihood values by statement kind (code occurrences)")
t = pd.Series(kind_lik).unstack(0).fillna(0).astype(int)
t.index.name = "likelihood"
R.t(t)

low = df.scp.apply(lambda c: any(c_ in dm and 0 < v < 50 for c_, v in c.items()))
R.p(f"records with >=1 diagnostic code at 0 < likelihood < 50: {low.sum()} ({low.mean():.1%})")
lik0 = collections.Counter(c_ for c in df.scp for c_, v in c.items() if c_ in dm and v == 0)
R.p(f"diagnostic codes with likelihood 0: {dict(lik0)}")
norm_lik = df.scp.apply(lambda c: c.get("NORM"))
R.p("NORM likelihood distribution: " + str(norm_lik.value_counts().sort_index().to_dict()))

for label, thr in [("any likelihood (benchmark convention)", None), (">= 50 (non-strict; lik 0 treated as absent)", 50),
                   (">= 80 (non-strict)", 80), ("= 100 (non-strict)", 100)]:
    sup = supers_at(df, st, thr)
    n = sup.apply(len)
    R.h(f"Superclass counts per fold, codes counted at {label}")
    rows = {}
    for f in folds:
        m = df.strat_fold == f
        r = {s: int(sup[m].apply(lambda x: s in x).sum()) for s in SUPERS}
        r["records"] = int(m.sum())
        r["none"] = int((n[m] == 0).sum())
        r["exactly_one"] = int((n[m] == 1).sum())
        r["two_plus"] = int((n[m] >= 2).sum())
        rows[f] = r
    tab = pd.DataFrame(rows).T
    tab.loc["total"] = tab.sum()
    tab.index.name = "fold"
    R.t(tab)

    R.h(f"Single-superclass records per class (codes at {label})", 3)
    rows = {}
    for f in folds + ["1-8"]:
        m = (df.strat_fold <= 8) if f == "1-8" else (df.strat_fold == f)
        one = sup[m & (n == 1)].apply(lambda x: next(iter(x)))
        rows[f] = {s: int((one == s).sum()) for s in SUPERS}
    tab = pd.DataFrame(rows).T
    tab["sum"] = tab.sum(axis=1)
    tab["balanced_max (5 x min)"] = tab[SUPERS].min(axis=1) * 5
    tab.index.name = "fold"
    R.t(tab)

# --- STRICT single-label: exactly one superclass among ALL diagnostic codes (any likelihood),
# and the strongest code of that class reaches thr. Diagnostic likelihood 0 (208 NST_, 4 DIG, 1 LNGQT;
# affirmative English-report statements) is treated as 100 here.
def strict_single(thr):
    def f(codes):
        cls = {}
        for c, v in codes.items():
            if c in dm:
                v = 100.0 if v == 0 else v
                cls[dm[c]] = max(cls.get(dm[c], -1), v)
        if len(cls) != 1:
            return None
        (k, v), = cls.items()
        return k if v >= thr else None
    return df.scp.apply(f)

R.h("STRICT single-superclass records (exactly one superclass at ANY likelihood; that class has a code >= thr)")
R.p("This is the definition to use for a single-label test: a record with MI:100 + HYP:15 is NOT single-MI.")
for thr in [0, 50, 80, 100]:
    lab = strict_single(thr)
    rows = {}
    for f in folds + ["1-8"]:
        m = (df.strat_fold <= 8) if f == "1-8" else (df.strat_fold == f)
        rows[f] = {s_: int((lab[m] == s_).sum()) for s_ in SUPERS}
    tab = pd.DataFrame(rows).T
    tab["sum"] = tab.sum(axis=1)
    tab["min class"] = tab[SUPERS].min(axis=1)
    tab.index.name = f"fold (thr>={thr})"
    R.p(f"**threshold >= {thr}**")
    R.t(tab)
lab0 = strict_single(0)
lab50 = strict_single(50)
pd.DataFrame({"strict_single_any": lab0, "strict_single_ge50": lab50, "strat_fold": df.strat_fold}).to_csv(os.path.join(out_dir, "superclass_single.csv"))

# NORM vs rhythm
RHY = ["SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"]
rh = df.scp.apply(lambda c: "+".join(sorted(k for k in c if k in RHY)) or "(none)")
R.h("Strict single-superclass (any lik.) vs rhythm code, all folds", 3)
ct = pd.crosstab(lab0.fillna("(not single)"), rh)
ct = ct.loc[:, ct.sum() >= 20]
ct.index.name = "superclass"
R.t(ct)

# --- multi-label combination patterns (benchmark convention)
sup = supers_at(df, st, None)
R.h("Most common superclass combinations (all folds, benchmark convention)")
comb = sup.apply(lambda x: "+".join(sorted(x)) if x else "(none)").value_counts()
R.t(comb.head(20).to_frame("records"))
R.h("NORM co-occurring with another superclass", 3)
nm = sup.apply(lambda x: "NORM" in x and len(x) > 1)
R.p(f"NORM + other superclass: {nm.sum()} records")
R.p("of which NORM likelihood: " + str(norm_lik[nm].value_counts().to_dict()))

none = sup.apply(len) == 0
R.h("Records with no diagnostic superclass: what codes do they carry?", 3)
cc = collections.Counter()
for c in df.scp[none]:
    cc.update(c.keys())
R.p(f"{none.sum()} records; top codes: {cc.most_common(15)}")

R.h("Diagnostic statement counts (all folds / fold 10), benchmark convention")
cnt_all = collections.Counter(); cnt_10 = collections.Counter()
for f, c in zip(df.strat_fold, df.scp):
    for k in c:
        if k in dm:
            cnt_all[k] += 1
            if f == 10:
                cnt_10[k] += 1
tab = pd.DataFrame({"superclass": pd.Series(dm), "all": pd.Series(cnt_all), "fold10": pd.Series(cnt_10)}).fillna(0)
tab = tab.sort_values("all", ascending=False)
tab.index.name = "code"
R.t(tab)
R.save()
