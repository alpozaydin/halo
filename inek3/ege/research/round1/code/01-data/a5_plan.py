"""Q5: build concrete train / val / test manifests from the measured distribution.

Writes:
  out/manifest_{train,val,test}.csv  (ecg_id, strat_fold, task, label, render_idx, seed)
  out/a5_plan.md                     composition tables with unique-record counts and reuse factors

Rules (all derived from a1-a4; see research/01-data.md for the reasoning):
  * Superclass single label  = STRICT single: exactly one superclass among ALL diagnostic codes
    (any likelihood) and the strongest code of that class has likelihood >= 50
    (diagnostic likelihood 0 = 208 NST_/4 DIG/1 LNGQT affirmative statements, treated as 100).
  * Multi-label superclass   = class present if any code >= 50; class with only codes < 50 is
    'uncertain' -> masked (not scored) in test, dropped from the target in train.
  * Rhythm label             = exactly one PTB-XL rhythm code, with HR consistent on BOTH 12SL and
    Uni-G (SR 60-100, STACH >100, SBRAD <60). AFIB as labelled.
    Train only: SR-only records with HR < 58 on both algorithms AND GE 12SL 'sinus bradycardia'
    are relabelled SBRAD; SR-only records with HR outside 60-100 are otherwise dropped.
  * HR target                = round(mean(12SL VentRate, Uni-G ventricular rate)), only if |diff| <= 5.
  * Test excludes electrodes_problems and burst_noise records; NORM test items must be SR-only.
  * Reuse cap PER TASK: a record appears at most 4 times within one train task (each a different render seed/style);
    cross-task totals are measured and reported in a5_plan.md.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common import SUPERS, args, load_ptbxl, diag_map, load_plus, Report

ptbxl_dir, plus_dir, out_dir = args()
df, st = load_ptbxl(ptbxl_dir)
dm = diag_map(st)
R = Report(out_dir, "a5_plan.md")
rng = np.random.default_rng(20261208)
REUSE_CAP = 4

# ---------- labels
def class_lik(codes):
    cls = {}
    for c, v in codes.items():
        if c in dm:
            v = 100.0 if v == 0 else v
            cls[dm[c]] = max(cls.get(dm[c], -1.0), v)
    return cls

cl = df.scp.apply(class_lik)
single50 = cl.apply(lambda d: next(iter(d)) if len(d) == 1 and max(d.values()) >= 50 else None)
present50 = cl.apply(lambda d: frozenset(k for k, v in d.items() if v >= 50))
uncertain = cl.apply(lambda d: frozenset(k for k, v in d.items() if v < 50))

RHY = ["SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"]
rh = df.scp.apply(lambda c: frozenset(k for k in c if k in RHY))
one_rh = rh.apply(lambda x: next(iter(x)) if len(x) == 1 else None)

sl = load_plus(plus_dir, "12sl", ["HR_Ventr_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_IntBazett_Global", "R_AxisFrontal_Global"]).reindex(df.index)
ug = load_plus(plus_dir, "unig", ["HR_Ventr_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_IntBazett_Global", "QRS_AxisFront_Global"]).reindex(df.index)
import ast
s12 = pd.read_csv(os.path.join(plus_dir, "12sl_statements.csv"), index_col="ecg_id").statements.apply(lambda x: frozenset(ast.literal_eval(x))).reindex(df.index)
h1, h2 = sl.HR_Ventr_Global, ug.HR_Ventr_Global

rhythm = pd.Series(None, index=df.index, dtype=object)
rhythm[(one_rh == "SR") & h1.between(60, 100) & h2.between(60, 100)] = "SR"
rhythm[(one_rh == "STACH") & (h1 > 100) & (h2 > 100)] = "STACH"
rhythm[(one_rh == "SBRAD") & (h1 < 60) & (h2 < 60)] = "SBRAD"
rhythm[one_rh == "AFIB"] = "AFIB"
relabel_sb = (one_rh == "SR") & (h1 < 58) & (h2 < 58) & s12.apply(lambda x: isinstance(x, frozenset) and bool(x & {"SBRAD", "MSBRAD"}))

hr_ok = (h1 - h2).abs() <= 5
hr_val = ((h1 + h2) / 2).round()

noisy_bad = df.electrodes_problems.notna() | df.burst_noise.notna()
train_m = df.strat_fold <= 8
val_m = df.strat_fold == 9
test_m = df.strat_fold == 10

rows = []
def add(ids, task, labels, split, reps=None):
    for i in ids:
        n = 1 if reps is None else reps[i]
        for r in range(n):
            rows.append((i, int(df.strat_fold[i]), split, task, labels[i], r))

def balanced_draw(pool_by_class, per_class, cap=REUSE_CAP):
    """Return {ecg_id: n_renders} hitting per_class rows per class, unique first, then reuse up to cap."""
    out = {}
    for k, ids in pool_by_class.items():
        ids = np.array(sorted(ids))
        rng.shuffle(ids)
        need = per_class
        if len(ids) >= need:
            for i in ids[:need]:
                out[i] = 1
        else:
            reps = min(cap, int(np.ceil(need / max(len(ids), 1))))
            base = need // len(ids)
            extra = need - base * len(ids)
            for j, i in enumerate(ids):
                out[i] = min(cap, base + (1 if j < extra else 0))
    return out

# ================= TRAIN (folds 1-8) =================
# T-a single-label diagnosis MCQ, 1,000 rows / class
pool = {k: df.index[train_m & (single50 == k) & ~((k == "NORM") & rh.apply(lambda x: "AFIB" in x or "AFLT" in x or "PACE" in x))] for k in SUPERS}
reps = balanced_draw(pool, 1000)
add(list(reps), "dx_single", single50, "train", reps)

# T-b multi-label diagnosis, 5,000 rows, oversample records containing HYP / >=2 classes
cand = df.index[train_m & (present50.apply(len) >= 1)]
w = np.array([1.0 + 2.0 * ("HYP" in present50[i]) + 1.0 * (len(present50[i]) >= 2) for i in cand])
pick = rng.choice(cand, size=5000, replace=False, p=w / w.sum())
add(pick, "dx_multi", present50.apply(lambda x: "+".join(sorted(x))), "train")

# T-c rhythm 4-class MCQ, 1,250 rows / class; SBRAD pool includes relabelled SR (train only)
rlab_train = rhythm.copy(); rlab_train[relabel_sb] = "SBRAD"
pool = {k: df.index[train_m & (rlab_train == k)] for k in ["SR", "AFIB", "STACH"]}
reps = balanced_draw(pool, 1250)
# SBRAD: every original PTB-XL SBRAD record twice first, then fill with relabelled SR records
orig_sb = df.index[train_m & (rhythm == "SBRAD")]
rel_sb = np.array(sorted(df.index[train_m & relabel_sb])); rng.shuffle(rel_sb)
for i in orig_sb:
    reps[i] = 2
for i in rel_sb[: max(0, 1250 - 2 * len(orig_sb))]:
    reps[i] = 1
add(list(reps), "rhythm", rlab_train, "train", reps)

# T-d heart rate numeric, 2,500 rows, stratified by HR bin (flat over 7 bins where possible)
bins = pd.cut(hr_val, [0, 50, 60, 80, 100, 120, 150, 400], right=False)
cand = df.index[train_m & hr_ok & (df.pacemaker.isna())]
per_bin = {b: df.index.intersection(cand)[bins[cand] == b] for b in bins.cat.categories}
reps = balanced_draw({str(b): ids for b, ids in per_bin.items()}, 2500 // 7, cap=2)
add(list(reps), "hr", hr_val.astype("Int64").astype(str), "train", reps)

# T-e intervals / axis (optional), 1,500 rows: PR (sinus only, 12SL PR>0, algos within 20 ms), QRS, QTc-Bazett, axis category
sinus = rh.apply(lambda x: bool(x) and x <= {"SR", "SBRAD", "STACH", "SARRH"})
pr_ok = sinus & (sl.PR_Int_Global > 0) & ((sl.PR_Int_Global - ug.PR_Int_Global).abs() <= 20)
qrs_ok = (sl.QRS_Dur_Global - ug.QRS_Dur_Global).abs() <= 12
qtc_ok = (sl.QT_IntBazett_Global - ug.QT_IntBazett_Global).abs() <= 20
wrap = lambda d: (d + 180) % 360 - 180
ax_ok = wrap(sl.R_AxisFrontal_Global - ug.QRS_AxisFront_Global).abs() <= 15
ax = wrap(ug.QRS_AxisFront_Global)
axcat = pd.Series(np.select([ax.between(-30, 90), ax.between(-90, -30.0001), ax.between(90.0001, 180)], ["normal", "left", "right"], "extreme"), index=df.index)
for task, ok, lab, n in [("pr", pr_ok, ((sl.PR_Int_Global + ug.PR_Int_Global) / 2).round(-1), 400),
                         ("qrs", qrs_ok, ((sl.QRS_Dur_Global + ug.QRS_Dur_Global) / 2).round(-1), 400),
                         ("qtc", qtc_ok, ((sl.QT_IntBazett_Global + ug.QT_IntBazett_Global) / 2).round(-1), 300),
                         ]:
    ids = df.index[train_m & ok]
    ids = rng.choice(ids, size=n, replace=False)
    add(ids, task, lab.astype(str), "train")
# axis category, balanced-ish: normal 150 / left 150 / right 150 / extreme all (<=40)
for k, n in [("normal", 150), ("left", 150), ("right", 150), ("extreme", 40)]:
    ids = df.index[train_m & ax_ok & (axcat == k)]
    ids = rng.choice(ids, size=min(n, len(ids)), replace=False)
    add(ids, "axis", axcat, "train")

# ================= VAL (fold 9) and TEST (fold 10) =================
def eval_sets(m, split, cap_dx, cap_rh, n_hr):
    clean = m & ~noisy_bad
    # headline single-label diagnosis; NORM items must be SR-only rhythm
    for k in SUPERS:
        ids = df.index[clean & (single50 == k) & ((k != "NORM") | (one_rh == "SR"))]
        ids = np.array(sorted(ids)); rng.shuffle(ids)
        add(ids[:cap_dx], "dx_single", single50, split)
    # multi-label: every clean record with >=1 class at >=50 (uncertain classes masked at scoring)
    ids = df.index[clean & (present50.apply(len) >= 1)]
    add(ids, "dx_multi", present50.apply(lambda x: "+".join(sorted(x))) + "|mask:" + uncertain.apply(lambda x: "+".join(sorted(x))), split)
    # rhythm 4-class
    for k in ["SR", "AFIB", "STACH", "SBRAD"]:
        ids = np.array(sorted(df.index[clean & (rhythm == k)])); rng.shuffle(ids)
        add(ids[:cap_rh], "rhythm", rhythm, split)
    # HR numeric
    ids = df.index[clean & hr_ok & df.pacemaker.isna()]
    b = bins[ids]
    take = []
    for cat in bins.cat.categories:
        cid = np.array(sorted(ids[b == cat])); rng.shuffle(cid)
        take += list(cid[: n_hr // 7 + 1])
    add(take, "hr", hr_val.astype("Int64").astype(str), split)

eval_sets(val_m, "val", 100, 75, 140)
eval_sets(test_m, "test", 200, 150, 280)

man = pd.DataFrame(rows, columns=["ecg_id", "strat_fold", "split", "task", "label", "render_idx"])
man["seed"] = rng.integers(0, 2**31 - 1, size=len(man))
for sp in ["train", "val", "test"]:
    man[man.split == sp].to_csv(os.path.join(out_dir, f"manifest_{sp}.csv"), index=False)

# sanity: no patient overlap between splits
pid = df.patient_id
pats = {sp: set(pid[man.ecg_id[man.split == sp]]) for sp in ["train", "val", "test"]}
R.h("Leakage check")
R.p(f"patient overlap train&val {len(pats['train'] & pats['val'])}, train&test {len(pats['train'] & pats['test'])}, val&test {len(pats['val'] & pats['test'])}")

R.h("Composition (rows / unique records / max renders per record)")
g = man.groupby(["split", "task"]).agg(rows=("ecg_id", "size"), unique_records=("ecg_id", "nunique"))
g["max_renders"] = man.groupby(["split", "task", "ecg_id"]).size().groupby(level=[0, 1]).max()
R.t(g.reset_index().set_index("split"))
R.h("Per-label rows", 3)
lab_short = man.label.where(~man.task.isin(["hr", "pr", "qrs", "qtc", "dx_multi"]), "(numeric/multi)")
t = man.assign(lab=lab_short).groupby(["split", "task", "lab"]).agg(rows=("ecg_id", "size"), unique=("ecg_id", "nunique")).reset_index()
R.t(t.set_index("split"))
R.h("HR bins in each split", 3)
hm = man[man.task == "hr"].copy()
hm["bin"] = pd.cut(hm.label.astype(float), [0, 50, 60, 80, 100, 120, 150, 400], right=False).astype(str)
R.t(hm.groupby(["bin", "split"]).size().unstack(fill_value=0))
R.h("Multi-label test: class prevalence and masked (uncertain) labels", 3)
mt = man[(man.split == "test") & (man.task == "dx_multi")]
R.p(f"records {len(mt)}; per class present: " + str({k: int(mt.label.str.split('|').str[0].str.contains(k).sum()) for k in SUPERS}) +
    "; masked: " + str({k: int(mt.label.str.split('mask:').str[1].str.contains(k).sum()) for k in SUPERS}))

# cross-task reuse of records in train
R.h("Cross-task record reuse in train")
tr = man[man.split == "train"]
per = tr.groupby("ecg_id").size()
R.p(f"rows per unique train record: max {per.max()}, distribution {per.value_counts().sort_index().to_dict()}")
hyp_ids = tr.ecg_id[(tr.task == "dx_single") & (tr.label == "HYP")].unique()
R.p(f"single-HYP train records ({len(hyp_ids)}): total rows per record max {per[hyp_ids].max()}, mean {per[hyp_ids].mean():.2f}")
sb = tr[(tr.task == "rhythm") & (tr.label == "SBRAD")]
R.p(f"train SBRAD rows {len(sb)}: from original PTB-XL SBRAD {sb.ecg_id.isin(orig_sb).sum()} rows ({sb.ecg_id[sb.ecg_id.isin(orig_sb)].nunique()} records), "
    f"from SR->SBRAD relabel {(~sb.ecg_id.isin(orig_sb)).sum()} rows")

# Expected precision of headline metrics (binomial, p=0.4 and 0.6)
R.h("Expected 95% CI half-width of headline metrics (normal approx.)")
for split, task in [(sp, tk) for sp in ["val", "test"] for tk in ["dx_single", "rhythm"]]:
    tt = man[(man.split == split) & (man.task == task)]
    n_k = tt.label.value_counts()
    K = len(n_k)
    for p in [0.4, 0.6]:
        se_macro = np.sqrt((p * (1 - p) / n_k).sum()) / K
        se_bal = np.sqrt(p * (1 - p) / (K * n_k.min()))
        R.p(f"{split} {task}: n per class {n_k.to_dict()}; p={p}: macro-recall ±{1.96*se_macro*100:.1f} pts; "
            f"equal-n subset ({n_k.min()}/class, n={K*n_k.min()}) accuracy ±{1.96*se_bal*100:.1f} pts")
R.save()
print(g)
