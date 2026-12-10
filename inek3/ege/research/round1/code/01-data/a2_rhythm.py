"""Q2: rhythm statements per fold, overlap/conflicts, STACH/SBRAD vs measured HR,
12SL vs Uni-G HR agreement, PTB-XL rhythm label vs GE 12SL machine rhythm statement."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, itertools
import numpy as np
import pandas as pd
from common import RHYTHMS, args, load_ptbxl, load_plus, load_12sl_statements, Report

ptbxl_dir, plus_dir, out_dir = args()
df, st = load_ptbxl(ptbxl_dir)
R = Report(out_dir, "a2_rhythm.md")
folds = list(range(1, 11))
rh = df.scp.apply(lambda c: frozenset(k for k in c if k in RHYTHMS))
nrh = rh.apply(len)

R.h("Rhythm statement counts per fold (any likelihood; rhythm codes carry likelihood 0 in 20,731/21,174 cases)")
rows = {}
for f in folds:
    m = df.strat_fold == f
    r = {k: int(rh[m].apply(lambda x: k in x).sum()) for k in RHYTHMS}
    r["no_rhythm"] = int((nrh[m] == 0).sum())
    r["one"] = int((nrh[m] == 1).sum())
    r["two_plus"] = int((nrh[m] >= 2).sum())
    rows[f] = r
tab = pd.DataFrame(rows).T
tab.loc["total"] = tab.sum()
tab.index.name = "fold"
R.t(tab)

R.h("Rhythm co-occurrence (records carrying both codes, all folds)")
co = pd.DataFrame(0, index=RHYTHMS, columns=RHYTHMS)
for x in rh:
    for a in x:
        for b in x:
            co.loc[a, b] += 1
co.index.name = "code"
R.t(co)
R.h("Multi-rhythm combinations", 3)
comb = rh[nrh >= 2].apply(lambda x: "+".join(sorted(x))).value_counts()
R.t(comb.to_frame("records"))

# ---- measured HR
c12 = load_plus(plus_dir, "12sl", ["HR_Ventr_Global", "HR_Atrial_Global", "RR_Mean_Global", "HR__Global", "QRS_Count_Global"])
cug = load_plus(plus_dir, "unig", ["HR__Global", "HR_Ventr_Global", "HR_Sinus_Global", "RR_Mean_Global", "RR_StdDev_Global", "HR_Var_Global", "P_Found_Global"])
c12.columns = ["12sl_" + c for c in c12.columns]
cug.columns = ["unig_" + c for c in cug.columns]
hr = df[["strat_fold"]].join(c12).join(cug)
R.h("Feature coverage")
R.p(f"PTB-XL records {len(df)}; 12SL rows {len(c12)}; Uni-G rows {len(cug)}")
R.p("non-null per column: " + str(hr.notna().sum().to_dict()))
R.p("describe:\n```\n" + hr.drop(columns="strat_fold").describe().round(1).to_string() + "\n```")

a = hr["12sl_HR_Ventr_Global"]; b = hr["unig_HR_Ventr_Global"]; g = hr["unig_HR__Global"]
both = a.notna() & b.notna()
d = (a - b)[both]
R.h("12SL VentRate vs Uni-G ventricular rate agreement")
R.p(f"n={both.sum()}; mean diff (12SL-UniG) {d.mean():.2f} bpm; MAE {d.abs().mean():.2f}; median |d| {d.abs().median():.1f}; "
    f"|d|<=2: {(d.abs()<=2).mean():.1%}; <=5: {(d.abs()<=5).mean():.1%}; <=10: {(d.abs()<=10).mean():.1%}; >20: {(d.abs()>20).sum()} records; "
    f"Pearson r {np.corrcoef(a[both], b[both])[0,1]:.4f}")
bb = a.notna() & g.notna(); dg = (a - g)[bb]
R.p(f"12SL VentRate vs Uni-G HR__Global (beat-to-beat display HR): n={bb.sum()}; MAE {dg.abs().mean():.2f}; |d|<=5: {(dg.abs()<=5).mean():.1%}; <=10: {(dg.abs()<=10).mean():.1%}")
# by rhythm class
rows = {}
for k in ["SR", "AFIB", "STACH", "SBRAD", "SARRH", "AFLT", "PACE"]:
    m = both & rh.apply(lambda x, k=k: k in x)
    dk = (a - b)[m]
    rows[k] = {"n": int(m.sum()), "MAE": dk.abs().mean(), "|d|<=5 %": 100 * (dk.abs() <= 5).mean(), "|d|<=10 %": 100 * (dk.abs() <= 10).mean(), ">20 n": int((dk.abs() > 20).sum())}
t = pd.DataFrame(rows).T; t.index.name = "rhythm"
R.p("Agreement by PTB-XL rhythm label:")
R.t(t)

# ---- STACH / SBRAD / SR vs HR thresholds
def zone(v):
    if np.isnan(v):
        return "missing"
    if v < 60:
        return "<60"
    if v <= 100:
        return "60-100"
    return ">100"

R.h("Rhythm label vs measured ventricular rate (zones <60 / 60-100 / >100)")
for src, s in [("12SL VentRate", a), ("Uni-G HR_Ventr", b)]:
    rows = {}
    for k in ["SR", "STACH", "SBRAD", "AFIB", "AFLT", "SARRH", "PACE"]:
        m = rh.apply(lambda x, k=k: k in x)
        z = s[m].apply(zone).value_counts()
        rows[k] = {zz: int(z.get(zz, 0)) for zz in ["<60", "60-100", ">100", "missing"]}
        rows[k]["n"] = int(m.sum())
    t = pd.DataFrame(rows).T; t.index.name = src
    R.p(f"**{src}**")
    R.t(t)

R.h("STACH / SBRAD agreement with HR, both algorithms", 3)
for k, cond in [("STACH", lambda v: v > 100), ("SBRAD", lambda v: v < 60)]:
    m = rh.apply(lambda x, k=k: k in x)
    ok12 = a[m].apply(cond); okug = b[m].apply(cond)
    R.p(f"{k}: n={m.sum()}; agrees with 12SL {ok12.mean():.1%}; with Uni-G {okug.mean():.1%}; with both {(ok12 & okug).mean():.1%}; with neither {(~ok12 & ~okug).mean():.1%}")
    # near-threshold mass
    if k == "STACH":
        R.p(f"  STACH 12SL rate 95-100 (borderline): {((a[m]>=95)&(a[m]<=100)).sum()}; <95: {(a[m]<95).sum()}")
    else:
        R.p(f"  SBRAD 12SL rate 60-65 (borderline): {((a[m]>=60)&(a[m]<=65)).sum()}; >65: {(a[m]>65).sum()}")
# SR-only records outside 60-100
sr_only = rh.apply(lambda x: x == frozenset({"SR"}))
for src, s in [("12SL", a), ("Uni-G", b)]:
    z = s[sr_only].apply(zone).value_counts()
    R.p(f"SR-only records (n={sr_only.sum()}) by {src} rate: " + str(z.to_dict()))
both_out = sr_only & (((a > 100) & (b > 100)) | ((a < 60) & (b < 60)))
R.p(f"SR-only records where BOTH algorithms say >100 or <60 (i.e. SR label but rate says STACH/SBRAD): {both_out.sum()} "
    f"(>100: {(sr_only & (a>100) & (b>100)).sum()}, <60: {(sr_only & (a<60) & (b<60)).sum()})")

# ---- PTB-XL rhythm vs GE 12SL machine rhythm statement
s12 = load_12sl_statements(plus_dir).reindex(df.index)
R.h("PTB-XL rhythm label vs GE 12SL machine statements (PTB-XL+ labels/12sl_statements.csv)")
probe = {"AFIB": ["AFIB"], "AFLT": ["FLUT"], "STACH": ["STACH"], "SBRAD": ["SBRAD", "MSBRAD"],
         "SARRH": ["SAR", "MSAR"], "SR": ["NSR"], "PACE": [c for c in ["PACED", "AVPACE", "VPACE", "APACE", "PACE", "DDD", "VPC"]]}
allcodes = collections.Counter(); [allcodes.update(x) for x in s12.dropna()]
pace_like = [c for c in allcodes if "PAC" in c and c not in ("PAC",)]
R.p("12SL codes containing 'PAC' (pacing candidates): " + str({c: allcodes[c] for c in pace_like}))
R.p("12SL codes with FLUT/AFIB/BRAD/TACH/AR: " + str({c: n for c, n in allcodes.items() if any(s in c for s in ["FLUT", "AFIB", "BRAD", "TACH", "SAR", "NSR", "SRTH", "JUNCT", "EAR", "IRREG", "AFL"])}))

def sl_rhythm(x):
    if not isinstance(x, frozenset):
        return "missing"
    if x & {"APR", "VPR", "ASVPR", "AVDPR"}:
        return "PACED"
    if "FLUT" in x:
        return "AFLT"
    if "AFIB" in x:
        return "AFIB"
    if x & {"STACH"}:
        return "STACH"
    if x & {"SBRAD", "MSBRAD"}:
        return "SBRAD"
    if x & {"NSR", "SRTH"}:
        return "SR(+SAR)" if x & {"SAR", "MSAR"} else "SR"
    if x & {"SVT", "WQTACH", "JTACH", "EATACH"}:
        return "other_tachy"
    if x & {"JUNCT-R", "EAR", "EABRAD", "JUNBRAD", "UR", "IRREG"}:
        return "other"
    return "no_rhythm_stmt"

slr = s12.apply(sl_rhythm)
ptb_primary = rh.apply(lambda x: "+".join(sorted(x)) if len(x) != 1 else next(iter(x)))
ptb_primary[rh.apply(len) == 0] = "(none)"
keep = ["SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "AFLT", "SVARR", "BIGU", "(none)"]
ct = pd.crosstab(ptb_primary.where(ptb_primary.isin(keep), "other/multi"), slr)
ct.index.name = "PTB-XL rhythm \\ 12SL"
R.p("Cross-tab of PTB-XL rhythm (single-code records; multi-code collapsed to other/multi) vs a 12SL primary-rhythm derived from its statements "
    "(PACED=APR/VPR/ASVPR/AVDPR; AFLT=FLUT; SBRAD=SBRAD/MSBRAD; SR(+SAR)=NSR/SRTH with SAR/MSAR). Note 12SL STACH/SBRAD are rate-driven by construction.")
R.t(ct)
for k, ok in [("SR", {"SR", "SR(+SAR)"}), ("AFIB", {"AFIB", "AFLT"}), ("STACH", {"STACH"}), ("SBRAD", {"SBRAD"}),
              ("SARRH", {"SR(+SAR)", "SBRAD", "STACH"}), ("AFLT", {"AFLT"}), ("PACE", {"PACED"})]:
    m = ptb_primary == k
    R.p(f"- PTB-XL {k}-only (n={m.sum()}): 12SL agrees ({'/'.join(sorted(ok))}) {slr[m].isin(ok).mean():.1%}")
m = ptb_primary == "AFIB"
R.p(f"- PTB-XL AFIB-only: 12SL says AFIB {(slr[m]=='AFIB').mean():.1%}, AFLT {(slr[m]=='AFLT').mean():.1%}, SR/SBRAD/STACH {slr[m].isin(['SR','SR(+SAR)','SBRAD','STACH']).mean():.1%}")
m = ptb_primary == "SR"
R.p(f"- PTB-XL SR-only: 12SL says SBRAD {(slr[m]=='SBRAD').mean():.1%} (n={(slr[m]=='SBRAD').sum()}), STACH {(slr[m]=='STACH').sum()}, AFIB {(slr[m]=='AFIB').sum()}, AFLT {(slr[m]=='AFLT').sum()}, PACED {(slr[m]=='PACED').sum()}")

# RR variability (Uni-G). NOTE: documented unit is ms, but SR median ~200 and HR_Var up to 8640 "bpm"
# do not fit that unit; the scale is unverified, so this is reported only as a relative index.
cv = hr["unig_RR_StdDev_Global"] / hr["unig_RR_Mean_Global"]
R.h("RR variability index (Uni-G RR_StdDev_Global / RR_Mean_Global; RAW units, scale unverified, relative ranking only)", 3)
rows = {}
for k in ["SR", "SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "PACE"]:
    mm = ptb_primary == k
    q = cv[mm].quantile([.1, .25, .5, .75, .9])
    rows[k] = {"n": int(mm.sum()), "p10": q[.1], "p25": q[.25], "median": q[.5], "p75": q[.75], "p90": q[.9]}
t = pd.DataFrame(rows).T; t.index.name = "rhythm"
R.t(t, floatfmt="{:.2f}")
sr_m = ptb_primary == "SR"; af_m = ptb_primary == "AFIB"
thr_sr90 = cv[sr_m].quantile(.9)
R.p(f"AFIB-only records with index below the SR 90th percentile ({thr_sr90:.2f}), i.e. RR as regular as typical SR: "
    f"{(cv[af_m] < thr_sr90).sum()} of {af_m.sum()} (candidates for flutter/mislabel review)")

# clean pools for the 4-class rhythm task
R.h("Single-rhythm pools: all single-code, HR-consistent, and strict (HR-consistent AND GE 12SL statement agrees)")
a12 = a; aug = b
pools = {
    "SR": (ptb_primary == "SR") & a12.between(60, 100) & aug.between(60, 100) & slr.isin(["SR", "SR(+SAR)"]),
    "AFIB": (ptb_primary == "AFIB") & (slr == "AFIB"),
    "STACH": (ptb_primary == "STACH") & (a12 > 100) & (aug > 100) & (slr == "STACH"),
    "SBRAD": (ptb_primary == "SBRAD") & (a12 < 60) & (aug < 60) & (slr == "SBRAD"),
    "SARRH": (ptb_primary == "SARRH") & slr.isin(["SR(+SAR)", "SBRAD", "STACH"]),
    "AFLT": (ptb_primary == "AFLT") & (slr == "AFLT"),
    "PACE": (ptb_primary == "PACE") & (slr == "PACED"),
    "SR->SBRAD (relabel candidate)": (ptb_primary == "SR") & (a12 < 58) & (aug < 58) & (slr == "SBRAD"),
    "SR->STACH (relabel candidate)": (ptb_primary == "SR") & (a12 > 102) & (aug > 102) & (slr == "STACH"),
}
loose_pools = {f"{k} (all single-code)": ptb_primary == k for k in ["SR", "AFIB", "STACH", "SBRAD", "SARRH", "AFLT", "PACE"]}
loose_pools["SR (single-code, HR 60-100 both algos)"] = (ptb_primary == "SR") & a12.between(60, 100) & aug.between(60, 100)
loose_pools["STACH (single-code, HR>100 both)"] = (ptb_primary == "STACH") & (a12 > 100) & (aug > 100)
loose_pools["SBRAD (single-code, HR<60 both)"] = (ptb_primary == "SBRAD") & (a12 < 60) & (aug < 60)
pools = {**loose_pools, **{k + " [strict: +12SL agrees]": v for k, v in pools.items()}}
rows = {}
for k, m in pools.items():
    r = {f"f{f}": int((m & (df.strat_fold == f)).sum()) for f in folds}
    r["folds1-8"] = int((m & (df.strat_fold <= 8)).sum())
    r["total"] = int(m.sum())
    rows[k] = r
t = pd.DataFrame(rows).T; t.index.name = "pool"
R.t(t)
pd.DataFrame({"ptb_rhythm": ptb_primary, "sl12_rhythm": slr, "hr_12sl": a12, "hr_unig": aug, "rr_cv_unig": cv,
              "strat_fold": df.strat_fold}).to_csv(os.path.join(out_dir, "rhythm_table.csv"))
R.save()
