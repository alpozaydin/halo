import sys, collections
from pathlib import Path
sys.path.insert(0, "/Users/egemert/Developer/halo-competition/team-repos/halo-private")
from inek3.ecg.labels import load_records, load_heart_rates, SPLIT_FOLDS
S = Path("/private/tmp/claude-501/s/393081859589/scratchpad")
ptb = S / "dl-ptbxl-meta"
for col in ("HR_Ventr_Global", "HR__Global"):
    hr = load_heart_rates(S / "dl-ptbxlplus/12sl_features.csv", col)
    recs = load_records(ptb, hr)
    print("column", col, "non-empty rates:", len(hr))
    for split, folds in SPLIT_FOLDS.items():
        inf = [r for r in recs if r.fold in folds]
        withsc = [r for r in inf if r.superclasses]
        drop = [r for r in withsc if r.heart_rate is None]
        afib_drop = [r for r in drop if "AFIB" in r.rhythms]
        paced = [r for r in drop if r.pacemaker]
        print(f"  {split}: records {len(inf)}, with superclass {len(withsc)}, dropped for HR None {len(drop)} (AFIB {afib_drop.__len__()}, pacemaker {len(paced)}), kept {len(withsc)-len(drop)}")
recs = load_records(ptb)
print("no-superclass records per split:", {s: sum(1 for r in recs if r.fold in f and not r.superclasses) for s, f in SPLIT_FOLDS.items()})
# unig for comparison
hu = load_heart_rates(S / "dl-ptbxlplus/unig_features.csv", "HR_Ventr_Global")
h12 = load_heart_rates(S / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
both = [k for k in h12 if k in hu]
import statistics
d = [abs(h12[k]-hu[k]) for k in both]
print("12SL vs UniG |diff|: n", len(d), "median", statistics.median(d), ">5bpm", sum(x>5 for x in d), ">10bpm", sum(x>10 for x in d))
rec_by = {r.ecg_id: r for r in recs}
for name in ("AFIB","SR","STACH","SBRAD"):
    dd=[abs(h12[k]-hu[k]) for k in both if name in rec_by[k].rhythms]
    print(f"  {name}: n {len(dd)} median {statistics.median(dd):.1f} >5 {sum(x>5 for x in dd)} >10 {sum(x>10 for x in dd)}")
# rhythm vs 12SL rate consistency on fold 10
f10=[r for r in recs if r.fold==10 and r.superclasses and r.ecg_id in h12]
for name,cond in (("SR",lambda h:60<=h<=100),("STACH",lambda h:h>100),("SBRAD",lambda h:h<60)):
    xs=[h12[r.ecg_id] for r in f10 if name in r.rhythms]
    print(f"fold10 {name}: n {len(xs)} consistent-with-rate {sum(cond(h) for h in xs)}")
