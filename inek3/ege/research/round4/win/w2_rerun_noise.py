"""Agent W r4: how far a jury rerun (3 seeds) of base/ours can land from our reported 3-seed mean, from the per-row
differences between two byte-identical greedy runs (image vs shuffled re-keyed). Read-only. python3 -I w2_rerun_noise.py"""
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import FILES, runs, table, SUP, RHY
for m in FILES:
    ids, r1, r2 = runs(m)
    a, b = table(ids, r1), table(ids, [p if p is not None else r1[k] for k, p in enumerate(r2)])
    n = len(ids)
    dJ = a["J"] - b["J"]
    # sd of one run's mean Jaccard ~ sqrt(var(dJ)/2/n); diff of two 3-run means ~ sqrt(var(dJ)/3/n)
    sd1 = np.sqrt(dJ.var() / 2 / n); sd3 = np.sqrt(dJ.var() / 3 / n)
    rows_changed = int((dJ != 0).sum())
    dflip = (a["D"] != b["D"]).sum(axis=0)
    hv = ~np.isnan(a["hr_p"]) & ~np.isnan(b["hr_p"])
    print(f"{m:6s} rows with different Jaccard {rows_changed:3d}/{n}; SD(one run mean J) {sd1:.4f}; "
          f"SD(3-seed mean, ours - jury) {sd3:.4f} -> 95% band +/-{1.96*sd3:.3f}; per-class decision flips {dict(zip(['SR','AFIB','STACH','SBRAD','NORM','MI','STTC','CD','HYP'], dflip.tolist()))}; "
          f"HR identical {int((a['hr_p'][hv]==b['hr_p'][hv]).sum())}/{int(hv.sum())}")
