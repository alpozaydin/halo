"""Agent W r4: no-information floors of each candidate headline metric on fold 9 (n=500, clean labels): constant
answers that need no image. A headline metric should put base above these floors or make them obvious. Read-only."""
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import FILES, load, table, metrics, STATEMENTS
ps = sorted([p for p in load("base") if p["condition"] == "image" and p["variant"] == "clean"], key=lambda p: p["ecg_id"])
ids = [p["ecg_id"] for p in ps]
t = table(ids, ps)
T = t["T"]
def const(yes, hr=None):
    import copy
    d = copy.deepcopy(t)
    v = np.array([n in yes for n in STATEMENTS], int)
    d["D"] = np.tile(v, (len(ids), 1)); d["S"] = d["D"].astype(float)
    from common import alp_metrics
    sup = {"NORM", "MI", "STTC", "CD", "HYP"} & set(yes)
    d["J"] = np.array([alp_metrics.jaccard({c for c, x in zip(["NORM","MI","STTC","CD","HYP"], row) if x}, sup)
                       for row in T[:, [STATEMENTS.index(c) for c in ["NORM","MI","STTC","CD","HYP"]]]])
    if hr is not None:
        d["hr_p"] = np.full(len(ids), float(hr))
    return metrics(d)
med = float(np.nanmedian(t["hr_t"]))
cases = {
    "always SR+NORM, HR=median": const({"SR", "NORM"}, med),
    "always SR+STTC (R on blank)": const({"SR", "STTC"}, 60),
    "all yes": const(set(STATEMENTS)),
    "all no (base on blank)": const(set()),
}
keys = ["jaccard", "sup_f1", "rhy_f1", "sup_auroc", "rhy_auroc", "macro_bal_acc9", "mean_sens9", "hr_mae"]
print(f"{'floor':30s}" + "".join(f"{k:>15s}" for k in keys))
for name, r in cases.items():
    print(f"{name:30s}" + "".join(f"{r[k]:15.3f}" for k in keys))
print(f"median true HR {med:.1f}")
for m in FILES:
    ps = sorted([p for p in load(m) if p["condition"] == "image" and p["variant"] == "clean"], key=lambda p: p["ecg_id"])
    r = metrics(table([p["ecg_id"] for p in ps], ps))
    print(f"{m:30s}" + "".join(f"{r[k]:15.3f}" for k in keys))
