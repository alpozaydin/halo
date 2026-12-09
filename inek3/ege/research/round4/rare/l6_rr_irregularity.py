"""L6: is a 12SL-derived 'RR irregularity' value a usable intermediate target for AFIB? Coefficient of variation
CV = RR_StdDev_Global / RR_Mean_Global (PTB-XL+ unig_features.csv, Uni-G algorithm; the 12SL table has no RR SD). AUROC of CV for PTB-XL AFIB vs not, folds 1-8
eligible; share above cuts for AFIB, SR, SARRH-only, records with PVC/PAC codes. Also: R's AFIB sensitivity by 12SL HR band.
Usage: python3 -I l6_rr_irregularity.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common4 as c  # noqa: E402

cv = {}
with open(c.PTBXL_PLUS / "unig_features.csv", newline="") as f:  # only the Uni-G table has RR_StdDev_Global
    for r in csv.DictReader(f):
        try:
            m, s = float(r["RR_Mean_Global"]), float(r["RR_StdDev_Global"])
        except ValueError:
            continue
        if m > 0:
            cv[int(float(r["ecg_id"]))] = s / m
recs = c.records_by_id()
codes = c.scp_codes()
el = [r for r in recs.values() if r.fold <= 8 and r.superclasses and r.heart_rate is not None and r.ecg_id in cv]
y = np.array([("AFIB" in r.rhythms) for r in el])
x = np.array([cv[r.ecg_id] for r in el])
print(f"folds 1-8 eligible with RR stats: {len(el)}; AFIB {y.sum()}")
print(f"AUROC of RR CV for AFIB: {c.alp_metrics.macro_auroc(y[:, None].astype(int), x[:, None]):.3f}")
groups = {
    "AFIB": [r for r in el if "AFIB" in r.rhythms],
    "SR (PTB-XL)": [r for r in el if "SR" in r.rhythms],
    "SR without PVC/PAC/SARRH": [r for r in el if "SR" in r.rhythms and not ({"PVC", "PAC", "SARRH", "SVPB", "VPB"} & set(codes[r.ecg_id]))],
    "PVC or PAC code": [r for r in el if {"PVC", "PAC"} & set(codes[r.ecg_id])],
    "SARRH": [r for r in el if "SARRH" in codes[r.ecg_id]],
    "STACH": [r for r in el if "STACH" in r.rhythms],
}
for cut in (0.6, 0.8, 1.0, 1.2):  # units of the Uni-G SD column are not ms-consistent with RR_Mean (ratio medians ~0.2 SR, ~1.9 AFIB); AUROC is scale-free
    print(f"  CV > {cut:.2f}: " + "; ".join(f"{k} {np.mean([cv[r.ecg_id] > cut for r in g]):.2f} (n={len(g)})" for k, g in groups.items()))
for name, g in groups.items():
    v = np.array([cv[r.ecg_id] for r in g])
    print(f"  {name:28s} CV quantiles 10/50/90: {np.quantile(v, [.1, .5, .9]).round(3)}")

print("\nR, fold-9 val: AFIB sensitivity (own line) by 12SL HR band; and by RR CV")
for v in ("clean", "photo"):
    pairs = [(a, p) for a, p in c.joined("R", "image", v) if "AFIB" in a["rhythms"]]
    for lo, hi in ((0, 90), (90, 400)):
        g = [p for a, p in pairs if lo <= a["heart_rate"] < hi]
        print(f"  {v} HR [{lo},{hi}): {sum(bool(p['statements']['AFIB']) for p in g)}/{len(g)}")
    g_ok = [(a, p) for a, p in pairs if a["ecg_id"] in cv]
    for lo, hi in ((0, 1.0), (1.0, 99)):
        g = [p for a, p in g_ok if lo <= cv[a["ecg_id"]] < hi]
        print(f"  {v} CV [{lo},{hi}): {sum(bool(p['statements']['AFIB']) for p in g)}/{len(g)}")
    neg = [(a, p) for a, p in c.joined("R", "image", v) if "AFIB" not in a["rhythms"]]
    fp = [a for a, p in neg if p["statements"]["AFIB"]]
    print(f"  {v} AFIB false positives: {len(fp)}; their 12SL HR median {np.median([a['heart_rate'] for a in fp]):.0f}; "
          f"rhythms {sorted(sum([a['rhythms'] for a in fp], []))}")
