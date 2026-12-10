"""Warm per-item timing per severity, 8-process throughput, and the abstain-label distribution per severity.
Usage: python -I exp_throughput.py <kit_dir> <record_dir> <out_dir>"""
import os, sys, json, time, glob
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_render as er
KIT, REC, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
recs = sorted(p[:-4] for p in glob.glob(f"{REC}/*_hr.hea"))

def one(args):
    rec, seed, sev, cap = args
    t0 = time.perf_counter()
    img, info = er.make_item(KIT, rec, seed, sev, cap)
    return time.perf_counter() - t0, info

if __name__ == "__main__":
    res = {}
    one((recs[0], 0, "clean", 2048))  # warm-up (imports)
    for sev in er.SEVERITY:
        ts = [one((recs[i % len(recs)], 100 + i, sev, 2048))[0] for i in range(6)]
        res[f"single-process warm s/item [{sev}]"] = dict(mean=round(float(np.mean(ts)), 3), max=round(float(np.max(ts)), 3))
    jobs = [(recs[i % len(recs)], 1000 + i, "mild", 2048) for i in range(48)]
    for procs in (4, 8):
        t0 = time.perf_counter()
        with Pool(procs) as p:
            out = p.map(one, jobs)
        wall = time.perf_counter() - t0
        res[f"{procs} procs: 48 mild items"] = dict(wall_s=round(wall, 1), items_per_s=round(48 / wall, 2),
                                                   cpu_s_per_item=round(procs * wall / 48, 2))
    # abstain distribution: 40 seeds x 6 records per severity = 240 items each (8 procs)
    dist = {}
    with Pool(8) as p:
        for sev in ["mild", "hard", "unreadable"]:
            infos = [i for _, i in p.map(one, [(recs[k % len(recs)], 5000 + k, sev, 2048) for k in range(240)])]
            n = len(infos)
            dist[sev] = dict(n=n, rate_ok=round(sum(i["rate_ok"] for i in infos) / n, 3),
                             rhythm_ok=round(sum(i["rhythm_ok"] for i in infos) / n, 3),
                             diagnosis_ok=round(sum(i["diagnosis_ok"] for i in infos) / n, 3),
                             all_unreadable=round(sum("all" in i["reasons"] for i in infos) / n, 3),
                             eff_px_per_mm_median=round(float(np.median([i["eff_px_per_mm"] for i in infos])), 2))
    res["abstain_distribution"] = dist
    print(json.dumps(res, indent=1))
