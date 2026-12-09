"""8-process throughput with BLAS/OpenCV threads pinned to 1. Usage: python -I exp_parallel.py <kit> <rec_dir> <procs>"""
import os, sys, glob, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
KIT, REC, P = sys.argv[1], sys.argv[2], int(sys.argv[3])
recs = sorted(p[:-4] for p in glob.glob(f"{REC}/*_hr.hea"))
def init():
    import cv2; cv2.setNumThreads(1)
def one(a):
    import ecg_render as er
    t = time.perf_counter(); er.make_item(KIT, a[0], a[1], "mild", 2048); return time.perf_counter() - t
if __name__ == "__main__":
    jobs = [(recs[i % len(recs)], 2000 + i) for i in range(8 * P)]
    with Pool(P, initializer=init) as p:
        p.map(one, jobs[:P])  # warm-up imports
        t0 = time.perf_counter(); ts = p.map(one, jobs); wall = time.perf_counter() - t0
    print(json.dumps(dict(procs=P, items=len(jobs), wall_s=round(wall, 1), items_per_s=round(len(jobs) / wall, 2),
                          mean_item_s=round(sum(ts) / len(ts), 2))))
