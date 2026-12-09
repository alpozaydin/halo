"""L4: positives per rare class in PTB-XL under PTB-XL labels and under the patched rate-consistent rule
(patch/inek3/ecg/labels.py::relabel_rhythms, run on the real PTB-XL + PTB-XL+ files), the invariant check, and
repeat-factor-sampling plans for the full run (folds 1-8). Also: build_row on a relabelled record (columns check).
Usage: python3 -I l4_counts_and_sampling.py
"""
from __future__ import annotations

import collections
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "patch"))  # the patched package shadows nothing else: only this path holds inek3
from inek3.ecg import labels as L  # noqa: E402

BACKUP = Path("~/Developer/halo-competition-backup")
hr = L.load_heart_rates(BACKUP / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
recs = L.load_records(BACKUP / "dl-ptbxl-meta", hr)
sl = L.load_12sl_statements(BACKUP / "dl-ptbxlplus/12sl_statements.csv")
assert L.__file__.startswith(str(HERE)), L.__file__
CLS = ("SR", "AFIB", "STACH", "SBRAD", "NORM", "MI", "STTC", "CD", "HYP")


def elig(r):
    return bool(r.superclasses) and r.heart_rate is not None


def table(name, rs):
    n = len(rs)
    cells = " ".join(f"{c}={sum(c in (r.rhythms | r.superclasses) for r in rs)}" for c in CLS)
    print(f"  {name:34s} n={n:6d} {cells} none={sum(not r.rhythms for r in rs)}")


pools = {"folds 1-8": [r for r in recs if r.fold <= 8 and elig(r)], "fold 9": [r for r in recs if r.fold == 9 and elig(r)],
         "fold 10": [r for r in recs if r.fold == 10 and elig(r)]}
print("== counts: PTB-XL as is vs rate-consistent (patched relabel_rhythms) ==")
relab = {}
for k, rs in pools.items():
    table(f"{k} PTB-XL", rs)
    out = L.relabel_rhythms(rs, sl)
    relab[k] = out
    table(f"{k} rate-consistent", out)
    old = {r.ecg_id: r for r in rs}
    moves = collections.Counter((tuple(sorted(old[r.ecg_id].rhythms)), tuple(sorted(r.rhythms))) for r in out
                                if r.rhythms != old[r.ecg_id].rhythms)
    dropped_ids = set(old) - {r.ecg_id for r in out}
    why = collections.Counter()
    for i in dropped_ids:
        r = old[i]
        why["no rhythm statement" if not r.rhythms else f"{'/'.join(sorted(r.rhythms))} contradicts rate"] += 1
    print(f"    changed: {dict(moves)}\n    dropped {len(dropped_ids)}: {dict(why)}")

print("\n== invariant on every kept row (rate = round(12SL HR)) ==")
bad = 0
for k, rs in relab.items():
    for r in rs:
        h = round(r.heart_rate)
        if ("SBRAD" in r.rhythms and h >= 60) or ("STACH" in r.rhythms and h <= 100) or \
           ("SR" in r.rhythms and not 60 <= h <= 100):
            bad += 1
print(f"  rows breaking SBRAD=>rate<60, STACH=>rate>100, SR=>60..100: {bad}")
for k in pools:
    a = sum(1 for r in pools[k] if "SR" in r.rhythms and not 60 <= round(r.heart_rate) <= 100)
    print(f"  {k}: same check on PTB-XL labels: {a + sum(1 for r in pools[k] if ('SBRAD' in r.rhythms and round(r.heart_rate) >= 60) or ('STACH' in r.rhythms and round(r.heart_rate) <= 100))} rows break it")

print("\n== tails, folds 1-8 rate-consistent ==")
tr = relab["folds 1-8"]
for lo, hi in ((0, 50), (50, 60), (100, 105), (105, 120), (120, 400)):
    print(f"  12SL HR [{lo},{hi}): {sum(lo <= r.heart_rate < hi for r in tr)}")
print(f"  AFIB with HR>100: {sum('AFIB' in r.rhythms and r.heart_rate > 100 for r in tr)}")
print(f"  HYP positives: {sum('HYP' in r.superclasses for r in tr)}; of them with a 12SL LVH/RVH/atrial-enlargement statement: "
      f"{sum('HYP' in r.superclasses and bool(sl.get(r.ecg_id, frozenset()) & {'LVH', 'LVH2', 'RVH', 'BIVH', 'RVE+', 'LAE', 'RAE', 'BAE'}) for r in tr)}")

print("\n== repeat-factor sampling (LVIS rule r_c = max(1, sqrt(t / f_c)), record r = max over its labels;"
      " fractional part by a seeded coin) on folds 1-8 rate-consistent ==")
lab = lambda r: (r.rhythms | r.superclasses) | ({"HR>105"} if r.heart_rate > 105 else set())  # noqa: E731
freq = collections.Counter(c for r in tr for c in lab(r))
f = {c: freq[c] / len(tr) for c in freq}
print("  label frequency f_c:", {c: round(v, 3) for c, v in sorted(f.items(), key=lambda x: x[1])})
for t in (0.05, 0.08, 0.10, 0.15, 0.20):
    rf = {c: max(1.0, math.sqrt(t / v)) for c, v in f.items()}
    rng = random.Random(0)
    copies = []
    for r in tr:
        x = max(rf[c] for c in lab(r))
        k = int(x) + (1 if rng.random() < x - int(x) else 0)
        copies.append((r, k))
    total = sum(k for _, k in copies)
    cnt = {c: sum(k for r, k in copies if c in lab(r)) for c in ("AFIB", "STACH", "SBRAD", "HYP", "HR>105", "SR", "NORM")}
    print(f"  t={t:.2f}: factors " + " ".join(f"{c}={rf[c]:.2f}" for c in ("STACH", "AFIB", "HR>105", "HYP", "SBRAD") if c in rf)
          + f" | rows {total} (+{total - len(tr)}, +{(total - len(tr)) / len(tr):.1%}) | " +
          " ".join(f"{c}={v} ({v / total:.1%})" for c, v in cnt.items()))

print("\n== build_row columns on a relabelled record ==")
from inek3.ecg.build_dataset import build_row  # noqa: E402
from inek3.ecg.render import RenderJob  # noqa: E402
r = next(r for r in tr if "SBRAD" in r.rhythms and "SR" in r.scp_codes)
job = RenderJob(record=Path("/x"), variant="clean", seed=1, dest=Path(f"/x/{r.ecg_id}.jpg"), size=(2016, 1568))
row = build_row(r, job, True, "rate")
import json  # noqa: E402
ans = json.loads(row["prompt"])[1]["content"]
print("  ecg", r.ecg_id, "rhythms", row["rhythms"], "rhythms_ptbxl", row["rhythms_ptbxl"], "labels", row["rhythm_labels"],
      "hr", row["heart_rate"])
print("  answer:", ans.replace("\n", " | "))
