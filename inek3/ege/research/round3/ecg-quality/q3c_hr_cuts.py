"""Q3c (POST HOC, PTB-XL labels as is): the AFIB-line + own-HR rule with the two HR cut points fitted on one patient
half of fold 9 and scored on the other (10 splits x 2). Tells whether tuned cuts, not 60/100, rescue gate D7.
Usage: python3 -I q3c_hr_cuts.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from q3_rare import balanced, gate_rows, split_half  # noqa: E402

def rule(r, lo, hi):
    if r["dec"][1]:
        return "AFIB"
    return "STACH" if r["hr"] > hi else "SBRAD" if r["hr"] < lo else "SR"

for variant in ("clean", "photo"):
    rows = gate_rows("tuned", variant)
    los, his = range(50, 66), range(88, 106)
    outs, cuts, per_all = [], [], []
    for seed in range(10):
        A, B = split_half(rows, seed)
        for fit, test in ((A, B), (B, A)):
            best = max(((lo, hi) for lo in los for hi in his),
                       key=lambda c: balanced([rule(r, *c) for r in fit], [r["truth"] for r in fit])[0])
            b, per = balanced([rule(r, *best) for r in test], [r["truth"] for r in test])
            outs.append(b); cuts.append(best); per_all.append(per)
    per = {c: np.mean([p.get(c, np.nan) for p in per_all]) for c in ("SR", "AFIB", "STACH", "SBRAD")}
    print(f"tuned {variant}: split-half fitted HR cuts -> held-out balanced mean {np.mean(outs):.3f} "
          f"[min {min(outs):.3f}, max {max(outs):.3f}]; per class " + " ".join(f"{c}={v:.2f}" for c, v in per.items())
          + f"; cuts chosen (lo, hi): {sorted(set(cuts))}")
