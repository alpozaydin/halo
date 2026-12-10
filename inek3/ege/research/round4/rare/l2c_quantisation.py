"""L2c: are R's inline P(yes) values on a coarse logit grid? For P in (1e-4, 1-1e-4), compute d = logit(P) and test
whether 8*d (and 16*d, 4*d) is close to an integer. Usage: python3 -I l2c_quantisation.py
"""
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import common4 as c  # noqa: E402

for m in ("R", "pilot"):
    vals = []
    for _, p in c.joined(m, "image", "clean"):
        for n in c.STATEMENTS:
            P = p["statement_probs"][n]
            if P is not None and 1e-4 < P < 1 - 1e-4:
                vals.append(math.log(P / (1 - P)))
    d = np.array(vals)
    print(f"{m}: {len(d)} mid values; distinct logits (rounded 1e-3): {len(set(np.round(d, 3)))}")
    for k in (4, 8, 16, 32):
        frac = np.abs(k * d - np.round(k * d))
        print(f"  within 0.02 of a multiple of 1/{k}: {np.mean(frac < 0.02):.1%}")
    top = sorted(((v, list(np.round(d, 3)).count(v)) for v in set(np.round(d, 3))), key=lambda x: -x[1])[:12]
    print("  most common logit values:", top)
