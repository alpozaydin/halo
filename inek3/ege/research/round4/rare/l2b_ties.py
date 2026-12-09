"""L2b: rows where the inline P(yes) is within 1e-3 of 0.5 (an exact or near tie between ' yes' and ' no' in the
bf16 logits [hypothesis]) and the greedy line says 'no'. At a tie, greedy decoding picks one token by a fixed rule
[hypothesis: lower id, ' no'=916 < ' yes'=19690]. How many tie rows are true positives, and what would sensitivity /
specificity be if ties were read as yes?  Usage: python3 -I l2b_ties.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import common4 as c  # noqa: E402

for m in ("pilot", "R"):
    for v in ("clean", "photo"):
        pairs = c.joined(m, "image", v)
        print(f"\n== {m} {v}")
        for n in c.STATEMENTS:
            t = np.array([n in set(a["rhythms"]) | set(a["superclasses"]) for a, _ in pairs])
            P = np.array([q["statement_probs"][n] for _, q in pairs], float)
            d = np.array([bool(q["statements"][n]) for _, q in pairs])
            tie = np.abs(P - 0.5) < 1e-3
            if not tie.any():
                continue
            d2 = d | tie
            vals = sorted(set(np.round(P[tie], 6)))
            print(f"  {n:5s} ties={tie.sum():3d} (line yes {(tie & d).sum()}) true pos among ties {(tie & t).sum()} | "
                  f"sens {(t & d).sum()}/{t.sum()}->{(t & d2).sum()}/{t.sum()}  spec {(~t & ~d).sum() / (~t).sum():.3f}->"
                  f"{(~t & ~d2).sum() / (~t).sum():.3f} | distinct P at ties: {vals[:4]}{'...' if len(vals) > 4 else ''}")
