"""Agent W r4: superclass and rhythm macro-AUROC from hard yes/no decisions (scores = decisions), the like-for-like
number when a generative baseline's AUC comes from hard labels; plus clean and photo. Read-only."""
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import FILES, load, table, SUP, RHY
from common import alp_metrics
for variant in ("clean", "photo"):
    for m in FILES:
        ps = sorted([p for p in load(m) if p["condition"] == "image" and p["variant"] == variant], key=lambda p: p["ecg_id"])
        t = table([p["ecg_id"] for p in ps], ps)
        D = t["D"].astype(float)
        print(f"{variant:5s} {m:5s} decision-AUROC sup {alp_metrics.macro_auroc(t['T'][:, SUP], D[:, SUP]):.3f} "
              f"rhy {alp_metrics.macro_auroc(t['T'][:, RHY], D[:, RHY]):.3f} | P(yes)-AUROC sup {alp_metrics.macro_auroc(t['T'][:, SUP], t['S'][:, SUP]):.3f} "
              f"| P(yes) in (0.02,0.98): {np.mean((t['S'] > 0.02) & (t['S'] < 0.98)):.3f}")
