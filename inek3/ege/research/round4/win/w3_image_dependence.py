"""Agent W r4: does the answer depend on the image? Score each model's image, shuffled (another patient's image,
scored against the ROW's labels), blank and text_only answers against the row's own labels, fold 9 clean n=500.
Also the share of blank/text_only answers that abstain (all nine lines 'no' and an empty box). Read-only."""
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import FILES, load, table, metrics
for m in FILES:
    preds = load(m)
    out = []
    for cond in ("image", "shuffled", "blank", "text_only"):
        ps = sorted([p for p in preds if p["condition"] == cond and p["variant"] == "clean"], key=lambda p: p["ecg_id"])
        ids = [p["ecg_id"] for p in ps]
        r = metrics(table(ids, ps))
        abst = np.mean([all(v is False for v in p["statements"].values()) and p["boxed"] == set() for p in ps])
        out.append(f"{cond}: J {r['jaccard']:.3f} supF1 {r['sup_f1']:.3f} rhyF1 {r['rhy_f1']:.3f} supAUC {r['sup_auroc']:.3f} balacc9 {r['macro_bal_acc9']:.3f} abstain {abst:.2f}")
    print(m, "\n   " + "\n   ".join(out))
