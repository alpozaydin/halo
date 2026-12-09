"""Agent W r4: our models scored exactly as ECGBench's PTB-XL Super (PULSE evaluate_ecgbench.py): hard-label per-class
AUC averaged (= balanced accuracy), macro-F1 (sklearn average=None then mean, over classes present in truth), Hamming
loss over the 5 superclasses. Labels from our superclass yes/no lines; also from the boxed set. Fold 9 n=500. Read-only."""
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import FILES, load, table, SUP
SUPN = ["NORM", "MI", "STTC", "CD", "HYP"]
def row(T, D):
    auc = np.mean([(D[T[:, j] == 1, j].mean() + 1 - D[T[:, j] == 0, j].mean()) / 2 for j in range(5)])
    f1 = np.mean([2 * (T[:, j] & D[:, j]).sum() / max(2 * (T[:, j] & D[:, j]).sum() + (D[:, j] & ~T[:, j].astype(bool)).sum() + (T[:, j] & (1 - D[:, j])).sum(), 1) for j in range(5)])
    hl = (T != D).mean()
    return auc * 100, f1 * 100, hl * 100
for variant in ("clean", "photo"):
    for m in FILES:
        ps = sorted([p for p in load(m) if p["condition"] == "image" and p["variant"] == variant], key=lambda p: p["ecg_id"])
        t = table([p["ecg_id"] for p in ps], ps)
        T = t["T"][:, SUP].astype(int); D = t["D"][:, SUP].astype(int)
        B = np.array([[c in (p["boxed"] or set()) for c in SUPN] for p in ps], int)
        a, f, h = row(T, D); a2, f2, h2 = row(T, B)
        print(f"{variant:5s} {m:5s} lines: AUC {a:.1f} F1 {f:.1f} HL {h:.1f} | boxed: AUC {a2:.1f} F1 {f2:.1f} HL {h2:.1f}")
