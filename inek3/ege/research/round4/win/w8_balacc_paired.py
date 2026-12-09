"""Agent W r4: superclass (5) and rhythm (4) macro balanced accuracy (= macro-AUROC of the yes/no decisions), with
patient-bootstrap CIs and paired model-base differences, clean and photo, fold 9 n=500. Also per-class balanced
accuracy for base and R. Read-only."""
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import FILES, load, table, SUP, RHY, resamples, STATEMENTS
def bal(T, D, cols, idx):
    v = []
    for j in cols:
        t, d = T[idx, j], D[idx, j]
        if t.any() and (1 - t).any():
            v.append((d[t == 1].mean() + (1 - d[t == 0]).mean()) / 2)
    return float(np.mean(v))
for variant in ("clean", "photo"):
    tabs = {}
    for m in FILES:
        ps = sorted([p for p in load(m) if p["condition"] == "image" and p["variant"] == variant], key=lambda p: p["ecg_id"])
        tabs[m] = table([p["ecg_id"] for p in ps], ps)
    g = tabs["base"]["groups"]; n = len(g); full = np.arange(n)
    draws = list(resamples(g, 1000))
    for name, cols in (("superclass", SUP), ("rhythm", RHY)):
        est = {m: bal(tabs[m]["T"], tabs[m]["D"], cols, full) for m in FILES}
        line = f"{variant} {name:10s} " + " ".join(f"{m} {est[m]:.3f}" for m in FILES)
        for m in ("R", "M"):
            d = np.array([bal(tabs[m]["T"], tabs[m]["D"], cols, i) - bal(tabs["base"]["T"], tabs["base"]["D"], cols, i) for i in draws])
            lo, hi = np.quantile(d, [0.025, 0.975])
            line += f" | {m}-base {est[m]-est['base']:+.3f} [{lo:+.3f},{hi:+.3f}]"
        d = np.array([bal(tabs["R"]["T"], tabs["R"]["D"], cols, i) - bal(tabs["M"]["T"], tabs["M"]["D"], cols, i) for i in draws])
        lo, hi = np.quantile(d, [0.025, 0.975])
        line += f" | R-M {est['R']-est['M']:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(line)
    if variant == "clean":
        for m in ("base", "R", "M"):
            print("   per-class bal.acc", m, {c: round(bal(tabs[m]["T"], tabs[m]["D"], [j], full), 3) for j, c in enumerate(STATEMENTS)})
