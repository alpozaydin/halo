"""Q5: is the clean -> photo loss per class significant on the 500 paired fold-9 ECGs?
- exact McNemar on positives (sensitivity) and on negatives (specificity), per class (metrics.mcnemar_exact);
- paired patient bootstrap for HR MAE and for per-class AUROC;
- test-retest noise floor: the 'shuffled' condition sends byte-identical requests to the 'image' condition of the
  source ECG (same image file, same question, T=0), so their disagreement is pure serving nondeterminism.
Usage: python3 -I q5_photo.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import STATEMENTS, alp_metrics, joined, load_preds  # noqa: E402

rng = np.random.default_rng(0)
C = joined("tuned", "image", "clean"); P = joined("tuned", "image", "photo")
assert [a["ecg_id"] for a, _ in C] == [a["ecg_id"] for a, _ in P]
pids = np.array([a["patient_id"] for a, _ in C])
T = np.array([[n in set(a["rhythms"]) | set(a["superclasses"]) for n in STATEMENTS] for a, _ in C])
Dc = np.array([[bool(p["statements"][n]) for n in STATEMENTS] for _, p in C])
Dp = np.array([[bool(p["statements"][n]) for n in STATEMENTS] for _, p in P])
Sc = np.array([[p["statement_probs"][n] for n in STATEMENTS] for _, p in C])
Sp = np.array([[p["statement_probs"][n] for n in STATEMENTS] for _, p in P])
u, inv = np.unique(pids, return_inverse=True)
clusters = [np.flatnonzero(inv == k) for k in range(len(u))]
boots = [np.concatenate([clusters[i] for i in rng.integers(len(u), size=len(u))]) for _ in range(2000)]
print("== tuned, clean vs photo, per class (paired on the same 500 ECGs) ==")
for j, n in enumerate(STATEMENTS):
    pos = T[:, j]
    m_s = alp_metrics.mcnemar_exact(Dc[pos, j] == 1, Dp[pos, j] == 1)
    m_sp = alp_metrics.mcnemar_exact(Dc[~pos, j] == 0, Dp[~pos, j] == 0)
    diffs = [alp_metrics.roc_auc(T[b, j], Sp[b, j]) - alp_metrics.roc_auc(T[b, j], Sc[b, j]) for b in boots]
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    print(f"  {n:5s} pos={pos.sum():3d} sens {Dc[pos, j].mean():.3f}->{Dp[pos, j].mean():.3f} McNemar b={m_s['b']} c={m_s['c']} "
          f"p={m_s['p_value']:.3f} | spec {1 - Dc[~pos, j].mean():.3f}->{1 - Dp[~pos, j].mean():.3f} p={m_sp['p_value']:.3f} | "
          f"AUROC {alp_metrics.roc_auc(T[:, j], Sc[:, j]):.3f}->{alp_metrics.roc_auc(T[:, j], Sp[:, j]):.3f} "
          f"diff 95% CI [{lo:+.3f},{hi:+.3f}]")
hc = np.array([p["heart_rate"] for _, p in C], float); hp = np.array([p["heart_rate"] for _, p in P], float)
ht = np.array([a["heart_rate"] for a, _ in C], float)
d = [np.mean(np.abs(hp[b] - ht[b])) - np.mean(np.abs(hc[b] - ht[b])) for b in boots]
print(f"HR MAE clean {np.mean(np.abs(hc - ht)):.2f} photo {np.mean(np.abs(hp - ht)):.2f}; paired diff 95% CI "
      f"[{np.percentile(d, 2.5):+.2f},{np.percentile(d, 97.5):+.2f}]")
# whole-answer agreement clean vs photo
print(f"identical answer clean vs photo: {sum(a[1]['content'] == b[1]['content'] for a, b in zip(C, P))}/500")

print("\n== test-retest noise floor (tuned and base): image vs shuffled with the same source image ==")
for model in ("tuned", "base"):
    preds = load_preds(model)
    img = {p["ecg_id"]: p for p in preds if p["condition"] == "image" and p["variant"] == "clean"}
    sh = [p for p in preds if p["condition"] == "shuffled"]
    pairs = [(img[p["image_from_ecg_id"]], p) for p in sh]
    flips = {n: sum(a["statements"][n] != b["statements"][n] for a, b in pairs) for n in STATEMENTS}
    hrd = np.array([abs(a["heart_rate"] - b["heart_rate"]) for a, b in pairs if a["heart_rate"] is not None and b["heart_rate"] is not None])
    same = sum(a["content"] == b["content"] for a, b in pairs)
    pd = np.array([abs(a["statement_probs"][n] - b["statement_probs"][n]) for a, b in pairs for n in STATEMENTS
                   if a["statement_probs"][n] is not None and b["statement_probs"][n] is not None])
    print(f"  {model}: identical answers {same}/{len(pairs)}; per-class decision flips {flips}; HR |diff| mean "
          f"{hrd.mean():.2f}, max {hrd.max():.0f}, nonzero {np.count_nonzero(hrd)}; |dP(yes)| median {np.median(pd):.4f} p99 {np.percentile(pd, 99):.3f}")
# flips on positive CD/AFIB rows specifically (the noise floor for the sens comparison)
preds = load_preds("tuned")
img = {p["ecg_id"]: p for p in preds if p["condition"] == "image" and p["variant"] == "clean"}
truth = {a["ecg_id"]: a for a, _ in C}
for n in ("CD", "AFIB"):
    pairs = [(img[p["image_from_ecg_id"]], p) for p in preds if p["condition"] == "shuffled"]
    pos_pairs = [(a, b) for a, b in pairs if n in set(truth[a["ecg_id"]]["rhythms"]) | set(truth[a["ecg_id"]]["superclasses"])]
    print(f"  tuned retest flips on true-{n} rows: {sum(a['statements'][n] != b['statements'][n] for a, b in pos_pairs)}/{len(pos_pairs)}")
