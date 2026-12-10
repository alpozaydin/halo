"""Q1b: (1) the 55 base P(yes) values in (0.02, 0.98): which rows/classes, and is each read from the answer line's
yes/no token (cross-check: P(yes)>0.5 must agree with the parsed yes/no line)? (2) A second run of the clean image
condition: the 'shuffled' rows re-keyed by image_from_ecg_id are byte-identical requests (each image used once), so
decision metrics on them give a run-to-run band for both models.
Usage: python3 -I q1b_replicate_and_mid.py
"""
from __future__ import annotations
import collections
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import RHYTHMS, STATEMENTS, SUPERCLASSES, alp_metrics, load_preds, truth_row  # noqa: E402
from q3_rare import balanced  # noqa: E402

for model in ("base",):
    mids = [(p["condition"], p["variant"], p["ecg_id"], n, v, p["statements"].get(n))
            for p in load_preds(model) for n, v in p["statement_probs"].items() if v is not None and 0.02 < v < 0.98]
    print(f"{model}: {len(mids)} mid-range values; by condition {collections.Counter(m[0] for m in mids)}; by class "
          f"{collections.Counter(m[3] for m in mids)}")
    agree = sum((m[4] > 0.5) == bool(m[5]) for m in mids)
    print(f"  P(yes)>0.5 agrees with the parsed line in {agree}/{len(mids)}; values: "
          f"{sorted(round(m[4], 3) for m in mids)[:12]} ... {sorted(round(m[4], 3) for m in mids)[-6:]}")
    allv = [(p, n, v) for p in load_preds(model) for n, v in p["statement_probs"].items() if v is not None]
    dis = sum((v > 0.5) != bool(p["statements"].get(n)) for p, n, v in allv)
    print(f"  all {len(allv)} base values: P(yes)>0.5 disagrees with the parsed line in {dis}")

def metrics(rows):
    T = np.array([[n in set(t["rhythms"]) | set(t["superclasses"]) for n in STATEMENTS] for t, _ in rows])
    D = np.array([[bool(p["statements"].get(n)) for n in STATEMENTS] for _, p in rows])
    s = [STATEMENTS.index(c) for c in SUPERCLASSES]; r = [STATEMENTS.index(c) for c in RHYTHMS]
    single = [(t, p) for t, p in rows if len(t["rhythms"]) == 1]
    def alp(p):
        if any(p["statements"].get(n) is None for n in RHYTHMS):
            return None
        sc = [p["statement_probs"][n] if p["statement_probs"][n] is not None else float(p["statements"][n]) for n in RHYTHMS]
        return RHYTHMS[int(np.argmax(sc))] if sc.count(max(sc)) == 1 else None
    d7, _ = balanced([alp(p) for _, p in single], [t["rhythms"][0] for t, _ in single])
    js = np.mean([0.0 if p["boxed"] is None else alp_metrics.jaccard(set(t["superclasses"]), set(p["boxed"])) for t, p in rows])
    return {"decAUROC_super": alp_metrics.macro_auroc(T[:, s], D[:, s].astype(float)),
            "decAUROC_rhythm": alp_metrics.macro_auroc(T[:, r], D[:, r].astype(float)),
            "F1_super": alp_metrics.macro_f1(T[:, s], D[:, s]), "F1_rhythm": alp_metrics.macro_f1(T[:, r], D[:, r]),
            "jaccard": js, "D7_rhythm_bal": d7}

print("\n== decision metrics, run 1 (image/clean) vs run 2 (shuffled re-keyed to its source image) ==")
for model in ("base", "tuned"):
    preds = load_preds(model)
    run1 = sorted([p for p in preds if p["condition"] == "image" and p["variant"] == "clean"], key=lambda p: p["ecg_id"])
    run2 = sorted([p for p in preds if p["condition"] == "shuffled"], key=lambda p: p["image_from_ecg_id"])
    assert [p["ecg_id"] for p in run1] == [p["image_from_ecg_id"] for p in run2]
    m1 = metrics([(truth_row(p["ecg_id"]), p) for p in run1])
    m2 = metrics([(truth_row(p["image_from_ecg_id"]), p) for p in run2])
    print(f"  {model}: " + "  ".join(f"{k} {m1[k]:.3f}/{m2[k]:.3f}" for k in m1))
