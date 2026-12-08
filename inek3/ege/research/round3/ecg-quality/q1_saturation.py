"""Q1: is the AUROC comparison like for like? Reproduce Alp's fold-9 numbers from the raw preds, then measure
how saturated each model's inline P(yes) is, and what decision metrics say.

Usage: python3 -I q1_saturation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RHYTHMS, STATEMENTS, SUPERCLASSES, alp_metrics, joined, load_preds  # noqa: E402


def table(model, variant="clean", condition="image"):
    pairs = joined(model, condition, variant)
    truth = np.array([[n in set(t["rhythms"]) | set(t["superclasses"]) for n in STATEMENTS] for t, _ in pairs], int)
    dec = np.array([[bool(p["statements"].get(n)) for n in STATEMENTS] for _, p in pairs], int)
    prob = np.array([[np.nan if p["statement_probs"].get(n) is None else p["statement_probs"][n] for n in STATEMENTS]
                     for _, p in pairs], float)
    return pairs, truth, dec, prob


def main():
    print("== reproduce Alp's macro-AUROC (score = P(yes), fallback decision) ==")
    for model in ("base", "tuned"):
        for variant in ("clean", "photo"):
            pairs, truth, dec, prob = table(model, variant)
            score = np.where(np.isnan(prob), dec, prob)
            s_cols = [STATEMENTS.index(c) for c in SUPERCLASSES]
            r_cols = [STATEMENTS.index(c) for c in RHYTHMS]
            sa = alp_metrics.macro_auroc(truth[:, s_cols], score[:, s_cols])
            ra = alp_metrics.macro_auroc(truth[:, r_cols], score[:, r_cols])
            f1s = alp_metrics.macro_f1(truth[:, s_cols], dec[:, s_cols])
            f1r = alp_metrics.macro_f1(truth[:, r_cols], dec[:, r_cols])
            f1all = alp_metrics.macro_f1(truth, dec)
            # AUROC from the hard decision only (one threshold) = balanced accuracy of the decision
            sa_dec = alp_metrics.macro_auroc(truth[:, s_cols], dec[:, s_cols].astype(float))
            ra_dec = alp_metrics.macro_auroc(truth[:, r_cols], dec[:, r_cols].astype(float))
            print(f"{model:5s} {variant:5s} n={len(pairs)} superAUROC={sa:.3f} rhythmAUROC={ra:.3f} | "
                  f"decision-only AUROC super={sa_dec:.3f} rhythm={ra_dec:.3f} | macroF1 super={f1s:.3f} "
                  f"rhythm={f1r:.3f} all9={f1all:.3f}")

    print("\n== saturation of inline P(yes), image condition, both variants ==")
    for model in ("base", "tuned"):
        preds = [p for p in load_preds(model) if p["condition"] == "image"]
        vals = np.array([v for p in preds for v in p["statement_probs"].values() if v is not None])
        n_none = sum(v is None for p in preds for v in p["statement_probs"].values())
        mid = ((vals > 0.02) & (vals < 0.98)).sum()
        mid2 = ((vals > 1e-3) & (vals < 1 - 1e-3)).sum()
        has_reason = sum(bool(p["reasoning"]) for p in preds)
        print(f"{model}: {len(vals)} probs (+{n_none} None) from {len(preds)} rows; in (0.02,0.98): {mid} "
              f"({mid / len(vals):.1%}); in (1e-3,1-1e-3): {mid2} ({mid2 / len(vals):.1%}); rows with reasoning "
              f"{has_reason}")
    # Neon's 22,500 = all 2,500 base rows x 9 statements (every condition). Check that too.
    for model in ("base", "tuned"):
        preds = load_preds(model)
        vals = np.array([v for p in preds for v in p["statement_probs"].values() if v is not None])
        mid = ((vals > 0.02) & (vals < 0.98)).sum()
        print(f"{model} ALL conditions: {len(vals)} probs, in (0.02,0.98): {mid} ({mid / len(vals):.1%})")

    print("\n== how many distinct score values per class (ties make AUROC a one-threshold ROC) ==")
    for model in ("base", "tuned"):
        pairs, truth, dec, prob = table(model)
        out = []
        for j, n in enumerate(STATEMENTS):
            col = prob[:, j]
            sat = np.mean((col <= 0.02) | (col >= 0.98))
            out.append(f"{n}:{sat:.0%}")
        print(model, "share saturated per class (clean):", " ".join(out))

    print("\n== base reasoning length (clean image) ==")
    base = [p for _, p in joined("base")]
    rtoks = [p["usage"]["completion_tokens"] for p in base]
    print("base completion tokens median/p90/max:", np.median(rtoks), np.percentile(rtoks, 90), max(rtoks))
    fin = {}
    for p in base:
        fin[p["finish_reason"]] = fin.get(p["finish_reason"], 0) + 1
    print("base finish reasons:", fin)


if __name__ == "__main__":
    main()
