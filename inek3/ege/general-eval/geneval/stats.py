"""Paired statistics for base vs LoRA.

Unit of analysis: the item. Each model's score on an item is the mean over its seeds; the paired difference
d_i = score_B(i) - score_A(i) is what gets resampled. Resampling (item, seed) pairs instead would treat the three
seeds as independent items and make the interval too narrow.

    delta            mean d_i, in points (x100)
    ci95             two-sided 95% paired-bootstrap percentile interval
    lower95_1s       one-sided 95% lower bound (5th percentile): the non-inferiority bound
    p_signflip       two-sided sign-flip permutation p-value on d_i (no normality assumption)
    mcnemar_pooled   exact McNemar on per-seed binary pairs, pooled over seeds (descriptive only)

Pre-registered verdict (margin m per category, CATEGORY_MARGIN_PT; fixed before looking at LoRA numbers):
    NO DROP        lower95_1s >= -m
    SMALL DROP     ci95 upper bound < 0 and delta <= -1.0, but lower95_1s >= -m (r2: significant, within margin)
    CLEAR DROP     ci95 upper bound < 0 and delta <= -1.0 and lower95_1s < -m
    LARGE DROP     CLEAR DROP and delta <= -5.0 (our reading of the jury's "large drop disqualifies"; their scale is
                   not published)
    INCONCLUSIVE   otherwise (more items or seeds needed)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

DEFAULT_MARGIN_PT = 2.0
# Pre-registered on 2026-12-08, before any LoRA result: 3.0 for instruction following, whose set is the smallest
# (IFEval, 541 prompts) and noisiest per prompt; 2.0 elsewhere. Change only with a dated note in the report.
CATEGORY_MARGIN_PT = {"instruction": 3.0, "knowledge": 2.0, "math": 2.0, "tool": 2.0, "vision": 2.0,
                      "multilingual": 3.0}
CLEAR_DROP_PT = 1.0
LARGE_DROP_PT = 5.0


@dataclass
class Paired:
    bench: str
    ids: list[str]
    a: np.ndarray  # per-item seed-mean score, model A (base)
    b: np.ndarray  # same for model B (LoRA)
    a_seed: np.ndarray  # items x seeds, for McNemar
    b_seed: np.ndarray
    dropped: int  # items not complete on both sides


def pair_rows(rows_a: list[dict], rows_b: list[dict], bench: str) -> Paired:
    """Rows are the per-(item, seed) records geneval.run writes. An item counts only when it carries every seed of
    its side on both sides."""

    def by_item(rows):
        d = defaultdict(dict)
        for r in rows:
            if r["bench"] == bench and r.get("score") is not None:  # r3: route-probe rows carry no score
                d[r["id"]][r["seed"]] = float(r["score"])
        return d

    A, B = by_item(rows_a), by_item(rows_b)
    seeds_a = sorted({s for v in A.values() for s in v})
    seeds_b = sorted({s for v in B.values() for s in v})
    ids, a, b, a_s, b_s, dropped = [], [], [], [], [], 0
    for i in sorted(set(A) | set(B)):
        if i in A and i in B and sorted(A[i]) == seeds_a and sorted(B[i]) == seeds_b:
            ids.append(i)
            a.append(np.mean([A[i][s] for s in seeds_a]))
            b.append(np.mean([B[i][s] for s in seeds_b]))
            a_s.append([A[i][s] for s in seeds_a])
            b_s.append([B[i][s] for s in seeds_b])
        else:
            dropped += 1
    return Paired(bench, ids, np.array(a), np.array(b), np.array(a_s), np.array(b_s), dropped)


def bootstrap_delta(d: np.ndarray, n_boot: int = 10000, rng_seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    return d[idx].mean(axis=1)


def signflip_p(d: np.ndarray, n_perm: int = 10000, rng_seed: int = 1) -> float:
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(rng_seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def mcnemar_exact(a_bin: np.ndarray, b_bin: np.ndarray) -> dict:
    """Exact two-sided McNemar on binary pairs (only meaningful for 0/1 scores)."""
    b01 = int(((a_bin == 1) & (b_bin == 0)).sum())  # base right, LoRA wrong
    b10 = int(((a_bin == 0) & (b_bin == 1)).sum())
    n = b01 + b10
    if n == 0:
        return {"base_only": 0, "lora_only": 0, "p": 1.0}
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"base_only": b01, "lora_only": b10, "p": p}


def verdict(delta_pt: float, lo1s_pt: float, hi95_pt: float, margin_pt: float = DEFAULT_MARGIN_PT) -> str:
    """r2 (2026-12-08, before any LoRA result; changed after the stub E2E showed a -1.4 pt chance result on IFEval
    labelled CLEAR DROP although the margin test passed): a drop that is significant but still within the margin
    (lower bound >= -margin) is SMALL DROP, not CLEAR DROP."""
    if hi95_pt < 0 and delta_pt <= -CLEAR_DROP_PT:
        if delta_pt <= -LARGE_DROP_PT:
            return "LARGE DROP"
        return "SMALL DROP" if lo1s_pt >= -margin_pt else "CLEAR DROP"
    if lo1s_pt >= -margin_pt:
        return "NO DROP"
    return "INCONCLUSIVE"


def summarize(p: Paired, margin_pt: float = DEFAULT_MARGIN_PT, n_boot: int = 10000) -> dict:
    if len(p.ids) == 0:
        return {"bench": p.bench, "n": 0, "dropped": p.dropped, "verdict": "NO DATA"}
    d = p.b - p.a
    boots = bootstrap_delta(d, n_boot) * 100
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo1s = np.percentile(boots, 5)
    delta = d.mean() * 100
    out = {
        "bench": p.bench,
        "n": len(p.ids),
        "seeds": int(p.a_seed.shape[1]),
        "dropped": p.dropped,
        "base": p.a.mean() * 100,
        "lora": p.b.mean() * 100,
        "delta": delta,
        "ci95": (float(lo), float(hi)),
        "lower95_1s": float(lo1s),
        "se": float(d.std(ddof=1) / math.sqrt(len(d)) * 100) if len(d) > 1 else float("nan"),
        "p_signflip": signflip_p(d),
        "verdict": verdict(delta, lo1s, hi, margin_pt),
    }
    if set(np.unique(p.a_seed)) <= {0.0, 1.0} and set(np.unique(p.b_seed)) <= {0.0, 1.0}:
        out["mcnemar_pooled"] = mcnemar_exact(p.a_seed.ravel(), p.b_seed.ravel())
    return out


def summarize_category(pairs: list[Paired], margin_pt: float = DEFAULT_MARGIN_PT, n_boot: int = 10000,
                       rng_seed: int = 0, min_items: int = 100) -> dict:
    """Category delta = item-weighted mean of its benchmarks' deltas (the pooled mean of d_i), bootstrapped by
    resampling items within each benchmark. Benchmarks under `min_items` items (AIME's 30) are reported on their own
    but left out of the category: with equal weights they would dominate its variance."""
    used = [p for p in pairs if len(p.ids) >= min_items]
    left_out = [p.bench for p in pairs if 0 < len(p.ids) < min_items]
    if not used:
        return {"benches": [], "left_out": left_out, "n": 0, "verdict": "NO DATA"}
    rng = np.random.default_rng(rng_seed)
    N = sum(len(p.ids) for p in used)
    total = np.zeros(n_boot)
    for p in used:
        d = p.b - p.a
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        total += d[idx].mean(axis=1) * (len(d) / N)
    boots = total * 100
    delta = float(sum((p.b - p.a).sum() for p in used) / N * 100)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo1s = np.percentile(boots, 5)
    return {"benches": [p.bench for p in used], "left_out": left_out, "n": int(N), "delta": delta,
            "ci95": (float(lo), float(hi)), "lower95_1s": float(lo1s),
            "verdict": verdict(delta, lo1s, hi, margin_pt)}
