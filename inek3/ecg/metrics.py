"""Classification, calibration, and paired inference metrics for ECG evaluation."""

from collections.abc import Callable, Iterator
from fractions import Fraction
from math import comb, nan, sqrt
from typing import TypeVar

import numpy as np

Statistic = Callable[[np.ndarray], float]
T = TypeVar("T")


def _threshold_counts(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return positive and total counts at each distinct score, ascending."""
    _, inverse, totals = np.unique(scores, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse[y_true == 1], minlength=len(totals))
    return positives, totals


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return Mann–Whitney AUROC with average ranks, or NaN for a missing class."""
    positives, totals = _threshold_counts(y_true, scores)
    n_pos = int(positives.sum())
    n_neg = len(y_true) - n_pos
    if not n_pos or not n_neg:
        return nan
    midranks = totals.cumsum() - (totals - 1) / 2
    u = positives @ midranks - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return threshold-grouped step-wise AP, or NaN without positives."""
    positives, totals = _threshold_counts(y_true, scores)
    positives = positives[::-1]
    if not positives.any():
        return nan
    precision = positives.cumsum() / totals[::-1].cumsum()
    return float(precision @ positives / positives.sum())


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Count binary true/false positives and negatives."""
    actual = y_true == 1
    predicted = y_pred == 1
    return {
        "tp": int(np.count_nonzero(actual & predicted)),
        "fp": int(np.count_nonzero(~actual & predicted)),
        "tn": int(np.count_nonzero(~actual & ~predicted)),
        "fn": int(np.count_nonzero(actual & ~predicted)),
    }


def _ratio(num: int, denom: int) -> float:
    """Divide counts, returning NaN for a zero denominator."""
    return num / denom if denom else nan


def binary_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return binary diagnostic rates, with NaN for undefined ratios."""
    counts = confusion(y_true, y_pred)
    tp, fp = counts["tp"], counts["fp"]
    tn, fn = counts["tn"], counts["fn"]
    return {
        "sensitivity": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "ppv": _ratio(tp, tp + fp),
        "npv": _ratio(tn, tn + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def per_class_auroc(Y_true: np.ndarray, S: np.ndarray) -> list[float]:
    """Return one AUROC per column in input order."""
    return [roc_auc(y, s) for y, s in zip(Y_true.T, S.T, strict=True)]


def _macro_mean(values: list[float]) -> float:
    """Average defined column metrics, returning NaN if none exist."""
    defined = [value for value in values if not np.isnan(value)]
    return float(np.mean(defined)) if defined else nan


def macro_auroc(Y_true: np.ndarray, S: np.ndarray) -> float:
    """Average defined per-column AUROCs."""
    return _macro_mean(per_class_auroc(Y_true, S))


def macro_f1(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    """Average defined per-column F1 scores."""
    return _macro_mean([binary_rates(y, p)["f1"] for y, p in zip(Y_true.T, Y_pred.T, strict=True)])


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 15) -> float:
    """Return sample-weighted calibration error in equal-width probability bins."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if not len(y_true):
        return nan
    boundaries = np.arange(1, n_bins) / n_bins
    bins = np.searchsorted(boundaries, prob, side="right")
    # Weighting each bin's mean residual by its size cancels the bin denominator.
    residuals = np.bincount(bins, weights=y_true - prob, minlength=n_bins)
    return float(np.abs(residuals).sum() / len(y_true))


def classwise_ece(Y_true: np.ndarray, P: np.ndarray, n_bins: int = 15) -> float:
    """Average calibration error across columns."""
    return _macro_mean([
        expected_calibration_error(y, p, n_bins) for y, p in zip(Y_true.T, P.T, strict=True)
    ])


def mae_with_coverage(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Return paired MAE and prediction coverage among rows with known truth."""
    known = ~np.isnan(y_true)
    valid = known & ~np.isnan(y_pred)
    n_valid = int(valid.sum())
    return {
        "mae": float(np.abs(y_true[valid] - y_pred[valid]).mean()) if n_valid else nan,
        "coverage": _ratio(n_valid, int(known.sum())),
        "n_valid": n_valid,
    }


def _resamples(groups: np.ndarray, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Yield row indices with whole clusters sampled with replacement."""
    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if not len(sizes):
        return
    ordered = np.argsort(inverse, kind="stable")
    clusters = np.split(ordered, sizes.cumsum()[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draws = rng.integers(len(clusters), size=len(clusters))
        yield np.concatenate([clusters[i] for i in draws])


def _interval(values: list[float], alpha: float) -> tuple[float, float]:
    """Return percentile bounds or NaNs for an empty sample."""
    if not values:
        return nan, nan
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def cluster_bootstrap(
    statistic: Statistic, groups: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float | int]:
    """Estimate a statistic and its percentile CI using finite cluster replicates."""
    estimate = float(statistic(np.arange(len(groups))))
    values = []
    for idx in _resamples(groups, n_boot, seed):
        value = float(statistic(idx))
        if np.isfinite(value):
            values.append(value)
    low, high = _interval(values, alpha)
    return {"estimate": estimate, "low": low, "high": high, "n_boot_valid": len(values)}


def paired_cluster_bootstrap(
    statistic_a: Statistic, statistic_b: Statistic, groups: np.ndarray,
    n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
) -> dict[str, float | int]:
    """Estimate the paired B − A difference, percentile CI, and two-sided sign probability."""
    rows = np.arange(len(groups))
    a, b = float(statistic_a(rows)), float(statistic_b(rows))
    diffs = []
    for idx in _resamples(groups, n_boot, seed):
        diff = float(statistic_b(idx)) - float(statistic_a(idx))
        if np.isfinite(diff):
            diffs.append(diff)
    low, high = _interval(diffs, alpha)
    d = np.asarray(diffs)
    p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))) if diffs else nan
    return {
        "estimate_a": a, "estimate_b": b, "diff": b - a, "diff_low": low,
        "diff_high": high, "p_two_sided": float(p), "n_boot_valid": len(diffs),
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, int | float]:
    """Return discordant counts and the exact two-sided binomial p-value."""
    a, both_b = correct_a.astype(bool), correct_b.astype(bool)
    b = int(np.count_nonzero(a & ~both_b))
    c = int(np.count_nonzero(~a & both_b))
    n = b + c
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    p = min(1, Fraction(2 * tail, 1 << n))
    return {"b": b, "c": c, "p_value": float(p)}


def jaccard(true_set: set[T], pred_set: set[T]) -> float:
    """Return intersection over union, assigning identical empty sets a score of one."""
    union = true_set | pred_set
    return len(true_set & pred_set) / len(union) if union else 1.0


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> dict[str, float | int]:
    """A proportion with its Wilson score 95% interval; sound at 0/n and n/n, where the normal interval collapses."""
    if not n:
        return {"rate": nan, "low": nan, "high": nan, "k": 0, "n": 0}
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"rate": p, "low": max(0.0, centre - half), "high": min(1.0, centre + half), "k": successes, "n": n}
