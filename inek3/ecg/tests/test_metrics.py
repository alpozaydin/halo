"""Hand-calculated examples and resampling contracts for ECG metrics."""

import math
import unittest

import numpy as np

from inek3.ecg import metrics


class MetricTests(unittest.TestCase):
    def test_roc_auc(self) -> None:
        y = np.array([0, 0, 1, 1])
        self.assertEqual(metrics.roc_auc(y, np.array([0.1, 0.4, 0.35, 0.8])), 0.75)
        self.assertEqual(metrics.roc_auc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)
        for label in (0, 1):
            self.assertTrue(math.isnan(metrics.roc_auc(np.full(4, label), y.astype(float))))

    def test_average_precision(self) -> None:
        scores = np.array([0.9, 0.7, 0.7, 0.1])
        # One positive at precision 1, then one more at precision 2/3.
        for y in ([1, 1, 0, 0], [1, 0, 1, 0]):
            self.assertAlmostEqual(metrics.average_precision(np.array(y), scores), 5 / 6)
        self.assertTrue(math.isnan(metrics.average_precision(np.zeros(4, dtype=int), scores)))

    def test_binary_rates(self) -> None:
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        p = np.array([1, 1, 0, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(metrics.confusion(y, p), {"tp": 2, "fp": 3, "tn": 4, "fn": 1})
        self.assertEqual(metrics.binary_rates(y, p), {
            "sensitivity": 2/3, "specificity": 4/7, "ppv": 2/5, "npv": 4/5, "f1": 1/2,
        })
        empty_positive = metrics.binary_rates(np.array([0]), np.array([0]))
        for key in ("sensitivity", "ppv", "f1"):
            self.assertTrue(math.isnan(empty_positive[key]))
        empty_negative = metrics.binary_rates(np.array([1]), np.array([1]))
        for key in ("specificity", "npv"):
            self.assertTrue(math.isnan(empty_negative[key]))

    def test_macro_metrics(self) -> None:
        y = np.array([[0, 0, 1], [1, 0, 0]])
        pred = np.array([[0, 0, 0], [1, 0, 1]])
        s = pred.astype(float)
        auc = metrics.per_class_auroc(y, s)
        self.assertIsInstance(auc, list)
        np.testing.assert_equal(auc, [1.0, np.nan, 0.0])
        self.assertEqual(metrics.macro_auroc(y, s), 0.5)
        self.assertEqual(metrics.macro_f1(y, pred), 0.5)
        self.assertTrue(math.isnan(metrics.macro_auroc(y[:, 1:2], s[:, 1:2])))
        self.assertTrue(math.isnan(metrics.macro_f1(y[:, 1:2], pred[:, 1:2])))

    def test_calibration(self) -> None:
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([0.25, 0.5, 1.0, 1.0, 0.75])
        # Bin residual sums are -0.25 and -0.25. Splitting off 1.0 changes the result.
        self.assertAlmostEqual(metrics.expected_calibration_error(y, p, 2), 0.1)
        self.assertAlmostEqual(metrics.classwise_ece(
            np.column_stack((y, y)), np.column_stack((p, y)), 2
        ), 0.05)

    def test_mae_coverage(self) -> None:
        y = np.array([1, np.nan, 3, 10])
        p = np.array([3, 100, np.nan, 9])
        self.assertEqual(metrics.mae_with_coverage(y, p), {"mae": 1.5, "coverage": 2/3, "n_valid": 2})
        missing = metrics.mae_with_coverage(y, np.full(4, np.nan))
        self.assertTrue(math.isnan(missing["mae"]))
        self.assertEqual((missing["coverage"], missing["n_valid"]), (0.0, 0))
        self.assertTrue(math.isnan(metrics.mae_with_coverage(np.full(4, np.nan), p)["coverage"]))

    def test_cluster_draws(self) -> None:
        groups = np.array(["large", "small", "large", "large"])
        draws: list[tuple[int, ...]] = []

        def row_count(idx: np.ndarray) -> float:
            draws.append(tuple(idx.tolist()))
            return float(len(idx))

        result = metrics.cluster_bootstrap(row_count, groups, 80, seed=34, alpha=0.2)
        first_run = draws.copy()
        self.assertEqual(draws[0], (0, 1, 2, 3))
        self.assertEqual(len(draws), 81)
        self.assertEqual({len(draw) for draw in draws[1:]}, {2, 4, 6})
        for draw in draws[1:]:
            self.assertEqual(draw.count(0), draw.count(2))
            self.assertEqual(draw.count(0), draw.count(3))
            self.assertEqual(draw.count(0) + draw.count(1), 2)
        low, high = np.quantile([len(draw) for draw in draws[1:]], [0.1, 0.9])
        self.assertEqual(result, {"estimate": 4.0, "low": low, "high": high, "n_boot_valid": 80})
        draws.clear()
        self.assertEqual(metrics.cluster_bootstrap(row_count, groups, 80, seed=34, alpha=0.2), result)
        self.assertEqual(draws, first_run)

    def test_finite_bootstrap_replicates(self) -> None:
        groups = np.arange(2)
        finite: list[float] = []

        def statistic(idx: np.ndarray) -> float:
            if idx[0] == idx[1]:
                return (math.nan, math.inf)[idx[0]]
            finite.append(2.0)
            return 2.0

        result = metrics.cluster_bootstrap(statistic, groups, 100)
        count = len(finite) - 1  # Exclude the full-data estimate.
        self.assertTrue(0 < count < 100)
        self.assertEqual(result, {"estimate": 2.0, "low": 2.0, "high": 2.0, "n_boot_valid": count})
        paired = metrics.paired_cluster_bootstrap(lambda idx: 2.0, statistic, groups, 100)
        self.assertEqual(paired["n_boot_valid"], count)
        self.assertEqual((paired["diff_low"], paired["diff_high"], paired["p_two_sided"]), (0, 0, 1))

    def test_paired_cluster_improvement(self) -> None:
        groups = np.array([0, 1, 1, 2])
        a = np.array([0.0, 8.0, 4.0, 20.0])
        b = a + 0.25
        result = metrics.paired_cluster_bootstrap(
            lambda idx: float(a[idx].mean()), lambda idx: float(b[idx].mean()), groups, 100
        )
        self.assertEqual(result, {
            "estimate_a": 8.0, "estimate_b": 8.25, "diff": 0.25, "diff_low": 0.25, "diff_high": 0.25,
            "p_two_sided": 0.0, "n_boot_valid": 100,
        })

    def test_mcnemar(self) -> None:
        a = np.zeros(10, dtype=bool)
        self.assertEqual(metrics.mcnemar_exact(a, ~a), {"b": 0, "c": 10, "p_value": 2 * 0.5**10})
        self.assertEqual(metrics.mcnemar_exact(a, a), {"b": 0, "c": 0, "p_value": 1.0})
        balanced = np.arange(5000) < 2500
        self.assertEqual(metrics.mcnemar_exact(balanced, ~balanced), {"b": 2500, "c": 2500, "p_value": 1.0})

    def test_jaccard(self) -> None:
        self.assertEqual(metrics.jaccard(set(), set()), 1.0)
        self.assertEqual(metrics.jaccard({1}, set()), 0.0)
        self.assertEqual(metrics.jaccard({1, 2}, {2, 3}), 1/3)
        self.assertEqual(metrics.jaccard({1}, {1}), 1.0)
