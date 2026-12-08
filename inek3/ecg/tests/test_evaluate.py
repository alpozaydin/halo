"""End-to-end test of the evaluation: a perfect reader against an uninformative one on the same ECGs."""

import unittest

from inek3.ecg.evaluate import build_table, compare, summarize
from inek3.ecg.labels import RHYTHMS, SUPERCLASSES

STATEMENTS = RHYTHMS + SUPERCLASSES
LABELS = [  # (superclasses, rhythms) per ECG; two ECGs per patient
    ({"NORM"}, {"SR"}), ({"MI"}, {"AFIB"}), ({"STTC", "HYP"}, {"STACH"}), ({"CD"}, {"SBRAD"}),
    ({"MI", "CD"}, {"SR"}), ({"NORM"}, {"SR"}), ({"HYP"}, {"AFIB"}), ({"STTC"}, {"SR"}),
    ({"CD"}, {"STACH"}), ({"MI"}, {"SBRAD"}), ({"NORM"}, {"SR"}), ({"STTC", "MI"}, set()),
]


def _rows():
    return [{"ecg_id": i, "variant": "clean", "patient_id": i // 2, "superclasses": sorted(s), "rhythms": sorted(r),
             "heart_rate": 60.0 + i} for i, (s, r) in enumerate(LABELS)]


def _pred(row, perfect):
    present = set(row["superclasses"]) | set(row["rhythms"])
    statements = {n: (n in present) if perfect else (n in ("SR", "NORM")) for n in STATEMENTS}
    return {"ecg_id": row["ecg_id"], "variant": "clean", "condition": "image", "statements": statements,
            "statement_probs": {n: (0.9 if v else 0.1) if perfect else 0.5 for n, v in statements.items()},
            "boxed": row["superclasses"] if perfect else ["NORM"], "heart_rate": row["heart_rate"] if perfect else None}


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.rows = _rows()
        self.good = build_table(self.rows, [_pred(r, True) for r in self.rows], "image")
        self.flat = build_table(self.rows, [_pred(r, False) for r in self.rows], "image")

    def test_perfect_reader_scores_one_and_flat_reader_scores_chance(self):
        good, flat = summarize(self.good), summarize(self.flat)
        self.assertEqual(good["superclass"]["macro_auroc"]["estimate"], 1.0)
        self.assertEqual(flat["superclass"]["macro_auroc"]["estimate"], 0.5)
        self.assertEqual(good["superclass"]["exact_set"], 1.0)
        self.assertEqual(good["superclass"]["lines_vs_box_disagree"], 0.0)
        self.assertEqual(good["heart_rate"]["mae"], 0.0)
        self.assertEqual(flat["heart_rate"]["coverage"], 0.0)
        self.assertEqual(good["gate"]["superclass_acc"], 1.0)
        self.assertEqual(good["gate"]["n_rhythm"], 11)
        self.assertEqual(good["gate"]["rhythm_acc"], 1.0)
        self.assertEqual(good["gate"]["superclass_balanced_acc"], 1.0)

    def test_balanced_gate_does_not_reward_always_answering_the_common_class(self):
        gate = summarize(self.flat)["gate"]
        self.assertAlmostEqual(gate["superclass_acc"], 3 / 9)  # three of the nine single-superclass ECGs are NORM
        self.assertAlmostEqual(gate["superclass_balanced_acc"], 1 / 5)
        self.assertEqual(gate["rhythm_balanced_acc"], 0.0)

    def test_paired_difference_favours_the_perfect_reader(self):
        result = compare(self.flat, self.good)["superclass"]
        self.assertAlmostEqual(result["diff"], 0.5)
        self.assertGreater(result["diff_low"], 0.0)

    def test_gate_does_not_credit_ties_or_empty_rhythm_answers(self):
        empty = [dict(_pred(r, True), statements=dict.fromkeys(STATEMENTS), statement_probs=dict.fromkeys(STATEMENTS))
                 for r in self.rows]
        self.assertEqual(summarize(build_table(self.rows, empty, "image"))["gate"]["rhythm_acc"], 0.0)
        all_yes = [dict(_pred(r, True), statements=dict.fromkeys(STATEMENTS, True),
                        statement_probs=dict.fromkeys(STATEMENTS)) for r in self.rows]
        self.assertEqual(summarize(build_table(self.rows, all_yes, "image"))["gate"]["rhythm_acc"], 0.0)

    def test_missing_prediction_raises(self):
        with self.assertRaises(KeyError):
            build_table(self.rows, [_pred(r, True) for r in self.rows[1:]], "image")


if __name__ == "__main__":
    unittest.main()
