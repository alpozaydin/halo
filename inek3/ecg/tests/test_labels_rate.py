"""Tests for the rate-consistent rhythm labels (labels.rate_consistent_rhythms) and their effect on the answer."""

import unittest

import json
from pathlib import Path

from inek3.ecg.build_dataset import build_row
from inek3.ecg.evaluate import select_truth
from inek3.ecg.labels import EcgRecord, rate_consistent_rhythms, relabel_rhythms
from inek3.ecg.render import RenderJob
from inek3.ecg.report import build_answer, parse_answer


def _rec(rhythms, hr, codes=None, ecg_id=1):
    codes = set(rhythms) if codes is None else set(codes)
    return EcgRecord(ecg_id=ecg_id, patient_id=7, fold=3, record="r", superclasses=frozenset({"NORM"}),
                     rhythms=frozenset(rhythms), age=60.0, sex=0, device="CS-12", noisy=False, pacemaker=False,
                     heart_rate=hr, scp_codes=frozenset(codes))


class RateConsistentRhythms(unittest.TestCase):
    def test_sr_under_60_becomes_sbrad_when_12sl_agrees(self):
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 55.2), frozenset({"SBRAD", "NSR"})), {"SBRAD"})
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 44.0), frozenset({"MSBRAD"})), {"SBRAD"})

    def test_sr_under_60_without_12sl_is_dropped(self):
        self.assertIsNone(rate_consistent_rhythms(_rec({"SR"}, 55.0), frozenset({"NSR"})))

    def test_rounding_follows_the_heart_rate_line(self):
        # 59.6 is written "60 bpm": SR stays SR. 59.4 is written "59 bpm": SBRAD.
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 59.6), frozenset({"SBRAD"})), {"SR"})
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 59.4), frozenset({"SBRAD"})), {"SBRAD"})
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 100.4), frozenset({"STACH"})), {"SR"})
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 100.6), frozenset({"STACH"})), {"STACH"})

    def test_sr_over_100(self):
        self.assertEqual(rate_consistent_rhythms(_rec({"SR"}, 104.0), frozenset({"STACH"})), {"STACH"})
        self.assertIsNone(rate_consistent_rhythms(_rec({"SR"}, 104.0), frozenset({"NSR"})))

    def test_contradicting_sbrad_and_stach_are_dropped(self):
        self.assertIsNone(rate_consistent_rhythms(_rec({"SBRAD"}, 83.0), frozenset({"SBRAD"})))
        self.assertIsNone(rate_consistent_rhythms(_rec({"STACH"}, 96.0), frozenset({"STACH"})))
        self.assertEqual(rate_consistent_rhythms(_rec({"SBRAD"}, 48.0), frozenset()), {"SBRAD"})

    def test_no_rhythm_statement(self):
        self.assertEqual(rate_consistent_rhythms(_rec(set(), 72.0, {"SARRH"}), frozenset()), {"SR"})
        self.assertEqual(rate_consistent_rhythms(_rec(set(), 52.0, {"SARRH"}), frozenset({"SBRAD"})), {"SBRAD"})
        self.assertEqual(rate_consistent_rhythms(_rec(set(), 140.0, {"AFLT"}), frozenset()), frozenset())
        self.assertIsNone(rate_consistent_rhythms(_rec(set(), 72.0, {"NORM"}), frozenset()))

    def test_afib_kept_at_any_rate(self):
        self.assertEqual(rate_consistent_rhythms(_rec({"AFIB"}, 130.0), frozenset({"AFIB", "RVR"})), {"AFIB"})
        self.assertEqual(rate_consistent_rhythms(_rec({"AFIB"}, 50.0), frozenset()), {"AFIB"})

    def test_relabel_drops_and_keeps_other_fields(self):
        recs = [_rec({"SR"}, 55.0, ecg_id=1), _rec({"SR"}, 55.0, ecg_id=2), _rec(set(), 70.0, {"NORM"}, ecg_id=3)]
        out = relabel_rhythms(recs, {1: frozenset({"SBRAD"})})
        self.assertEqual([r.ecg_id for r in out], [1])
        self.assertEqual(out[0].rhythms, {"SBRAD"})
        self.assertEqual(out[0].heart_rate, 55.0)
        self.assertEqual(out[0].superclasses, {"NORM"})

    def test_answer_lines_agree_with_heart_rate_line(self):
        rec = relabel_rhythms([_rec({"SR"}, 57.0)], {1: frozenset({"SBRAD"})})[0]
        parsed = parse_answer(build_answer(rec, with_heart_rate=True))
        self.assertTrue(parsed.statements["SBRAD"])
        self.assertFalse(parsed.statements["SR"])
        self.assertEqual(parsed.heart_rate, 57.0)


class RowColumns(unittest.TestCase):
    JOB = RenderJob(record=Path("/r"), variant="clean", seed=1, dest=Path("/i/1.jpg"), size=(2016, 1568))

    def test_rate_build_row(self):
        rec = relabel_rhythms([_rec({"SR"}, 57.0)], {1: frozenset({"SBRAD"})})[0]
        row = build_row(rec, self.JOB, True, "rate", rate_rhythms=rec.rhythms)
        self.assertEqual((row["rhythms"], row["rhythms_ptbxl"], row["rhythms_rate"]), (["SBRAD"], ["SR"], ["SBRAD"]))
        self.assertIn("SBRAD: yes", json.loads(row["prompt"])[1]["content"])

    def test_ptbxl_build_row_keeps_both_label_sets(self):
        rec = _rec({"SR"}, 55.0)
        dropped = build_row(rec, self.JOB, True, "ptbxl", rate_rhythms=None)
        kept = build_row(rec, self.JOB, True, "ptbxl", rate_rhythms=frozenset({"SBRAD"}))
        self.assertEqual((dropped["rhythms"], dropped["rhythms_rate"]), (["SR"], None))
        self.assertIn("SR: yes", json.loads(kept["prompt"])[1]["content"])
        self.assertNotIn("rhythms_rate", build_row(rec, self.JOB, True))

    def test_select_truth(self):
        rows = [{"ecg_id": 1, "rhythms": ["SR"], "rhythms_ptbxl": ["SR"], "rhythms_rate": ["SBRAD"]},
                {"ecg_id": 2, "rhythms": ["SR"], "rhythms_ptbxl": ["SR"], "rhythms_rate": None}]
        self.assertEqual([r["rhythms"] for r in select_truth(rows, "rhythms_rate")], [["SBRAD"]])
        self.assertEqual(len(select_truth(rows, "rhythms_ptbxl")), 2)
        with self.assertRaises(KeyError):
            select_truth([{"ecg_id": 3, "rhythms": []}], "rhythms_rate")


if __name__ == "__main__":
    unittest.main()
