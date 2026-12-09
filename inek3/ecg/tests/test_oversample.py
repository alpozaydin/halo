"""Tests for --oversample: repeat factors, extra renders and the first-copy draw staying unchanged."""

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from inek3.ecg.build_dataset import _copy, _ecg_id, build_jobs, build_repeat_jobs, main, repeat_factor
from inek3.ecg.labels import EcgRecord


def _rec(ecg_id, rhythms=("SR",), sup=("NORM",), hr=72.0):
    return EcgRecord(ecg_id=ecg_id, patient_id=ecg_id, fold=1, record=f"records500/00000/{ecg_id:05d}_hr",
                     superclasses=frozenset(sup), rhythms=frozenset(rhythms), age=60.0, sex=0, device="CS-12",
                     noisy=False, pacemaker=False, heart_rate=hr)


class Oversample(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "records500/00000").mkdir(parents=True)
        self.records = [_rec(1), _rec(2, ("AFIB",), hr=80.0), _rec(3, ("AFIB",), hr=130.0), _rec(4, ("STACH",), hr=110.0),
                        _rec(5, sup=("HYP",)), _rec(6, ("SBRAD",), hr=45.0), _rec(7, ("SR",), hr=108.0)] + \
                       [_rec(i) for i in range(8, 60)]
        for r in self.records:
            (root / f"{r.record}.hea").write_text("")
        self.args = argparse.Namespace(out=root / "out", split="train", size="full", seed=3, photo_share=0.5,
                                       variants=["clean"], ptbxl=root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_factors(self):
        f = {r.ecg_id: repeat_factor(r) for r in self.records[:7]}
        self.assertEqual(f, {1: 1.0, 2: 2.0, 3: 1.3, 4: 2.0, 5: 1.5, 6: 1.5, 7: 1.5})

    def test_extra_renders(self):
        jobs = build_jobs(self.records, self.args)
        extra = build_repeat_jobs(self.records, jobs, self.args)
        first = {_ecg_id(j): j for j in jobs}
        self.assertEqual(sum(_ecg_id(j) == 2 for j in extra), 1)  # factor 2.0: exactly one extra copy
        self.assertEqual(sum(_ecg_id(j) == 4 for j in extra), 1)
        self.assertFalse(any(_ecg_id(j) == 1 or _ecg_id(j) >= 8 for j in extra))  # plain records never repeat
        for j in extra:
            base = first[_ecg_id(j)]
            self.assertNotEqual(j.variant, base.variant)  # copy 1 is the other view
            self.assertNotEqual(j.seed, base.seed)
            self.assertNotEqual(j.dest, base.dest)
            self.assertEqual(j.dest.parent.name, j.variant)
            self.assertEqual(_copy(j), 1)
        self.assertEqual(len({j.dest for j in jobs + extra}), len(jobs) + len(extra))

    def test_first_copies_unchanged(self):
        a = build_jobs(self.records, self.args)
        build_repeat_jobs(self.records, a, self.args)
        b = build_jobs(self.records, self.args)
        self.assertEqual(a, b)


class ArgumentGuards(unittest.TestCase):
    BASE = ["build_dataset", "--ptbxl", "/nonexistent", "--kit", "/nonexistent", "--out", "/nonexistent"]

    def _exits(self, extra):
        argv, sys.argv = sys.argv, self.BASE + extra
        try:
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as cm:
                main()
        finally:
            sys.argv = argv
        self.assertEqual(cm.exception.code, 2)
        return err.getvalue()

    def test_twelve_sl_without_heart_rates_fails(self):
        msg = self._exits(["--split", "val", "--twelve-sl", "/x.csv"])
        self.assertIn("--twelve-sl needs --heart-rates", msg)

    def test_oversample_with_two_variants_fails(self):
        msg = self._exits(["--split", "train", "--oversample", "--variants", "clean,photo"])
        self.assertIn("one first image per record", msg)

    def test_rate_without_twelve_sl_fails(self):
        msg = self._exits(["--split", "train", "--rhythm-labels", "rate", "--heart-rates", "/h.csv",
                           "--heart-rate-column", "HR_Ventr_Global"])
        self.assertIn("needs --twelve-sl", msg)


if __name__ == "__main__":
    unittest.main()
