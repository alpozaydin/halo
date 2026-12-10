"""Tests for lead layouts and the eval-only bw variant: kit command lines, the layout draw and train builds without
--layouts staying as they were."""

import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from inek3.ecg import render
from inek3.ecg.build_dataset import _ecg_id, build_jobs, build_repeat_jobs, build_row, main, resolve_layouts
from inek3.ecg.labels import EcgRecord

MEASUREMENTS = {"p_found": 1.0, "qrs_ms": 96.0, "axis_deg": 30.0}
# sha256 of the jobs, copies, kit command lines and rows of _train_build(), computed with the code of halo-private
# work at b45299a1 (before layouts existed). A train build without --layouts must reproduce it.
TRAIN_DIGEST = "2bfe70ebf9799706235923adbcdbf8e3e75d3e983865060f7ef67e56760623a3"
BASE_ARGV = ["-i", "r.dat", "-hea", "r.hea", "-o", "OUT", "-se", "7", "-st", "-1"]


def _rec(i: int) -> EcgRecord:
    rhythms = [("SR",), ("AFIB",), ("STACH",), ("SBRAD",)][i % 4]
    sup = [("NORM",), ("MI",), ("HYP",), ("CD", "STTC")][i % 4]
    return EcgRecord(ecg_id=i, patient_id=1000 + i, fold=1 + i % 8, record=f"records500/00000/{i:05d}_hr",
                     superclasses=frozenset(sup), rhythms=frozenset(rhythms), age=60.0, sex=0, device="CS-12",
                     noisy=False, pacemaker=False, heart_rate=45.0 + 2 * i)


def _job(variant: str, layout: str = render.DEFAULT_LAYOUT) -> render.RenderJob:
    return render.RenderJob(Path("r"), variant, 7, Path("out/x.jpg"), (2016, 1568), layout)


class BuildCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "records500/00000").mkdir(parents=True)
        self.records = [_rec(i) for i in range(1, 61)]
        for r in self.records:
            (self.root / f"{r.record}.hea").write_text("")

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, **overrides) -> argparse.Namespace:
        base = {"out": self.root / "out", "split": "train", "size": "full", "seed": 3, "photo_share": 0.5,
                "phone_share": 0.25, "variants": ["clean"], "ptbxl": self.root}
        return argparse.Namespace(**(base | overrides))

    def train_build(self, args: argparse.Namespace) -> list[render.RenderJob]:
        jobs = build_jobs(self.records, args)
        return jobs + build_repeat_jobs(self.records, jobs, args)


class TestKitArgv(unittest.TestCase):
    def test_training_variants_keep_their_command_lines(self):
        photo = ["--wrinkles", "--augment", "-rot", "5", "--store_config", "1"]
        for variant, extra in (("clean", []), ("photo", photo), ("phone", [])):
            self.assertEqual(render.kit_argv(_job(variant), "OUT"), BASE_ARGV + extra, variant)

    def test_layouts_and_bw_add_their_kit_flags(self):
        self.assertEqual(render.kit_argv(_job("clean", "6x2"), "OUT"),
                         BASE_ARGV + ["--num_columns", "2", "--full_mode", "None"])
        self.assertEqual(render.kit_argv(_job("clean", "12x1"), "OUT"),
                         BASE_ARGV + ["--num_columns", "1", "--full_mode", "None"])
        self.assertEqual(render.kit_argv(_job("bw"), "OUT"), BASE_ARGV + ["--random_bw", "1"])

    def test_photo_and_phone_compose_with_a_layout(self):
        self.assertEqual(render.kit_argv(_job("photo", "12x1"), "OUT"),
                         BASE_ARGV + list(render.VARIANT_FLAGS["photo"]) + list(render.LAYOUT_FLAGS["12x1"]))
        self.assertEqual(render.kit_argv(_job("phone", "6x2"), "OUT"), BASE_ARGV + list(render.LAYOUT_FLAGS["6x2"]))

    def test_flag_tables_cover_exactly_the_variants_and_layouts(self):
        self.assertEqual(tuple(render.VARIANT_FLAGS), render.VARIANTS + render.EVAL_VARIANTS)
        self.assertEqual(render.LAYOUT_FLAGS[render.DEFAULT_LAYOUT], ())
        self.assertEqual(set(render.LAYOUT_FLAGS), {"3x4", "6x2", "12x1"})

    def test_row_variant(self):
        self.assertEqual(render.row_variant("photo", "3x4"), "photo")
        self.assertEqual(render.row_variant("photo", "6x2"), "photo-6x2")


class TestTrainUnchanged(BuildCase):
    def test_a_train_build_without_layouts_matches_the_code_before_them(self):
        jobs = self.train_build(self.args())
        self.assertEqual(len(jobs), 92)  # 60 first images, 32 oversample copies
        by_id = {r.ecg_id: r for r in self.records}
        parts = []

        def rel(value) -> str:
            return str(value).replace(str(self.root), "ROOT")

        for j in jobs:
            row = build_row(by_id[_ecg_id(j)], j, True, "rate", rate_rhythms=frozenset({"SR"}),
                            measurements=MEASUREMENTS)
            parts.append([rel(j.record), j.variant, j.seed, rel(j.dest), list(j.size),
                          [rel(a) for a in render.kit_argv(j, "OUT")], rel(json.dumps(row))])
        self.assertEqual({j.variant for j in jobs}, {"clean", "photo", "phone"})
        self.assertEqual(hashlib.sha256(json.dumps(parts).encode()).hexdigest(), TRAIN_DIGEST)


class TestTrainLayouts(BuildCase):
    LAYOUTS = ("3x4", "6x2", "12x1")

    def test_the_variant_draw_and_seeds_stay_as_without_layouts(self):
        plain = self.train_build(self.args())
        mixed = self.train_build(self.args(layouts=self.LAYOUTS))
        def keys(jobs):
            return [(j.record, j.variant, j.seed) for j in jobs]

        self.assertEqual(keys(mixed), keys(plain))
        self.assertGreater(len({j.layout for j in mixed}), 1)
        for j in mixed:
            self.assertEqual(j.dest.parent.name, render.row_variant(j.variant, j.layout))
            self.assertEqual(j.layout, resolve_layouts(self.args(layouts=self.LAYOUTS), j.seed)[0])

    def test_the_draw_is_per_record_and_copy(self):
        args = self.args(layouts=self.LAYOUTS)
        once = {j.dest.name: j.layout for j in self.train_build(args)}
        self.assertEqual({j.dest.name: j.layout for j in self.train_build(args)}, once)
        alone = build_jobs(self.records[5:6], args)  # another record set: the record keeps its layout
        self.assertEqual(alone[0].layout, once[alone[0].dest.name])
        copies = [(name, layout) for name, layout in once.items() if "_r" in name]
        firsts = {name: layout for name, layout in once.items() if "_r" not in name}
        self.assertTrue(copies)
        self.assertTrue(any(layout != firsts[name.split("_r")[0] + ".jpg"] for name, layout in copies))

    def test_equal_weights(self):
        args = self.args(layouts=self.LAYOUTS)
        counts = Counter(resolve_layouts(args, seed)[0] for seed in range(3000))
        self.assertEqual(set(counts), set(self.LAYOUTS))
        for layout, n in counts.items():
            self.assertTrue(900 <= n <= 1100, (layout, n))

    def test_the_draw_does_not_mirror_the_kits_stream(self):
        # _render seeds the kit's random with the render seed; an unsalted draw would repeat its first bits
        args = self.args(layouts=self.LAYOUTS)
        same = sum(self.LAYOUTS.index(resolve_layouts(args, seed)[0]) == random.Random(seed).getrandbits(2)
                   for seed in range(3000))
        self.assertLess(same / 3000, 0.35)  # 0.25 when independent, about 0.75 when mirrored

    def test_rows_name_the_layout(self):
        job = next(j for j in self.train_build(self.args(layouts=self.LAYOUTS)) if j.layout == "6x2")
        row = build_row(self.records[_ecg_id(job) - 1], job, True, measurements=MEASUREMENTS)
        self.assertEqual(row["variant"], f"{job.variant}-6x2")
        self.assertEqual(json.loads(row["prompt"])[0]["content"][0]["image"], str(job.dest))


class TestEvalLayouts(BuildCase):
    def test_eval_splits_render_every_record_in_each_layout(self):
        args = self.args(split="val", photo_share=None, variants=["clean"], layouts=("6x2", "12x1"))
        jobs = build_jobs(self.records[:4], args)
        self.assertEqual([(_ecg_id(j), render.row_variant(j.variant, j.layout)) for j in jobs],
                         [(r.ecg_id, v) for r in self.records[:4] for v in ("clean-6x2", "clean-12x1")])
        self.assertEqual(len({j.dest for j in jobs}), 8)
        self.assertEqual({j.seed for j in jobs if _ecg_id(j) == 1}, {3_000_001})  # the record's own render seed

    def test_bw_on_an_eval_split(self):
        jobs = build_jobs(self.records[:2], self.args(split="val", photo_share=None, variants=["phone", "bw"]))
        self.assertEqual([(j.variant, j.layout, j.dest.parent.name) for j in jobs],
                         [("phone", "3x4", "phone"), ("bw", "3x4", "bw")] * 2)


class TestArgumentGuards(unittest.TestCase):
    BASE = ["build_dataset", "--ptbxl", "/nonexistent", "--kit", "/nonexistent", "--out", "/nonexistent"]

    def exits(self, extra: list[str]) -> str:
        argv, sys.argv = sys.argv, self.BASE + extra
        try:
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
                main()
        finally:
            sys.argv = argv
        self.assertEqual(caught.exception.code, 2)
        return err.getvalue()

    def test_bw_is_refused_for_the_train_split(self):
        self.assertIn("eval-only", self.exits(["--split", "train", "--variants", "clean,bw"]))

    def test_unknown_or_repeated_layouts_are_refused(self):
        self.assertIn("--layouts takes distinct names", self.exits(["--split", "val", "--layouts", "3x4,4x3"]))
        self.assertIn("--layouts takes distinct names", self.exits(["--split", "val", "--layouts", "6x2,6x2"]))

    def test_unknown_variant_lists_the_eval_ones(self):
        self.assertIn("'bw'", self.exits(["--split", "val", "--variants", "sepia"]))


if __name__ == "__main__":
    unittest.main()
