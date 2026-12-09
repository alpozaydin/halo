"""Offline tests of inek3.ecg.fresh: no network, no kit, no rendering."""

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from inek3.ecg import fresh, render
from inek3.ecg.build_dataset import build_row
from inek3.ecg.labels import EcgRecord
from inek3.ecg.report import STATEMENTS, build_answer, build_question, parse_answer


def _record(ecg_id: int, patient_id: int, fold: int = 10) -> EcgRecord:
    return EcgRecord(ecg_id=ecg_id, patient_id=patient_id, fold=fold, record=f"records500/00000/{ecg_id:05d}_hr",
                     superclasses=frozenset({"MI", "CD"}), rhythms=frozenset({"SR"}), age=60.0, sex=0,
                     device="CS-12", noisy=False, pacemaker=False, heart_rate=71.4)


def _row(record: EcgRecord, path: str, with_rate: bool = False) -> dict:
    job = render.RenderJob(record=Path(record.record), variant="clean", seed=1, dest=Path(path), size=(2016, 1568))
    return build_row(record, job, with_rate)


class TestQuestion(unittest.TestCase):
    def test_primary_prompt_is_the_training_prompt(self):
        for rate in (False, True):
            self.assertEqual(fresh.resolve_question(rate, "train", 5), build_question(rate))

    def test_paraphrases_differ_but_keep_the_protocol(self):
        for rate in (False, True):
            for i in range(len(fresh.PARAPHRASES)):
                q = fresh.resolve_question(rate, "paraphrase", i)
                self.assertNotEqual(q, build_question(rate))
                self.assertIn("'<NAME>: yes'", q)
                self.assertIn("\\boxed{...}", q)
                self.assertEqual(q.split("\n", 1)[1], build_question(rate).split("\n", 1)[1])  # same statement list
                self.assertEqual("Heart rate: <n> bpm" in q, rate)

    def test_measurement_format_asks_the_training_question(self):
        # format (b): the training rows ask for the measurement lines first; fresh items must ask the same question
        train = build_question(True, with_measurements=True)
        self.assertEqual(fresh.resolve_question(True, "train", 3, True), train)
        for i in range(len(fresh.PARAPHRASES)):
            q = fresh.resolve_question(True, "paraphrase", i, True)
            self.assertNotEqual(q, train)
            self.assertIn("'QRS axis: <n> deg'", q)
            self.assertNotIn("After that, state the heart rate", q)  # the rate is a measurement line here
            self.assertEqual(q.split("\n", 1)[1], train.split("\n", 1)[1])

    def test_measurement_answer_parses(self):
        record = _record(9, 1)
        answer = build_answer(record, True, {"p_found": 1.0, "qrs_ms": 96.0, "axis_deg": 30.0})
        self.assertTrue(answer.startswith("Heart rate:"))
        parsed = parse_answer(answer)
        self.assertTrue(parsed.complete)
        self.assertEqual(parsed.heart_rate, round(record.heart_rate))  # the answer states a whole bpm

    def test_reference_answer_still_parses(self):
        record = _record(9, 1)
        parsed = parse_answer(build_answer(record, True))
        self.assertTrue(parsed.complete)
        self.assertEqual(parsed.boxed, frozenset({"MI", "CD"}))
        self.assertEqual(set(parsed.statements), set(STATEMENTS))


class TestOverlap(unittest.TestCase):
    def test_shared_records_and_patients_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.jsonl"
            train.write_text(json.dumps(_row(_record(5, 50, fold=3), "/x/5.jpg")) + "\n")
            rows = [_row(_record(9, 1), "/y/9.jpg"), _row(_record(5, 50), "/y/5.jpg")]
            report = fresh.overlap_report(rows, [train])
        self.assertEqual(report["shared_ecg_ids"], [5])
        self.assertEqual(report["shared_patients"], 1)
        self.assertEqual(report["question_identical_to_a_training_question"], 2)

    def test_ngrams(self):
        self.assertEqual(len(fresh.ngrams("a b c d e f g h i", 8)), 2)


class TestHashes(unittest.TestCase):
    def test_dhash_is_stable_and_sized(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            img = Image.new("L", (64, 48))
            img.putdata([(x * 7 + y * 3) % 256 for y in range(48) for x in range(64)])
            img.save(path)
            self.assertEqual(fresh.dhash(path), fresh.dhash(path))
            self.assertEqual(len(fresh.dhash(path)), 64)

    def test_kit_pin_list_is_complete(self):
        names = {name for name, _ in fresh.KIT_FILES}
        for needed in ("gen_ecg_image_from_data.py", "extract_leads.py", "ecg_plot.py", "helper_functions.py",
                       "config.yaml", "CreasesWrinkles/creases.py", "ImageAugmentation/augment.py",
                       "TemplateFiles/generate_template.py"):
            self.assertIn(needed, names)
        self.assertEqual(sum(n.startswith("Fonts/") for n in names), 10)  # random.choice draws over all ten
        self.assertEqual(sum(n.startswith("CreasesWrinkles/wrinkles-dataset/") for n in names), 19)


class TestReadOnlyInputs(unittest.TestCase):
    """--ptbxl and --heart-rates name user trees (Alp's Modal volume, a read-only mount); nothing may be written there."""

    def _tree(self, tmp: Path) -> tuple[Path, Path, dict]:
        ptbxl, plus = tmp / "ptb-xl-1.0.3", tmp / "ptb-xl-plus"  # Alp's layout: ptb-xl-plus is a sibling
        ptbxl.mkdir()
        plus.mkdir()
        pinned = {}
        for folder, name in ((ptbxl, "ptbxl_database.csv"), (ptbxl, "scp_statements.csv"), (plus, "12sl_features.csv")):
            data = f"fake {name}\n".encode()
            (folder / name).write_bytes(data)
            pinned[name] = hashlib.sha256(data).hexdigest()
        for path in (ptbxl / "ptbxl_database.csv", ptbxl / "scp_statements.csv", plus / "12sl_features.csv", ptbxl, plus):
            path.chmod(stat.S_IRUSR | stat.S_IXUSR if path.is_dir() else stat.S_IRUSR)
        return ptbxl, plus, pinned

    def _listing(self, *folders: Path) -> dict:
        return {str(p): sorted(os.listdir(p)) for p in folders}

    def test_local_tree_is_checked_and_never_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ptbxl, plus, pinned = self._tree(tmp)
            cache = tmp / "cache"
            try:
                before = self._listing(ptbxl, plus)
                fresh.check_local_metadata(ptbxl, pinned)  # no SHA256SUMS.txt needed for a local tree
                table = fresh.resolve_heart_rate_table(plus / "12sl_features.csv", cache, pinned)
                self.assertEqual(table, plus / "12sl_features.csv")
                self.assertEqual(self._listing(ptbxl, plus), before)
                self.assertFalse(cache.exists())  # a given table is not copied or fetched
            finally:
                for path in (ptbxl, plus):
                    path.chmod(stat.S_IRWXU)

    def test_wrong_or_missing_metadata_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ptbxl, plus, pinned = self._tree(tmp)
            try:
                with self.assertRaises(ValueError):
                    fresh.check_local_metadata(ptbxl, {**pinned, "scp_statements.csv": "0" * 64})
                with self.assertRaises(ValueError):
                    fresh.resolve_heart_rate_table(plus / "12sl_features.csv", tmp / "cache",
                                                   {**pinned, "12sl_features.csv": "0" * 64})
                with self.assertRaises(FileNotFoundError):
                    fresh.check_local_metadata(plus, pinned)
            finally:
                for path in (ptbxl, plus):
                    path.chmod(stat.S_IRWXU)


class TestGuards(unittest.TestCase):
    def test_render_module_has_the_seeding_fix(self):
        # random, numpy and imgaug are seeded in _render; the kit's directory listings are sorted (patch 0001)
        self.assertIn("sorted-listdir", getattr(render, "RENDER_SEEDING", ()))

    def test_team_seed_is_reserved(self):
        self.assertIn(0, fresh.TEAM_SEEDS)


if __name__ == "__main__":
    unittest.main()
