"""CPU tests of the eval command's parts: the frozen fold-10 split, image paths, the training prevalence, balanced
accuracy, the floors and the prevalence decision rule."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inek3.ecg import evaluate
from inek3.ecg.fold10_split import EXCLUDED_FILE, SPLITS_DIR, load_split, read_excluded
from inek3.ecg.labels import read_ecg_ids
from inek3.ecg.predict import resolve_image
from inek3.ecg.prevalence import training_prevalence
from inek3.ecg import run_eval
from inek3.ecg.run_eval import select_rows

SPLIT = SPLITS_DIR / "fold10-v1.json"


def _row(ecg_id, supers, rhythms, hr=70.0, patient=None, variant="clean"):
    return {"ecg_id": ecg_id, "patient_id": ecg_id if patient is None else patient, "variant": variant,
            "superclasses": supers, "rhythms": rhythms, "heart_rate": hr}


def _pred(ecg_id, yes, probs=None, boxed=None, hr=70.0):
    names = ("SR", "AFIB", "STACH", "SBRAD", "NORM", "MI", "STTC", "CD", "HYP")
    return {"ecg_id": ecg_id, "variant": "clean", "condition": "image",
            "statements": {n: n in yes for n in names},
            "statement_probs": {n: (probs or {}).get(n) for n in names},
            "boxed": sorted(boxed if boxed is not None else [n for n in yes if n in evaluate.SUPERCLASSES]),
            "heart_rate": hr, "abstained": False}


class TestSplit(unittest.TestCase):
    def test_committed_split_is_consistent(self):
        data = json.loads(SPLIT.read_text())
        split = load_split(SPLIT)
        self.assertEqual(len(split["frozen"]), data["frozen"]["records"])
        self.assertEqual(len(split["fresh"]), data["fresh"]["records"])
        self.assertEqual(len(split["frozen"]) + len(split["fresh"]), 1870)
        self.assertFalse(split["frozen"] & split["fresh"])
        self.assertFalse((split["frozen"] | split["fresh"]) & split["excluded"])
        self.assertEqual(set(read_excluded()), split["excluded"])
        self.assertEqual(data["counts"]["excluded"], 288)

    def test_halves_share_no_patient(self):
        # fresh.sh refuses any drawn record whose patient is in the final eval: no fresh record can trip that guard.
        split = load_split(SPLIT)
        self.assertFalse(split["frozen_patients"] & split["fresh_patients"])
        data = json.loads(SPLIT.read_text())
        self.assertEqual(len(split["frozen_patients"]), data["frozen"]["patients"])
        self.assertEqual(len(split["fresh_patients"]), data["fresh"]["patients"])

    def test_select_rows_keeps_one_half(self):
        split = load_split(SPLIT)
        frozen_id, fresh_id, excluded_id = min(split["frozen"]), min(split["fresh"]), min(split["excluded"])
        rows = [_row(i, ["NORM"], ["SR"]) for i in (frozen_id, fresh_id, excluded_id)]
        self.assertEqual([r["ecg_id"] for r in select_rows(rows, "frozen", SPLIT)], [frozen_id])
        self.assertEqual([r["ecg_id"] for r in select_rows(rows, "fresh", SPLIT)], [fresh_id])
        self.assertEqual(len(select_rows(rows, "all", SPLIT)), 3)
        with self.assertRaises(SystemExit):
            select_rows([_row(excluded_id, ["NORM"], ["SR"])], "frozen", SPLIT)


class TestReadEcgIds(unittest.TestCase):
    def test_every_id_file_format(self):
        self.assertEqual(read_ecg_ids(EXCLUDED_FILE), set(read_excluded()))  # TSV with a header line
        with tempfile.TemporaryDirectory() as tmp:
            for name, text, ids in (
                ("a.jsonl", '{"ecg_id": 5, "x": 1}\n\n{"ecg_id": 7}\n', {5, 7}),
                ("b.txt", "5\n7\n", {5, 7}),
                ("c.csv", "ecg_id,reason\n5,probe\n", {5}),
            ):
                path = Path(tmp) / name
                path.write_text(text)
                self.assertEqual(read_ecg_ids(path), ids)
            bad = Path(tmp) / "bad.txt"
            bad.write_text("5\nseven\n")
            with self.assertRaises(ValueError):
                read_ecg_ids(bad)


class TestHubData(unittest.TestCase):
    def test_local_path_and_hub_spec(self):
        self.assertEqual(run_eval.resolve_data("runs/test.jsonl", Path("/c")), Path("runs/test.jsonl"))
        calls = []

        def fake_snapshot(**kwargs):
            calls.append(kwargs)
            return "/snap"

        import huggingface_hub

        real = huggingface_hub.snapshot_download
        huggingface_hub.snapshot_download = fake_snapshot
        try:
            path = run_eval.resolve_data("hf:inek3/ecg-eval@abc123:test.jsonl", Path("/c"))
        finally:
            huggingface_hub.snapshot_download = real
        self.assertEqual(path, Path("/snap/test.jsonl"))
        self.assertEqual(calls[0]["repo_id"], "inek3/ecg-eval")
        self.assertEqual(calls[0]["revision"], "abc123")
        self.assertEqual(calls[0]["repo_type"], "dataset")
        self.assertIn("images/**", calls[0]["allow_patterns"])
        with self.assertRaises(SystemExit):
            run_eval.resolve_data("hf:inek3/ecg-eval", Path("/c"))


class TestImagePaths(unittest.TestCase):
    def test_relative_and_moved_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "images" / "test" / "full" / "clean" / "9.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"x")
            self.assertEqual(resolve_image("images/test/full/clean/9.jpg", root), image)
            self.assertEqual(resolve_image("/mnt/halo/ecg/final/images/test/full/clean/9.jpg", root), image)
            self.assertEqual(resolve_image(str(image), None), image)
            self.assertEqual(resolve_image(str(image), Path("/nowhere")), image)  # present absolute paths win


class TestPrevalence(unittest.TestCase):
    def test_counts_every_ecg_row_and_skips_abstention_rows(self):
        rows = [_row(1, ["HYP"], ["SR"]), _row(1, ["HYP"], ["SR"]), _row(2, ["NORM"], ["SBRAD"]),
                _row(3, [], [], variant="abstain-blank"), _row(4, ["MI"], ["AFIB"])]
        pi = training_prevalence(rows)
        self.assertAlmostEqual(pi["HYP"], 0.5)  # the copy of record 1 counts, as oversampling does
        self.assertAlmostEqual(pi["SBRAD"], 0.25)
        self.assertAlmostEqual(pi["SR"], 0.5)


class TestScores(unittest.TestCase):
    def setUp(self):
        self.rows = [_row(1, ["NORM"], ["SR"]), _row(2, ["MI"], ["SR"]), _row(3, ["HYP"], ["AFIB"]),
                     _row(4, ["NORM"], ["SR"])]

    def test_balanced_accuracy_is_half_for_a_constant_answer(self):
        preds = [_pred(i, {"SR", "NORM"}) for i in range(1, 5)]
        table = evaluate.build_table(self.rows, preds, "image")
        for names in (evaluate.SUPERCLASSES, evaluate.RHYTHMS):
            self.assertAlmostEqual(evaluate._balanced_accuracy_on(table, names)(np.arange(4)), 0.5)

    def test_perfect_reader_has_balanced_accuracy_one(self):
        preds = [_pred(r["ecg_id"], set(r["superclasses"]) | set(r["rhythms"])) for r in self.rows]
        table = evaluate.build_table(self.rows, preds, "image")
        self.assertAlmostEqual(evaluate._balanced_accuracy_on(table, evaluate.SUPERCLASSES)(np.arange(4)), 1.0)
        self.assertAlmostEqual(evaluate._jaccard_on(table)(np.arange(4)), 1.0)

    def test_floors(self):
        floors = evaluate.floors(self.rows)
        self.assertAlmostEqual(floors["jaccard_always_norm"], 0.5)
        self.assertEqual(floors["balanced_accuracy_constant"], 0.5)
        self.assertAlmostEqual(floors["heart_rate_mae_predict_median"], 0.0)

    def test_prevalence_rule_uses_p_yes_only_where_read(self):
        # Record 3 is HYP; the model says no with P(yes) 0.2, above HYP's training prevalence 0.1: the rule says yes.
        preds = [_pred(1, {"SR", "NORM"}), _pred(2, {"SR"}, boxed=[]),
                 _pred(3, set(), probs={"HYP": 0.2}, boxed=[]), _pred(4, {"SR", "NORM"})]
        table = evaluate.with_prevalence_rule(evaluate.build_table(self.rows, preds, "image"),
                                              {n: 0.1 for n in evaluate.RHYTHMS + evaluate.SUPERCLASSES})
        hyp = table["names"].index("HYP")
        self.assertEqual(table["decision"][2, hyp], 0)
        self.assertEqual(table["decision_prevalence"][2, hyp], 1)
        mi = table["names"].index("MI")  # no P(yes) read: the model's own line stands
        self.assertEqual(table["decision_prevalence"][1, mi], table["decision"][1, mi])
        summary = evaluate.summarize(table)
        self.assertIn("prevalence_rule", summary)
        paired = evaluate.compare(table, table)  # the rule on both sides gives paired rule differences of zero
        self.assertAlmostEqual(paired["prevalence_rule_superclass_balanced_accuracy"]["diff"], 0.0)
        self.assertGreater(summary["prevalence_rule"]["superclass"]["balanced_accuracy"]["estimate"],
                           summary["superclass"]["balanced_accuracy"]["estimate"])


if __name__ == "__main__":
    unittest.main()
