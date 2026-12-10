"""CPU tests of the eval command's parts: the frozen fold-10 split, image paths, the training prevalence, balanced
accuracy, the floors, the prevalence decision rule and the selection score S."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from inek3.ecg import evaluate, sweep_readout
from inek3.ecg.fold10_split import EXCLUDED_FILE, SPLITS_DIR, load_split, read_excluded
from inek3.ecg.labels import read_ecg_ids
from inek3.ecg import predict
from inek3.ecg.predict import resolve_image
from inek3.ecg.prevalence import training_prevalence
from inek3.ecg import run_eval
from inek3.ecg.run_eval import select_rows
from inek3.ecg.report import STATEMENTS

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
    @staticmethod
    def _row(image):
        content = [{"type": "text", "text": "Q"}] if image is None else [
            {"type": "image", "image": image}, {"type": "text", "text": "Q"}]
        return {"ecg_id": 1, "variant": "clean", "prompt": json.dumps([{"role": "user", "content": content}])}

    def _resolve(self, spec, inner, images):
        """resolve_data against a fake Hub whose snapshot holds a rows file naming ``images``; returns the path and
        every snapshot_download call."""
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snapshots" / ("c" * 40)

            def fake_snapshot(**kwargs):
                calls.append(kwargs)
                if len(calls) == 1:  # the rows file arrives with the first call
                    (snap / inner).parent.mkdir(parents=True)
                    _write_jsonl(snap / inner, [self._row(i) for i in images])
                return str(snap)

            with mock.patch("huggingface_hub.snapshot_download", fake_snapshot):
                path = run_eval.resolve_data(spec, Path("/c"))
            self.assertEqual(path, snap / inner)
        return calls

    def test_local_path_and_hub_spec(self):
        self.assertEqual(run_eval.resolve_data("runs/test.jsonl", Path("/c")), Path("runs/test.jsonl"))
        calls = self._resolve("hf:inek3/ecg-eval@abc123:test.jsonl", "test.jsonl",
                              ["images/test/full/clean/1.jpg", "images/test/full/clean/2.jpg", None])
        self.assertEqual(calls[0]["repo_id"], "inek3/ecg-eval")
        self.assertEqual(calls[0]["revision"], "abc123")
        self.assertEqual(calls[0]["repo_type"], "dataset")
        self.assertEqual(calls[0]["allow_patterns"], ["test.jsonl"])  # the rows first, nothing else
        self.assertEqual(calls[1]["allow_patterns"], ["images/test/full/clean/*"])  # then only their image folders
        self.assertEqual(calls[1]["revision"], "c" * 40)  # from the commit the rows came from
        with self.assertRaises(SystemExit):
            run_eval.resolve_data("hf:inek3/ecg-eval", Path("/c"))

    def test_only_the_folders_the_rows_name(self):
        # Rows in a subfolder; one built on Modal names an absolute /mnt/halo path, read from its images/ part on.
        calls = self._resolve("hf:inek3/ecg-data@abc123:eval/test.jsonl", "eval/test.jsonl",
                              ["images/test/full/clean/1.jpg", "/mnt/halo/ecg/final/images/test/full/photo/1.jpg"])
        self.assertEqual(calls[1]["allow_patterns"], ["eval/images/test/full/clean/*", "eval/images/test/full/photo/*"])
        self.assertFalse(any("images/**" in p or p.startswith("images/") for c in calls for p in c["allow_patterns"]))
        self.assertEqual(len(self._resolve("hf:inek3/ecg-data@abc123:controls.jsonl", "controls.jsonl", [None])), 1)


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


def _answer(yes: set, hr: float = 70.0) -> str:
    """An answer in the trained format: nine statement lines, the heart rate and the boxed superclass set."""
    lines = [f"{n}: {'yes' if n in yes else 'no'}" for n in STATEMENTS]
    lines.append(f"Heart rate: {round(hr)} bpm")
    return "\n".join(lines + ["\\boxed{" + ", ".join(n for n in evaluate.SUPERCLASSES if n in yes) + "}"])


def _write_jsonl(path: Path, items: list[dict]) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in items))
    return path


class TestSelectionScore(unittest.TestCase):
    """S in run_eval's block is the sweep's S: mean of superclass BA and rate-label rhythm BA from the answer text."""

    # (superclasses, PTB-XL rhythms, rate-consistent rhythms or None); two ECGs per patient
    LABELS = [(["NORM"], ["SR"], ["SR"]), (["MI"], ["AFIB"], ["AFIB"]), (["STTC", "HYP"], ["STACH"], ["STACH"]),
              (["CD"], ["SR"], ["SBRAD"]), (["MI", "CD"], ["SR"], None), (["NORM"], ["SR"], ["SR"]),
              (["HYP"], ["AFIB"], ["AFIB"]), (["STTC"], ["SR"], ["SR"]), (["CD"], ["SBRAD"], ["SBRAD"]),
              (["MI"], ["SR"], ["STACH"]), (["NORM"], ["SR"], ["SR"]), (["STTC", "MI"], [], None)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rows = [{"ecg_id": i, "patient_id": 100 + i // 2, "variant": v, "superclasses": s, "rhythms": r,
                      "rhythms_rate": rate, "heart_rate": 60.0 + i}
                     for v in ("clean", "photo") for i, (s, r, rate) in enumerate(self.LABELS)]
        self.rows_path = _write_jsonl(self.dir / "rows.jsonl", self.rows)

    def tearDown(self):
        self.tmp.cleanup()

    def _preds(self, name: str, read) -> Path:
        """``read(row)`` gives the statements answered yes; every answer is an image-condition answer."""
        return _write_jsonl(self.dir / f"{name}.jsonl", [
            {"ecg_id": r["ecg_id"], "variant": r["variant"], "condition": "image", "content": _answer(read(r)),
             "statement_probs": dict.fromkeys(STATEMENTS)} for r in self.rows])

    def _reports(self, preds: Path, base: Path | None = None) -> dict:
        """What run_eval's evaluate calls report on the clean rows, one report per rhythm label set."""
        out = {}
        for field in ("rhythms", "rhythms_rate"):
            rows = evaluate.select_truth([r for r in self.rows if r["variant"] == "clean"], field)
            table = evaluate.build_table(rows, evaluate.read_predictions(preds), "image")
            entry = {"model": evaluate.summarize(table)}
            if base is not None:
                entry["vs_base"] = evaluate.compare(evaluate.build_table(rows, evaluate.read_predictions(base),
                                                                         "image"), table)
            out[field] = {"n_ecgs": len(rows), "variant": "clean", "floors": evaluate.floors(rows),
                          "conditions": {"image": entry}}
        return out

    def test_s_is_the_mean_of_the_two_printed_balanced_accuracies(self):
        # A reader that gets every other superclass line and the PTB-XL rhythms (not the rate labels) right.
        noisy = self._preds("noisy", lambda r: set(r["superclasses"][:1]) | set(r["rhythms"]) | (
            {"NORM"} if r["ecg_id"] % 3 == 0 else set()))
        sel = sweep_readout.selection(self.rows_path, noisy, "clean")
        reports = self._reports(noisy)
        sup = reports["rhythms"]["conditions"]["image"]["model"]["superclass"]["balanced_accuracy"]["estimate"]
        rhy = reports["rhythms_rate"]["conditions"]["image"]["model"]["rhythm"]["balanced_accuracy"]["estimate"]
        self.assertAlmostEqual(sel["sup_ba"], sup)
        self.assertAlmostEqual(sel["rhy_ba_rate"], rhy)
        self.assertAlmostEqual(sel["S"], 0.5 * (sup + rhy))
        self.assertLessEqual(sel["S_low"], sel["S"])
        self.assertGreaterEqual(sel["S_high"], sel["S"])
        self.assertEqual((sel["n_records"], sel["n_rate_labelled"]), (12, 10))
        self.assertNotIn("S_rule", sel)

    def test_paired_difference_and_variant(self):
        perfect = self._preds("perfect", lambda r: set(r["superclasses"]) | set(r["rhythms_rate"] or []))
        flat = self._preds("flat", lambda r: {"SR", "NORM"})
        sel = sweep_readout.selection(self.rows_path, perfect, "clean", None, flat)
        self.assertAlmostEqual(sel["S"], 1.0)
        self.assertAlmostEqual(sel["base_S"], 0.5)  # any constant answer scores 0.5
        self.assertAlmostEqual(sel["S_minus_base"], 0.5)
        self.assertAlmostEqual(sel["sup_ba_minus_base"], 0.5)
        mixed = self._preds("mixed", lambda r: {"SR", "NORM"} if r["variant"] == "photo"
                            else set(r["superclasses"]) | set(r["rhythms_rate"] or []))
        self.assertAlmostEqual(sweep_readout.selection(self.rows_path, mixed, "photo")["S"], 0.5)
        self.assertAlmostEqual(sweep_readout.selection(self.rows_path, mixed, "clean")["S"], 1.0)
        prev = dict.fromkeys(STATEMENTS, 0.5)  # no P(yes) read: the rule keeps every written line
        ruled = sweep_readout.selection(self.rows_path, perfect, "clean", prev, flat)
        self.assertAlmostEqual(ruled["S_rule"], 1.0)
        self.assertAlmostEqual(ruled["S_rule_minus_base"], 0.5)

    def test_block_and_missing_rate_labels(self):
        perfect = self._preds("perfect", lambda r: set(r["superclasses"]) | set(r["rhythms_rate"] or []))
        flat = self._preds("flat", lambda r: {"SR", "NORM"})
        sel = sweep_readout.selection(self.rows_path, perfect, "clean", None, flat)
        setting = {"effort": "low", "route": "user", "vllm_image": "test"}
        text = run_eval.block("ecg", 0, setting, self._reports(perfect, flat), None, sel)
        lines = text.splitlines()
        self.assertEqual(lines[1], "PRIMARY (decision level, chance = 0.500)")
        self.assertTrue(lines[2].startswith("  S (selection score)                  1.000 [1.000, 1.000]"), lines[2])
        self.assertIn("  S (selection score)            +0.500 [+0.500, +0.500]   base S 0.500", lines)
        no_rate = _write_jsonl(self.dir / "no-rate.jsonl", [{k: v for k, v in r.items() if k != "rhythms_rate"}
                                                            for r in self.rows])
        self.assertIsNone(sweep_readout.selection(no_rate, perfect, "clean"))
        self.assertIn("n/a", run_eval.block("ecg", 0, setting, self._reports(perfect), None, None).splitlines()[2])


class TestResume(unittest.TestCase):
    """A second run into the same answer file or --out must never skip rows it did not answer."""

    SETTING = {"model": "ecg", "seed": 0, "reasoning_effort": "low", "mode": "route-user"}

    @staticmethod
    def _row(ecg_id, variant="clean", size="full"):
        image = f"images/val/{size}/{variant}/{ecg_id}.jpg"
        prompt = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Q"}]}]
        return {"ecg_id": ecg_id, "patient_id": ecg_id, "variant": variant, "prompt": json.dumps(prompt),
                "superclasses": ["NORM"], "rhythms": ["SR"], "heart_rate": 70.0}

    def _answer(self, row, **setting):
        return {"ecg_id": row["ecg_id"], "variant": row["variant"], "condition": "image",
                "image": predict.image_ref(row), **{**self.SETTING, **setting}}

    def test_same_rows_resume_and_another_variant_is_answered(self):
        clean, photo = self._row(1), self._row(1, "photo")
        done = predict.resume_keys([self._answer(clean)], [clean, photo], self.SETTING, Path("x"))
        self.assertEqual(done, {(1, "clean", "image")})  # the photo row of the same ECG stays to do

    def test_another_image_under_the_same_key_is_refused(self):
        # A low-resolution build keeps the variant name "clean": its rows must not reuse the full-size answers.
        with self.assertRaises(SystemExit):
            predict.resume_keys([self._answer(self._row(1))], [self._row(1, size="low")], self.SETTING, Path("x"))
        old = {k: v for k, v in self._answer(self._row(1)).items() if k != "image"}  # answers from before the field
        self.assertEqual(predict.resume_keys([old], [self._row(1, size="low")], self.SETTING, Path("x")),
                         {(1, "clean", "image")})

    def test_another_route_or_model_is_refused(self):
        row = self._row(1)
        for other in ({"mode": "free"}, {"model": "base"}, {"seed": 1}, {"reasoning_effort": "high"}):
            with self.assertRaises(SystemExit):
                predict.resume_keys([self._answer(row, **other)], [row], self.SETTING, Path("x"))

    def test_predict_writes_the_image_and_refuses_other_rows(self):
        reply = {"choices": [{"message": {"content": _answer({"SR", "NORM"})}, "finish_reason": "stop"}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for size in ("full", "low"):
                image = root / "images" / "val" / size / "clean" / "1.jpg"
                image.parent.mkdir(parents=True)
                image.write_bytes(b"jpeg")
            out = root / "preds.jsonl"

            def run(size):
                rows = _write_jsonl(root / f"rows-{size}.jsonl", [self._row(1, size=size)])
                argv = ["predict", "--rows", str(rows), "--out", str(out), "--base-url", "http://x/v1",
                        "--model", "ecg", "--answer-route", "user", "--workers", "1"]
                with mock.patch.object(predict, "_post", return_value=reply) as post, \
                        mock.patch.object(sys, "argv", argv):
                    predict.main()
                return post.call_count

            self.assertEqual(run("full"), 1)
            self.assertEqual(json.loads(out.read_text())["image"], "images/val/full/clean/1.jpg")
            self.assertEqual(run("full"), 0)  # a plain resume asks nothing again
            with self.assertRaises(SystemExit):
                run("low")

    def test_run_eval_refuses_an_out_with_other_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "runs" / "ecg"
            clean, photo = [self._row(1)], [self._row(1, "photo")]
            path = run_eval.write_rows(out, clean)
            self.assertEqual(run_eval.write_rows(out, clean), path)  # the same command resumes
            with self.assertRaises(SystemExit):
                run_eval.write_rows(out, photo)
            self.assertEqual(path.read_text(), json.dumps(clean[0]) + "\n")  # left as it was


if __name__ == "__main__":
    unittest.main()
