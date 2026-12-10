"""Tests for the D0 real-paper rows: id selection and proof, the capture resize, row assembly, launch lines, read-out."""

import ast
import importlib.util
import io
import json
import shlex
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from inek3.ecg import real_paper as rp
from inek3.ecg.labels import EcgRecord, read_ecg_ids
from inek3.ecg.render import IMAGE_SIZES
from inek3.ecg.report import ABSTAIN_PREFIX, build_answer

REPO = Path(__file__).resolve().parents[3]
SERVING = REPO / "inek3" / "ege" / "research" / "serving-code" / "glimmer_serving.py"
MODAL_BUILD = REPO / "inek3" / "modal" / "real_paper_build.py"
MEASUREMENTS = {"p_found": 1.0, "qrs_ms": 96.0, "axis_deg": 30.0}


def _jpeg(size: tuple[int, int], mode: str = "RGB", fmt: str = "JPEG") -> bytes:
    image = Image.new(mode, size, "white" if mode == "RGB" else (255, 255, 255, 0))
    for x in range(0, size[0], 37):  # some structure, so a wrong resize changes the bytes
        image.paste((200, 30, 30) if mode == "RGB" else (200, 30, 30, 255), (x, 0, x + 3, size[1]))
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


def _row(ecg_id: int, variant: str, question: str = rp.QUESTION) -> dict:
    conversation = [{"role": "user", "content": [{"type": "image", "image": f"/x/{variant}/{ecg_id}.jpg"},
                                                 {"type": "text", "text": question}]},
                    {"role": "assistant", "content": "SR: yes"}]
    return {"prompt": json.dumps(conversation), "ecg_id": ecg_id, "patient_id": ecg_id + 1000, "fold": 9,
            "variant": variant, "superclasses": ["NORM"], "rhythms": ["SR"], "rhythm_labels": "ptbxl",
            "rhythms_rate": ["SR"], "heart_rate": 70.0}


class TestIds(unittest.TestCase):
    def test_names_follow_the_kaggle_layout(self):
        self.assertEqual(rp.capture_file(127, "02"), "D0/D0_000127/D0_000127_02.png")
        self.assertEqual(rp.capture_file(127, "06"), "D0/D0_000127/D0_000127_06.jpeg")
        files = rp.record_files(21819)
        self.assertEqual(files[:2], ["D0/D0_021819/D0_021819.hea", "D0/D0_021819/D0_021819.dat"])
        self.assertEqual(len(files), 2 + len(rp.CAPTURES))

    def test_select_takes_the_fold_and_drops_the_excluded(self):
        names = [f for i in (5, 6, 7, 8) for f in rp.record_files(i)] + ["D1/D1_000001/D1_000001_01.jpeg"]
        folds = {5: 9, 6: 10, 7: 10, 8: 3}
        self.assertEqual(rp.select_ids(names, folds, "val"), [5])
        self.assertEqual(rp.select_ids(names, folds, "test", excluded=[7]), [6])
        with self.assertRaises(ValueError):
            rp.select_ids(names, {5: 9}, "val")

    def test_committed_lists(self):
        fold9, fold10 = read_ecg_ids(rp.ID_FILES["val"]), read_ecg_ids(rp.ID_FILES["test"])
        self.assertEqual((len(fold9), len(fold10)), (88, 96))  # note 2026-12-10-egemertbalcik-real-paper-probe
        self.assertFalse(fold10 & set(rp.resolve_excluded("test")))

    def test_record_id_needs_header_and_identical_signal(self):
        rp.verify_record_id(127, "D0_000127 12 500 5000 13:10:31 30/01/1986\n", b"abc", b"abc")
        with self.assertRaises(ValueError):
            rp.verify_record_id(127, "D0_000128 12 500 5000\n", b"abc", b"abc")
        with self.assertRaises(ValueError):
            rp.verify_record_id(127, "D0_000127 12 500 5000\n", b"abc", b"abd")


class FakeKaggle:
    """Answers the first ``limit`` calls as rate-limited (an HTTP 429, then the client's silent no-file reply)."""

    calls = 0
    limit = 2

    def authenticate(self):
        pass

    def dataset_download_file(self, dataset, name, path, quiet):
        FakeKaggle.calls += 1
        if FakeKaggle.calls == 1:
            raise RuntimeError("429 Client Error: Too Many Requests")
        if FakeKaggle.calls <= FakeKaggle.limit:
            return False
        Path(path, Path(name).name).write_bytes(name.encode())
        return True


class TestFetch(unittest.TestCase):
    def _fetch(self, names, raw_dir, budget_s=30.0):
        module = types.ModuleType("kaggle.api.kaggle_api_extended")
        module.KaggleApi = FakeKaggle
        modules = {"kaggle": types.ModuleType("kaggle"), "kaggle.api": types.ModuleType("kaggle.api"),
                   "kaggle.api.kaggle_api_extended": module}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(rp, "RATE_LIMIT_PAUSE_S", 0.01):
            return rp.fetch_files(names, raw_dir, budget_s)

    def test_rate_limit_pauses_and_retries(self):
        FakeKaggle.calls = 0
        names = rp.record_files(127)[:3]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._fetch(names, Path(tmp)), {})
            for name in names:
                self.assertEqual((Path(tmp) / name).read_bytes(), name.encode())
            calls = FakeKaggle.calls
            self.assertEqual(self._fetch(names, Path(tmp)), {})  # cached files are not fetched again
            self.assertEqual(FakeKaggle.calls, calls)

    def test_budget_leaves_the_rest_named(self):
        FakeKaggle.calls, FakeKaggle.limit = 0, 10**9
        try:
            with tempfile.TemporaryDirectory() as tmp:
                failures = self._fetch(rp.record_files(127)[:2], Path(tmp), budget_s=0.2)
        finally:
            FakeKaggle.limit = 2
        self.assertEqual(set(failures.values()), {rp.BUDGET_REASON})


class TestPrepare(unittest.TestCase):
    def test_same_bytes_as_the_demo_upload_rule(self):
        spec = importlib.util.spec_from_file_location("glimmer_serving", SERVING)
        serving = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = serving  # its dataclasses resolve their module through sys.modules
        try:
            spec.loader.exec_module(serving)
        finally:
            del sys.modules[spec.name]
        for raw in (_jpeg((3000, 4000)), _jpeg((4032, 3024)), _jpeg((2130, 1652)),
                    _jpeg((2200, 1700), "RGBA", "PNG")):
            self.assertEqual(rp.prepare_capture(raw), serving.prepare_image(raw, fit="pad"))

    def test_portrait_is_padded_not_stretched(self):
        out = Image.open(io.BytesIO(rp.prepare_capture(_jpeg((3000, 4000)))))
        self.assertEqual(out.size, IMAGE_SIZES["full"])
        self.assertEqual(out.format, "JPEG")
        edge = out.convert("RGB").crop((0, 0, 400, out.height)).getextrema()
        self.assertTrue(all(low >= 250 for low, _ in edge))  # white side bands, the photo sits in the middle


class TestAssemble(unittest.TestCase):
    def test_rows_per_variant_and_the_swapped_image(self):
        ours = [_row(i, v) for i in (1, 2) for v in rp.OUR_VARIANTS]
        rows, dropped, lacking = rp.assemble_rows(ours, [1, 2, 3], lambda i, c: Path(f"/d0/{c}/{i}.jpg"))
        self.assertEqual((dropped, lacking), ([3], {}))
        self.assertEqual([r["variant"] for r in rows], [v for v in rp.VARIANTS for _ in (1, 2)])
        clean = {r["ecg_id"]: r for r in rows if r["variant"] == "clean"}
        for row in rows:
            if row["variant"].startswith("d0-"):
                user = json.loads(row["prompt"])[0]["content"]
                self.assertEqual(user[0]["image"], f"/d0/{row['variant'][3:]}/{row['ecg_id']}.jpg")
                self.assertEqual(user[1], json.loads(clean[row["ecg_id"]]["prompt"])[0]["content"][1])
                same = {k: v for k, v in row.items() if k not in ("prompt", "variant")}
                self.assertEqual(same, {k: v for k, v in clean[row["ecg_id"]].items() if k not in ("prompt", "variant")})

    def test_a_missing_capture_or_render_is_named(self):
        ours = [_row(1, "clean"), _row(1, "photo"), _row(2, "clean")]
        _, dropped, lacking = rp.assemble_rows(ours, [1, 2], lambda i, c: None if (i, c) == (1, "07") else Path("/x"))
        self.assertEqual(dropped, [])
        self.assertEqual(lacking, {1: ["d0-07"], 2: ["photo"]})
        with self.assertRaises(SystemExit):
            rp.assemble_rows(ours, [1], lambda i, c: Path("/x"))  # rows of a record outside the list

    def test_our_rows_must_ask_the_gate_question(self):
        rp.verify_our_rows([_row(1, "clean")])
        with self.assertRaises(SystemExit):
            rp.verify_our_rows([_row(1, "clean", question="Read this ECG.")])
        with self.assertRaises(SystemExit):
            rp.verify_our_rows([{**_row(1, "clean"), "rhythm_labels": "rate"}])

    def test_dropped_records_get_the_build_filter_that_dropped_them(self):
        def record(sup, hr):
            return EcgRecord(ecg_id=1, patient_id=1, fold=9, record="r", superclasses=frozenset(sup),
                             rhythms=frozenset(), age=None, sex=0, device="", noisy=False, pacemaker=False,
                             heart_rate=hr)

        self.assertIn("superclass", rp.explain_dropped(1, {1: record((), 70.0)}, {1: {}}))
        self.assertIn("heart rate", rp.explain_dropped(1, {1: record(("MI",), None)}, {1: {}}))
        self.assertIn("measurements", rp.explain_dropped(1, {1: record(("MI",), 70.0)}, {}))


class TestLaunch(unittest.TestCase):
    def test_one_forced_pass_per_model_and_variant(self):
        text = rp.launch_commands("val")
        passes = text.split('--passes "', 1)[1].split('"', 1)[0].split(" ; ")
        self.assertEqual(len(passes), len(rp.MODELS) * len(rp.VARIANTS))
        for spec in passes:
            name, served, flags = spec.split("|")
            argv = shlex.split(flags)
            self.assertEqual(argv[argv.index("--variant") + 1], name.split("-", 1)[1])
            self.assertIn("--answer-route", argv)
            self.assertIn(served, ("C1640", "base"))
        self.assertIn("--rows /mnt/halo/ecg/real-paper/val.jsonl", text)
        self.assertIn(f"--only-ecg-ids /repo/inek3/ecg/splits/{rp.ID_FILES['val'].name}", text)

    def test_modal_app_constants_match(self):
        values = {node.targets[0].id: node.value for node in ast.parse(MODAL_BUILD.read_text()).body
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        self.assertEqual(ast.literal_eval(values["NAMES"]), rp.NAMES)
        self.assertEqual(ast.literal_eval(values["PREDS_DIRS"]), rp.PREDS_DIRS)
        self.assertEqual(ast.literal_eval(values["EXIT_RETRY"]), rp.EXIT_RETRY)


def _record(i: int) -> EcgRecord:
    sup = [("NORM",), ("MI",), ("STTC",), ("CD",), ("HYP",)][i % 5]
    return EcgRecord(ecg_id=100 + i, patient_id=500 + i, fold=9, record="r", superclasses=frozenset(sup),
                     rhythms=frozenset({"SR"}), age=60.0, sex=0, device="CS-12", noisy=False, pacemaker=False,
                     heart_rate=60.0 + i)


class TestReadout(unittest.TestCase):
    def test_trigger_on_abstentions_of_the_phone_photos(self):
        records = [_record(i) for i in range(30)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = [{"ecg_id": r.ecg_id, "patient_id": r.patient_id, "variant": v,
                     "superclasses": sorted(r.superclasses), "rhythms": ["SR"], "rhythms_rate": ["SR"],
                     "heart_rate": r.heart_rate} for v in rp.VARIANTS for r in records]
            (tmp / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            for model in rp.MODELS:
                for v in rp.VARIANTS:
                    answers = []
                    for n, r in enumerate(records):
                        content = build_answer(r, True, MEASUREMENTS)
                        if v == "d0-06" and model == "c1640" and n < 2:  # 2 of 30 abstain: 6.7%
                            content = f"{ABSTAIN_PREFIX} the ECG is too blurred to read.\n\\boxed{{}}"
                        answers.append({"ecg_id": r.ecg_id, "variant": v, "condition": "image", "content": content,
                                        "statement_probs": {}, "reasoning": None})
                    (tmp / f"{model}-{v}.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
            out = rp.readout(tmp / "val.jsonl", tmp)
        self.assertEqual(out["trigger"], "fires")
        self.assertEqual(set(out["passes"]["c1640"]), {f"{v} vs clean" for v in rp.VARIANTS[1:]}
                         | {f"{a} vs {b}" for a, b in rp.EXTRA_PAIRS})
        phone = out["passes"]["c1640"]["d0-06 vs d0-02"]
        self.assertAlmostEqual(phone["abstain"]["probe"], 2 / 30)
        self.assertEqual(out["passes"]["base"]["d0-06 vs clean"]["abstain"]["diff"], 0.0)
        self.assertIn("fires", rp.format_report(out))


if __name__ == "__main__":
    unittest.main()
