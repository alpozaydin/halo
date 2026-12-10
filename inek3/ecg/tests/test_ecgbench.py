"""Offline tests of inek3.ecg.ecgbench on synthetic ECGBench rows: no parquet, no network, no Modal."""

import ast
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inek3.ecg import ecgbench, predict
from inek3.ecg.build_dataset import ROW_KEYS, build_row
from inek3.ecg.fold10_split import ECGBENCH_FILE
from inek3.ecg.labels import EcgRecord, read_ecg_ids
from inek3.ecg.render import IMAGE_SIZES, RenderJob, flatten_on_white
from inek3.ecg.report import build_question

MEASUREMENTS = {"p_found": 1.0, "qrs_ms": 96.0, "axis_deg": 30.0}
CANVAS_TOKENS = (IMAGE_SIZES["full"][0] // 28) * (IMAGE_SIZES["full"][1] // 28)
MODAL_DIR = Path(__file__).resolve().parents[2] / "modal"


def _png(size: tuple[int, int]) -> bytes:
    """An RGBA page: red grid on transparent paper, a black trace, a half-transparent band at the bottom."""
    w, h = size
    page = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(page)
    for x in range(0, w, 20):
        draw.line([(x, 0), (x, h)], fill=(240, 120, 120, 255))
    draw.line([(0, h // 2), (w, h // 3)], fill=(0, 0, 0, 255), width=3)
    draw.rectangle([0, h - 20, w, h], fill=(0, 0, 0, 128))
    buffer = io.BytesIO()
    page.save(buffer, "PNG")
    return buffer.getvalue()


def _parquet_row(ecg_id: int, gold: str, size: tuple[int, int] = (997, 862)) -> dict:
    """A row as pyarrow's ``to_pylist`` gives it for the ptb-test parquet (schema of the datasets-server rows API)."""
    return {"id": f"ptb-xl-{ecg_id}", "image_path": f"ptb-xl/{ecg_id:05d}_hr-0.png",
            "image": {"bytes": _png(size), "path": None},
            "conversations": [{"from": "human", "value": ecgbench.THEIR_PROMPT}, {"from": "gpt", "value": gold}]}


def _record(ecg_id: int, superclasses: set[str], fold: int = 10, heart_rate: float | None = 71.4) -> EcgRecord:
    return EcgRecord(ecg_id=ecg_id, patient_id=ecg_id + 5000, fold=fold, record=f"records500/00000/{ecg_id:05d}_hr",
                     superclasses=frozenset(superclasses), rhythms=frozenset({"SR"}), age=60.0, sex=0,
                     device="CS-12", noisy=False, pacemaker=False, heart_rate=heart_rate,
                     scp_codes=frozenset({"SR"}))


def _val_row(record: EcgRecord, variant: str, measurements: dict | None = MEASUREMENTS) -> dict:
    job = RenderJob(record=Path(record.record), variant=variant, seed=1,
                    dest=Path(f"/mnt/halo/ecg/g1/images/val/full/{variant}/{record.ecg_id}.jpg"), size=(2016, 1568))
    return build_row(record, job, True, "ptbxl", rate_rhythms=frozenset({"SR"}), measurements=measurements)


def _jsonl(path: Path, rows: list[dict], separators: tuple[str, str] | None = None) -> Path:
    path.write_text("".join(json.dumps(r, separators=separators) + "\n" for r in rows))
    return path


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestFlatten(unittest.TestCase):
    def test_alpha_is_laid_on_white(self):
        page = Image.new("RGBA", (4, 1))
        page.putdata([(255, 0, 0, 255), (0, 0, 0, 0), (0, 0, 0, 128), (10, 200, 30, 255)])
        flat = flatten_on_white(page)
        self.assertEqual(flat.mode, "RGB")
        got = list(flat.getdata())
        self.assertEqual(got[0], (255, 0, 0))
        self.assertEqual(got[1], (255, 255, 255))  # transparent black is white paper, not black
        self.assertTrue(all(abs(c - 127) <= 1 for c in got[2]))
        self.assertEqual(got[3], (10, 200, 30))

    def test_rgb_input_keeps_its_pixels(self):
        rgb = Image.fromarray(np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8))
        self.assertEqual(flatten_on_white(rgb).tobytes(), rgb.tobytes())

    def test_matches_the_steps_render_used_inline(self):
        arr = np.random.default_rng(1).integers(0, 256, (40, 50, 4), dtype=np.uint8)
        page = Image.fromarray(arr, "RGBA")
        inline = Image.new("RGB", page.size, "white")
        inline.paste(page, mask=page.getchannel("A"))
        self.assertEqual(flatten_on_white(page).tobytes(), inline.tobytes())


class TestUpSize(unittest.TestCase):
    def test_known_sizes(self):
        cases = {(997, 862): (1792, 1568), (1158, 991): (1820, 1568), (1200, 513): (2016, 840),
                 (1008, 784): (2016, 1568), (2016, 1568): (2016, 1568), (4032, 3136): (2016, 1568),
                 (800, 662): (1876, 1568)}
        for size, expected in cases.items():
            self.assertEqual(ecgbench.resolve_up_size(size), expected, size)

    def test_float_scale_loses_a_token_where_integers_do_not(self):
        w, h = 800, 662
        s = min(2016 / w, 1568 / h)
        self.assertEqual(math.floor(h * s / 28) * 28, 1540)  # 1567.9999...: why resolve_up_size uses integers
        self.assertEqual(ecgbench.resolve_up_size((w, h))[1], 1568)

    def test_rule_holds_over_the_ecgbench_size_range(self):
        for w in range(800, 1201, 7):
            for h in range(513, 1432, 11):
                up_w, up_h = ecgbench.resolve_up_size((w, h))
                self.assertEqual((up_w % 28, up_h % 28), (0, 0))
                self.assertTrue(up_w <= 2016 and up_h <= 1568)
                self.assertLessEqual((up_w // 28) * (up_h // 28), CANVAS_TOKENS)
                self.assertTrue(up_w == 2016 or up_h == 1568, (w, h))  # the binding side fills the canvas
                s = min(2016 / w, 1568 / h)
                self.assertTrue(-1e-6 < w * s - up_w < 28 and -1e-6 < h * s - up_h < 28, (w, h))

    def test_under_one_token_fails(self):
        with self.assertRaises(ValueError):
            ecgbench.resolve_up_size((5000, 10))


class TestWriteImages(TempDirCase):
    def test_writes_native_and_up_jpegs_on_white(self):
        result = ecgbench.write_images(_png((997, 862)), 14149, self.tmp, ocr=False)
        self.assertEqual(result, ecgbench.ItemImages(14149, "RGBA", (997, 862), (1792, 1568), None))
        for kind, size in (("native", (997, 862)), ("up", (1792, 1568))):
            path = self.tmp / kind / "14149.jpg"
            self.assertEqual(path.read_bytes()[:3], b"\xff\xd8\xff")
            with Image.open(path) as image:
                self.assertEqual((image.format, image.mode, image.size), ("JPEG", "RGB", size))
                self.assertGreater(min(image.getpixel((10, 5))), 240)  # transparent paper came out white
        self.assertEqual(sorted(p.name for p in self.tmp.rglob("*")), ["14149.jpg", "14149.jpg", "native", "up"])

    def test_predict_sends_every_image_as_jpeg(self):
        self.assertTrue(predict._image_part(b"x")["image_url"]["url"].startswith("data:image/jpeg;base64,"))


class TestParse(unittest.TestCase):
    def test_id_mapping(self):
        self.assertEqual(ecgbench.parse_ecg_id("ptb-xl-573"), 573)
        self.assertEqual(ecgbench.parse_ecg_id("ptb-xl-14149"), 14149)
        for bad in ("ptbxl-573", "ptb-xl-57a", "mimic-573", "ptb-xl-", " ptb-xl-573"):
            with self.assertRaises(ValueError, msg=bad):
                ecgbench.parse_ecg_id(bad)

    def test_gold(self):
        self.assertEqual(ecgbench.parse_gold("STTC;MI"), frozenset({"STTC", "MI"}))
        self.assertEqual(ecgbench.parse_gold("CD; HYP"), frozenset({"CD", "HYP"}))
        for bad in ("", "NORM;AFIB", "Normal ECG"):
            with self.assertRaises(ValueError, msg=bad):
                ecgbench.parse_gold(bad)

    def test_item_from_a_row(self):
        item = ecgbench.parse_item(4, _parquet_row(573, "HYP;STTC"))
        self.assertEqual((item.index, item.source_id, item.ecg_id, item.image_path), (4, "ptb-xl-573", 573,
                                                                                      "ptb-xl/00573_hr-0.png"))
        self.assertEqual(item.gold, frozenset({"HYP", "STTC"}))
        self.assertEqual(item.prompt, ecgbench.THEIR_PROMPT)

    def test_rows_off_the_ptb_test_form_fail(self):
        def broken(change):
            row = _parquet_row(573, "NORM")
            change(row)
            return row

        cases = {
            "unpadded path": lambda r: r.update(image_path="ptb-xl/573_hr-0.png"),
            "path of another ECG": lambda r: r.update(image_path="ptb-xl/00574_hr-0.png"),
            "other prompt": lambda r: r["conversations"][0].update(value="Classify this ECG."),
            "turns swapped": lambda r: r.update(conversations=r["conversations"][::-1]),
            "unknown label": lambda r: r["conversations"][1].update(value="NORM;LVH"),
            "no image bytes": lambda r: r.update(image={"bytes": None, "path": "ptb-xl/00573_hr-0.png"}),
        }
        for name, change in cases.items():
            with self.assertRaises(ValueError, msg=name):
                ecgbench.parse_item(0, broken(change))


class TestHeader(unittest.TestCase):
    def test_header_class(self):
        cases = {"Rate: 63.5bpm RR: 941.0ms PR: 132.0ms": "meas", "QRS axis: 80": "meas",
                 "Female Age: 88yrs Height: 163.0cm Weight: 64.0kg": "demo",
                 "Sex: M Age: 56 | Rate: 42 QTc: 410": "demo+meas", "Ee ee eee | TT TT": "none", "": "none"}
        for text, expected in cases.items():
            self.assertEqual(ecgbench.header_class(text), expected, text)

    def test_band_keeps_ink_and_drops_the_grid(self):
        page = Image.new("RGB", (2000, 1000), "white")
        draw = ImageDraw.Draw(page)
        for x in range(0, 2000, 40):
            draw.line([(x, 0), (x, 1000)], fill=(240, 150, 150), width=2)
        draw.rectangle([100, 20, 300, 60], fill="black")  # header ink
        draw.rectangle([100, 500, 300, 900], fill="black")  # below the band
        band = ecgbench.header_band(page)
        self.assertEqual((band.mode, band.size), ("L", (1000, 80)))
        arr = np.asarray(band)
        self.assertEqual(set(np.unique(arr)), {0, 255})
        self.assertEqual(int((arr == 0).sum()), int((arr[10:30, 50:150] == 0).sum()))  # only the header block

    @unittest.skipIf(shutil.which("tesseract") is None, "tesseract is not installed")
    def test_tesseract_reads_a_printed_header(self):
        try:
            font = ImageFont.load_default(size=28)
        except TypeError:
            self.skipTest("this Pillow has no scalable default font")
        page = Image.new("RGB", (1000, 1000), (255, 235, 235))
        draw = ImageDraw.Draw(page)
        draw.text((10, 10), "Rate: 63 bpm  QRS duration: 95 ms", fill="black", font=font)
        draw.text((10, 60), "Female  Age: 88yrs  Height: 163cm", fill="black", font=font)
        self.assertEqual(ecgbench.header_class(ecgbench.read_header_text(page)), "demo+meas")


class TestInEcgInstruct(TempDirCase):
    def test_the_committed_list_holds_753_ecgbench_items(self):
        ids = ecgbench.load_in_ecginstruct(ecgbench.IN_ECGINSTRUCT_FILE)
        self.assertEqual(len(ids), 753)
        self.assertLessEqual(ids, read_ecg_ids(ECGBENCH_FILE))
        self.assertEqual(len(read_ecg_ids(ECGBENCH_FILE)), 2082)

    def test_another_count_fails_unless_expected(self):
        path = self.tmp / "ids.txt"
        path.write_text("".join(f"{i}\n" for i in range(1, 753)))
        with self.assertRaises(SystemExit):
            ecgbench.load_in_ecginstruct(path)
        self.assertEqual(len(ecgbench.load_in_ecginstruct(path, expected=752)), 752)


class TestQuestion(TempDirCase):
    def test_question_is_the_format_b_training_question(self):
        self.assertEqual(ecgbench.QUESTION, build_question(True, with_measurements=True))
        row = _val_row(_record(9, {"NORM"}, fold=9), "clean")
        self.assertEqual(json.loads(row["prompt"])[0]["content"][-1]["text"], ecgbench.QUESTION)

    def test_question_from_a_format_b_row_passes(self):
        ecgbench.verify_question(_jsonl(self.tmp / "val.jsonl", [_val_row(_record(9, {"NORM"}, fold=9), "clean")]))

    def test_question_from_another_format_fails(self):
        row = _val_row(_record(9, {"NORM"}, fold=9), "clean", measurements=None)  # format (a): no measurement lines
        with self.assertRaises(SystemExit) as caught:
            ecgbench.verify_question(_jsonl(self.tmp / "val-la.jsonl", [row]))
        self.assertIn("first at character 23", str(caught.exception))  # after "Read this 12-lead ECG. "

    def test_smoke_lines_are_the_first_clean_rows_verbatim(self):
        rows = [_val_row(_record(i, {"NORM"}, fold=9), v) for i, v in ((1, "photo"), (2, "clean"), (3, "clean"),
                                                                       (4, "photo"), (5, "clean"), (6, "clean"))]
        path = _jsonl(self.tmp / "val.jsonl", rows)
        lines = path.read_text().splitlines()
        self.assertEqual(ecgbench.read_smoke_lines(path), [lines[1], lines[2], lines[4]])
        with self.assertRaises(SystemExit):
            ecgbench.read_smoke_lines(_jsonl(self.tmp / "few.jsonl", rows[:3]))


class BuildCase(TempDirCase):
    """Four items: 101 agrees with gold; 202 disagrees (kept); 303 is not in PTB-XL; 404 lacks 12SL measurements."""

    GOLD = {101: "NORM", 202: "CD;MI", 303: "NORM", 404: "HYP"}

    def setUp(self):
        super().setUp()
        records = {101: _record(101, {"NORM"}), 202: _record(202, {"MI"}), 404: _record(404, {"HYP"})}
        self.labels = ecgbench.Labels(records, {101: MEASUREMENTS, 202: MEASUREMENTS}, {101: frozenset({"SR"})})
        self.val_rows = [_val_row(_record(i, {"NORM"}, fold=9), v) for i, v in ((7, "photo"), (8, "clean"),
                                                                                (9, "clean"), (10, "clean"))]
        # Compact separators: a smoke row re-serialized instead of copied would differ from these lines.
        self.val = _jsonl(self.tmp / "val-la-meas.jsonl", self.val_rows, separators=(",", ":"))
        self.parquet = self.tmp / "test.parquet"
        self.parquet.write_bytes(b"stand-in parquet bytes")
        self.out = self.tmp / "ecgbench"

    def parquet_rows(self):
        return [_parquet_row(i, g, (997 + i % 7, 862)) for i, g in self.GOLD.items()]

    def run_build(self, rows=None, **overrides):
        kwargs = {"variants": tuple(ecgbench.VARIANTS), "in_ecginstruct": {101}, "fold10": {101: "frozen",
                  202: "dec7-base-probe"}, "expected_ids": set(self.GOLD), "question_from": self.val,
                  "smoke_from": self.val, "inputs": {"parquet": self.parquet}} | overrides
        return ecgbench.build(self.parquet_rows() if rows is None else rows, self.labels, self.out, **kwargs)

    def read_rows(self) -> list[dict]:
        return [json.loads(line) for line in (self.out / "rows.jsonl").read_text().splitlines()]


class TestBuild(BuildCase):
    def test_rows_have_the_build_dataset_schema(self):
        self.run_build()
        rows = self.read_rows()[3:]
        self.assertEqual(len(rows), 2 * 4)
        self.assertEqual([r["variant"] for r in rows], [v for v in ecgbench.VARIANTS for _ in (101, 202)])
        for row in rows:
            self.assertEqual(list(row), [*ROW_KEYS, "rhythms_rate"])
            self.assertEqual((row["fold"], row["copy"], row["rhythm_labels"], row["reasoning_effort"]),
                             (10, 0, "ptbxl", "low"))
            self.assertEqual(row["heart_rate"], 71.4)

    def test_questions_images_and_answers_per_variant(self):
        self.run_build()
        for row in self.read_rows()[3:]:
            user, assistant = json.loads(row["prompt"])
            kind = "up" if row["variant"].startswith("ecgb-up") else "native"
            image = Path(user["content"][0]["image"])
            self.assertTrue(image.is_absolute() and image.exists())
            self.assertEqual(image, (self.out / "images" / kind / f"{row['ecg_id']}.jpg").absolute())
            with Image.open(image) as opened:
                self.assertEqual(opened.size[1], 1568 if kind == "up" else 862)
            if not row["variant"].endswith("-theirs"):
                self.assertEqual(user["content"][1]["text"], ecgbench.QUESTION)
                self.assertTrue(assistant["content"].startswith("Heart rate: 71 bpm\nP waves: present"))
            else:
                self.assertEqual(user["content"][1]["text"], ecgbench.THEIR_PROMPT)
                self.assertEqual(assistant["content"], self.GOLD[row["ecg_id"]])

    def test_smoke_rows_come_first_verbatim(self):
        manifest = self.run_build()
        lines = (self.out / "rows.jsonl").read_text().splitlines()
        self.assertEqual(lines[:3], self.val.read_text().splitlines()[1:4])
        self.assertEqual(manifest["smoke_ecg_ids"], [8, 9, 10])

    def test_disagreement_is_counted_and_the_row_keeps_our_labels(self):
        manifest = self.run_build()
        self.assertEqual(manifest["label_disagreements"],
                         {"count": 1, "items": [{"ecg_id": 202, "gold": ["CD", "MI"], "ours": ["MI"]}]})
        self.assertEqual({r["superclasses"][0] for r in self.read_rows()[3:] if r["ecg_id"] == 202}, {"MI"})

    def test_skipped_items_are_listed_with_reasons(self):
        manifest = self.run_build()
        self.assertEqual(manifest["skipped"], [
            {"ecg_id": 303, "id": "ptb-xl-303", "reason": "not in ptbxl_database.csv"},
            {"ecg_id": 404, "id": "ptb-xl-404", "reason": "no 12SL measurements (P waves, QRS duration, QRS axis)"},
        ])
        self.assertEqual(sorted({r["ecg_id"] for r in self.read_rows()[3:]}), [101, 202])

    def test_check_clean_stops_on_a_disagreement_or_a_skip_after_the_manifest_is_written(self):
        manifest = self.run_build()
        self.assertTrue((self.out / "manifest.json").exists())
        with self.assertRaises(SystemExit) as stop:
            ecgbench.check_clean(manifest)
        self.assertIn("1 gold disagreements and 2 skipped items", str(stop.exception))

    def test_check_clean_passes_a_clean_manifest(self):
        ecgbench.check_clean({"label_disagreements": {"count": 0, "items": []}, "skipped": []})

    def test_check_clean_stops_on_skips_alone(self):
        with self.assertRaises(SystemExit):
            ecgbench.check_clean({"label_disagreements": {"count": 0, "items": []},
                                  "skipped": [{"ecg_id": 1, "id": "ptb-xl-1", "reason": "x"}]})

    def test_rate_rhythms_follow_the_12sl_statements(self):
        self.run_build()
        rate = {r["ecg_id"]: r["rhythms_rate"] for r in self.read_rows()[3:]}
        self.assertEqual(rate, {101: ["SR"], 202: ["SR"]})

    def test_manifest(self):
        manifest = self.run_build()
        self.assertEqual(json.loads((self.out / "manifest.json").read_text()), manifest)
        parquet_sha = hashlib.sha256(self.parquet.read_bytes()).hexdigest()
        self.assertEqual(manifest["inputs"]["parquet"]["sha256"], parquet_sha)
        for name in ("rows.jsonl", "gold.jsonl", "strata.json"):
            self.assertEqual(manifest["outputs"][name], hashlib.sha256((self.out / name).read_bytes()).hexdigest())
        self.assertEqual((manifest["items"], manifest["items_with_rows"]), (4, 2))
        self.assertEqual(manifest["rows"], {"total": 11, "smoke": 3, "ecgb-up": 2, "ecgb-up-theirs": 2,
                                            "ecgb-native": 2, "ecgb-native-theirs": 2})
        self.assertEqual(manifest["folds"], {"10": 2})
        self.assertTrue(manifest["ids_match_frozen_list"])
        self.assertEqual(manifest["question_from"], str(self.val))
        sizes = manifest["image_sizes"]
        self.assertEqual(sizes["source_modes"], {"RGBA": 4})
        self.assertEqual(sizes["native"], {"width": {"min": 999, "median": 1001, "max": 1003},
                                           "height": {"min": 862, "median": 862, "max": 862}})
        self.assertEqual(sizes["up"]["sizes"], {"1792x1568": 2, "1820x1568": 2})  # widths 999, 1000 / 1002, 1003
        self.assertEqual(sizes["up"]["tokens"], {"min": 64 * 56, "median": 64.5 * 56, "max": 65 * 56})
        self.assertEqual(manifest["strata"]["in_ecginstruct"], {"true": 1, "false": 3})
        self.assertEqual(manifest["strata"]["fold10_split"], {"frozen": 1, "dec7-base-probe": 1, "null": 2})
        self.assertEqual(manifest["header_ocr"]["status"], "missing")
        self.assertEqual(manifest["strata"]["header"], {"null": 4})

    def test_gold_and_strata_cover_every_item(self):
        self.run_build()
        gold = [json.loads(line) for line in (self.out / "gold.jsonl").read_text().splitlines()]
        self.assertEqual([list(g) for g in gold], [["row_idx", "id", "image_path", "w", "h", "prompt", "gold"]] * 4)
        self.assertEqual([(g["row_idx"], g["id"], g["w"], g["h"], g["gold"]) for g in gold],
                         [(n, f"ptb-xl-{i}", 997 + i % 7, 862, g) for n, (i, g) in enumerate(self.GOLD.items())])
        strata = json.loads((self.out / "strata.json").read_text())
        self.assertEqual(strata["101"], {"in_ecginstruct": True, "header": None, "fold10_split": "frozen"})
        self.assertEqual(list(strata), ["101", "202", "303", "404"])

    def test_header_ocr_fills_the_stratum(self):
        with mock.patch.object(ecgbench, "read_header_text", side_effect=["Rate: 60", "Age: 50", "", "QRS Sex:"]):
            manifest = self.run_build(ocr_version="tesseract 5.3.0")
        strata = json.loads((self.out / "strata.json").read_text())
        self.assertEqual([s["header"] for s in strata.values()], ["meas", "demo", "none", "demo+meas"])
        self.assertEqual((manifest["header_ocr"]["status"], manifest["header_ocr"]["tesseract"]),
                         ("done", "tesseract 5.3.0"))

    def test_without_native_theirs_and_smoke(self):
        manifest = self.run_build(variants=("ecgb-up", "ecgb-up-theirs", "ecgb-native"), smoke_from=None)
        self.assertEqual(manifest["rows"], {"total": 6, "smoke": 0, "ecgb-up": 2, "ecgb-up-theirs": 2,
                                            "ecgb-native": 2})

    def test_worker_processes_write_the_same_rows_and_images(self):
        self.run_build()
        one = {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        shutil.rmtree(self.out)
        with mock.patch.object(ecgbench, "ProcessPoolExecutor", wraps=ProcessPoolExecutor) as pool:
            self.run_build(workers=2)
        pool.assert_called_once_with(max_workers=2)
        two = {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        self.assertEqual(len(one), 4 * 2 + 4)  # images, rows, gold, strata, manifest
        self.assertEqual(two, one)


class TestBuildRefuses(BuildCase):
    def assert_refused(self, **kwargs):
        with self.assertRaises(SystemExit) as caught:
            self.run_build(**kwargs)
        self.assertFalse((self.out / "rows.jsonl").exists())
        return str(caught.exception)

    def test_ids_other_than_the_frozen_list(self):
        self.assertIn("1 extra, 1 missing", self.assert_refused(expected_ids={101, 202, 303, 405}))

    def test_an_ecginstruct_id_that_is_no_item(self):
        self.assertIn("not ECGBench items", self.assert_refused(in_ecginstruct={101, 999}))

    def test_a_repeated_id(self):
        rows = self.parquet_rows() + [_parquet_row(101, "NORM")]
        self.assertIn("more than once", self.assert_refused(rows=rows))

    def test_question_from_another_format(self):
        val_a = _jsonl(self.tmp / "val-la.jsonl", [_val_row(_record(8, {"NORM"}, fold=9), "clean", measurements=None)])
        self.assert_refused(question_from=val_a, smoke_from=None)
        self.assertFalse((self.out / "images").exists())  # refused before any image work


class TestCli(TempDirCase):
    def write_tables(self) -> tuple[Path, Path, Path]:
        ptbxl = self.tmp / "ptbxl"
        ptbxl.mkdir()
        (ptbxl / "scp_statements.csv").write_text(",diagnostic,diagnostic_class\nNORM,1.0,NORM\nIMI,1.0,MI\n"
                                                  "LVH,1.0,HYP\nSR,,\n")
        head = ("ecg_id,patient_id,age,sex,device,scp_codes,strat_fold,filename_hr,static_noise,burst_noise,"
                "baseline_drift,electrodes_problems,pacemaker\n")
        (ptbxl / "ptbxl_database.csv").write_text(
            head + "101,5101.0,60.0,0,CS-12,\"{'NORM': 100.0, 'SR': 0.0}\",10,records500/00000/00101_hr,,,,,\n"
            "202,5202.0,70.0,1,CS-12,\"{'IMI': 50.0, 'LVH': 100.0, 'SR': 0.0}\",10,records500/00000/00202_hr,,,,,\n")
        features = self.tmp / "12sl_features.csv"
        features.write_text("ecg_id,HR_Ventr_Global,P_Found_Global,QRS_Dur_Global,R_AxisFrontal_Global\n"
                            "101.0,72.0,1.0,90.0,40.0\n202.0,58.0,1.0,110.0,-20.0\n")
        statements = self.tmp / "12sl_statements.csv"
        statements.write_text("ecg_id,statements\n101,\"['SR']\"\n202,\"['SBRAD', 'LVH']\"\n")
        return ptbxl, features, statements

    def test_build_from_the_command_line(self):
        ptbxl, features, statements = self.write_tables()
        frozen = self.tmp / "ecgbench-ids.txt"
        frozen.write_text("101\n202\n")
        in_ecginstruct = self.tmp / "in-ecginstruct.txt"
        in_ecginstruct.write_text("202\n")
        val = _jsonl(self.tmp / "val.jsonl", [_val_row(_record(i, {"NORM"}, fold=9), "clean") for i in (1, 2, 3)])
        parquet = self.tmp / "test.parquet"
        parquet.write_bytes(b"stand-in")
        rows = [_parquet_row(101, "NORM"), _parquet_row(202, "MI;HYP")]
        argv = ["ecgbench", "build", "--parquet", str(parquet), "--ptbxl", str(ptbxl), "--heart-rates", str(features),
                "--twelve-sl", str(statements), "--out-dir", str(self.tmp / "out"), "--question-from", str(val),
                "--smoke-from", str(val), "--in-ecginstruct", str(in_ecginstruct), "--expect-in-ecginstruct", "1",
                "--workers", "1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(ecgbench, "ECGBENCH_FILE", frozen), \
                mock.patch.object(ecgbench, "read_parquet_rows", return_value=rows) as reader, \
                mock.patch.object(ecgbench, "find_tesseract", return_value=None):
            ecgbench.main()
        reader.assert_called_once_with(parquet)
        manifest = json.loads((self.tmp / "out" / "manifest.json").read_text())
        self.assertEqual(manifest["label_disagreements"]["count"], 0)  # labels joined through load_records
        self.assertEqual(manifest["rows"], {"total": 9, "smoke": 3, "ecgb-up": 2, "ecgb-up-theirs": 2,
                                            "ecgb-native": 2})
        self.assertEqual(set(manifest["inputs"]), {"parquet", "ptbxl_database.csv", "scp_statements.csv",
                                                   "heart_rates", "twelve_sl", "in_ecginstruct", "ecgbench_ids",
                                                   "fold10_split", "fold10_excluded", "question_from", "smoke_from"})
        self.assertEqual(manifest["header_ocr"]["status"], "missing")
        rows = [json.loads(line) for line in (self.tmp / "out" / "rows.jsonl").read_text().splitlines()[3:]]
        by_id = {r["ecg_id"]: r for r in rows if r["variant"] == "ecgb-up"}
        self.assertEqual(by_id[202]["superclasses"], ["HYP", "MI"])
        self.assertEqual((by_id[202]["heart_rate"], by_id[202]["rhythms"], by_id[202]["rhythms_rate"]),
                         (58.0, ["SR"], ["SBRAD"]))  # PTB-XL says SR; the 58 bpm rate rule with 12SL SBRAD relabels
        answer = json.loads(by_id[202]["prompt"])[1]["content"]
        self.assertTrue(answer.startswith("Heart rate: 58 bpm\nP waves: present\nQRS duration: 110 ms\nQRS axis: -20"))


def _module(name: str) -> ast.Module:
    return ast.parse((MODAL_DIR / name).read_text())


def _assigned(body: list[ast.stmt], name: str) -> ast.expr:
    """The expression last assigned to ``name`` among ``body``'s statements (walked, so loops count)."""
    found = [n.value for stmt in body for n in ast.walk(stmt) if isinstance(n, ast.Assign)
             and [t.id for t in n.targets if isinstance(t, ast.Name)] == [name]]
    if not found:
        raise AssertionError(f"no assignment to {name}")
    return found[-1]


def _path(expr: ast.expr, **names) -> Path:
    return eval(compile(ast.Expression(expr), "<modal source>", "eval"), {"Path": Path, **names})  # our own source


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _volumes_keyword(function: ast.FunctionDef) -> str:
    return next(ast.dump(k.value) for d in function.decorator_list for k in d.keywords if k.arg == "volumes")


class TestModalBuild(unittest.TestCase):
    """ecgbench_build.py copies a few constants of ecg_pipeline.py rather than importing it (its app and images)."""

    def setUp(self):
        self.pipeline, self.ecgbench = _module("ecg_pipeline.py"), _module("ecgbench_build.py")

    def test_same_volume_and_mount(self):
        for name in ("volume", "MOUNT"):
            ours, theirs = _assigned(self.ecgbench.body, name), _assigned(self.pipeline.body, name)
            self.assertEqual(ast.dump(ours), ast.dump(theirs), name)
        self.assertEqual(_volumes_keyword(_function(self.ecgbench, "ecgbench_build")),
                         _volumes_keyword(_function(self.pipeline, "build")))

    def test_same_ptbxl_tables_as_fetch_writes(self):
        mount = _path(_assigned(self.pipeline.body, "MOUNT"))
        self.assertEqual(mount, Path("/mnt/halo"))
        ours = {n: _path(_assigned(self.ecgbench.body, n), MOUNT=mount)
                for n in ("PTBXL_DIR", "TWELVE_SL_FEATURES", "TWELVE_SL_STATEMENTS")}
        self.assertEqual(ours["PTBXL_DIR"], _path(_assigned(self.pipeline.body, "PTBXL_DIR"), MOUNT=mount))
        fetch = _function(self.pipeline, "fetch").body
        raw = _path(_assigned(fetch, "raw"), MOUNT=mount)
        files = ast.literal_eval(_assigned(self.pipeline.body, "PTBXL_PLUS_FILES"))
        written = {_path(_assigned(fetch, "dest"), raw=raw, name=name) for name in files}
        written.add(_path(_assigned(fetch, "statements"), raw=raw))
        self.assertIn(ours["TWELVE_SL_FEATURES"], written)
        self.assertIn(ours["TWELVE_SL_STATEMENTS"], written)

    def test_an_app_of_its_own(self):
        names = [ast.literal_eval(_assigned(m.body, "app").args[0]) for m in (self.pipeline, self.ecgbench)]
        self.assertEqual(names, ["inek3-ecg", "inek3-ecgbench"])
        imported = {n.module for n in ast.walk(self.ecgbench) if isinstance(n, ast.ImportFrom)}
        imported |= {a.name for n in ast.walk(self.ecgbench) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse({m for m in imported if m and "ecg_pipeline" in m})
        self.assertNotIn("ecgbench", (MODAL_DIR / "ecg_pipeline.py").read_text())


if __name__ == "__main__":
    unittest.main()
