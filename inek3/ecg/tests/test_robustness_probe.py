"""Tests for the fold-9 robustness probe: its launch lines, its verdicts and its read-out on synthetic answers."""

import contextlib
import io
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from inek3.ecg import predict, robustness_probe as probe
from inek3.ecg.labels import EcgRecord
from inek3.ecg.render import DEFAULT_LAYOUT, row_variant
from inek3.ecg.report import ABSTAIN_PREFIX, SUPERCLASSES, build_answer

MEASUREMENTS = {"p_found": 1.0, "qrs_ms": 96.0, "axis_deg": 30.0}


def _record(i: int) -> EcgRecord:
    sup = [("NORM",), ("MI",), ("STTC",), ("CD",), ("HYP",), ("MI", "CD")][i % 6]
    rhythms = [("SR",), ("SR",), ("AFIB",), ("SBRAD",), ("STACH",)][i % 5]
    return EcgRecord(ecg_id=100 + i, patient_id=500 + i // 2, fold=9, record="r", superclasses=frozenset(sup),
                     rhythms=frozenset(rhythms), age=60.0, sex=0, device="CS-12", noisy=False, pacemaker=False,
                     heart_rate=50.0 + 3 * i)


RECORDS = [_record(i) for i in range(40)]


def _rows(variant: str) -> list[dict]:
    return [{"ecg_id": r.ecg_id, "patient_id": r.patient_id, "variant": variant,
             "superclasses": sorted(r.superclasses), "rhythms": sorted(r.rhythms), "rhythms_rate": sorted(r.rhythms),
             "heart_rate": r.heart_rate}
            for r in RECORDS]


def _answers(variant: str, condition: str = "image", abstain: int = 0, flip_mi: int = 0) -> list[dict]:
    """Right answers, except that the first ``abstain`` records abstain and the next ``flip_mi`` answer MI wrongly."""
    out = []
    for n, r in enumerate(RECORDS):
        content = build_answer(r, True, MEASUREMENTS)
        if n < abstain:
            content = f"{ABSTAIN_PREFIX} the ECG in this image is too blurred, small or dark to read.\n\\boxed{{}}"
        elif n < abstain + flip_mi:
            wrong = "no" if "MI" in r.superclasses else "yes"
            content = content.replace(f"MI: {'yes' if wrong == 'no' else 'no'}", f"MI: {wrong}")
        out.append({"ecg_id": r.ecg_id, "variant": variant, "condition": condition, "content": content,
                    "statement_probs": {}, "reasoning": None})
    return out


def _write(path: Path, items: list[dict]) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in items))
    return path


def _ba(truth: np.ndarray, decision: np.ndarray) -> float:
    return float(np.mean([0.5 * (decision[truth[:, j] == 1, j].mean() + 1 - decision[truth[:, j] == 0, j].mean())
                          for j in range(truth.shape[1])]))


class TestLaunch(unittest.TestCase):
    def passes(self) -> list[tuple[str, str, str]]:
        text = probe.launch_commands()
        spec = shlex.split(text.split("--passes ", 1)[1])[0]
        return [tuple(part.strip() for part in p.split("|", 2)) for p in spec.split(";")]  # as predict_lora splits

    def test_every_pass_reads_a_variant_its_rows_hold(self):
        built = {}
        for name, flags in probe.BUILDS.items():
            args = shlex.split(flags)
            variants = args[args.index("--variants") + 1].split(",")
            layouts = args[args.index("--layouts") + 1].split(",") if "--layouts" in args else [DEFAULT_LAYOUT]
            built[name] = {row_variant(v, layout) for v in variants for layout in layouts}
        built["g1"] = {"clean"}
        for name, (rows, variant, condition, _) in probe.PASSES.items():
            self.assertIn(variant, built[rows], name)
        self.assertEqual({p[0] for p in self.passes()}, set(probe.PASSES))

    def test_pass_flags(self):
        for out_name, model, flags in self.passes():
            rows, variant, condition, _ = probe.PASSES[out_name]
            args = shlex.split(flags)
            self.assertEqual(model, "C1640")
            self.assertEqual(args[args.index("--variant") + 1], variant)
            self.assertEqual(args[args.index("--conditions") + 1], condition)
            self.assertEqual("--rows" in args, rows != "g1")
            if rows != "g1":
                self.assertEqual(args[args.index("--rows") + 1], f"/mnt/halo/ecg/{rows}/val.jsonl")
            self.assertEqual("--answer-route" in args, out_name != "c1640-free")
        text = probe.launch_commands()
        self.assertIn(f"--loras \"C1640={probe.CHECKPOINT}\"", text)
        self.assertIn(f"--rows {probe.VAL_ROWS}", text)

    def test_predict_reads_the_last_rows_flag_of_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "probe.jsonl"
            empty.write_text("")
            argv = ["predict", "--rows", str(Path(tmp) / "absent.jsonl"), "--out", str(Path(tmp) / "out.jsonl"),
                    "--base-url", "http://localhost:1/v1", "--model", "C1640", "--rows", str(empty)]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                predict.main()  # the first --rows names no file: reading it would raise


class TestVerdicts(unittest.TestCase):
    @staticmethod
    def entry(sup_diff: float, abstain: float = 0.0) -> dict:
        return {"status": "ok", "sup_ba": {"diff": sup_diff}, "abstain": {"probe": abstain}}

    def test_phone_trigger(self):
        self.assertEqual(probe.phone_verdict(self.entry(-4.99, 0.049)), "does not fire")
        self.assertEqual(probe.phone_verdict(self.entry(-5.0)), "fires")
        self.assertEqual(probe.phone_verdict(self.entry(+1.0, 0.05)), "fires")
        self.assertTrue(probe.phone_verdict({"status": "missing"}).startswith("cannot be read"))

    def test_layout_rule(self):
        e = self.entry
        self.assertEqual(probe.layout_verdict(e(-5.01), e(0.0)), "add")
        self.assertEqual(probe.layout_verdict(e(0.0), e(-7.0)), "add")
        self.assertEqual(probe.layout_verdict(e(-3.0), e(-2.0)), "skip")
        self.assertEqual(probe.layout_verdict(e(+4.0), e(+6.0)), "skip")  # a gain is no loss
        for between in (-5.0, -3.01):
            self.assertTrue(probe.layout_verdict(e(between), e(0.0)).startswith("no rule outcome"))
        self.assertTrue(probe.layout_verdict(e(0.0), {"status": "incomplete"}).startswith("cannot be read"))


class TestReadout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.preds = root / "preds"
        self.preds.mkdir()
        self.rows = {"g1": _write(root / "val-la-meas.jsonl", _rows("clean") + _rows("photo")),
                     "probe": _write(root / "probe.jsonl", _rows("phone") + _rows("bw")),
                     "probe-layout": _write(root / "layout.jsonl", _rows("clean-6x2") + _rows("clean-12x1"))}
        self.clean = _write(root / "preds-c1640-val.jsonl", _answers("clean") + _answers("photo", abstain=40))
        _write(self.preds / "c1640-phone.jsonl", _answers("phone", abstain=3, flip_mi=2))
        _write(self.preds / "c1640-6x2.jsonl", _answers("clean-6x2"))
        _write(self.preds / "c1640-12x1.jsonl", _answers("clean-12x1", flip_mi=1))
        _write(self.preds / "c1640-shuffled.jsonl", _answers("clean", "shuffled", flip_mi=20))
        _write(self.preds / "c1640-bw.jsonl", _answers("bw")[:39])

    def tearDown(self):
        self.tmp.cleanup()

    def test_phone_pass_against_clean(self):
        out = probe.readout(self.clean, self.preds, self.rows)
        phone = out["passes"]["c1640-phone"]
        self.assertEqual((phone["status"], phone["n"]), ("ok", 40))
        truth = np.array([[c in r.superclasses for c in SUPERCLASSES] for r in RECORDS], int)
        decision = truth.copy()
        decision[:3] = 0  # abstained: "no" on every statement
        mi = SUPERCLASSES.index("MI")
        decision[3:5, mi] = 1 - decision[3:5, mi]
        self.assertAlmostEqual(phone["sup_ba"]["probe"], _ba(truth, decision))
        self.assertAlmostEqual(phone["sup_ba"]["clean"], 1.0)
        self.assertAlmostEqual(phone["sup_ba"]["diff"], 100 * (_ba(truth, decision) - 1.0))
        self.assertTrue(phone["sup_ba"]["low"] <= phone["sup_ba"]["diff"] <= phone["sup_ba"]["high"] <= 0)
        self.assertAlmostEqual(phone["abstain"]["probe"], 3 / 40)
        self.assertAlmostEqual(phone["abstain"]["diff"], 7.5)
        self.assertAlmostEqual(phone["complete"]["diff"], -7.5)
        self.assertAlmostEqual(phone["hr_mae"]["diff"], 0.0)  # abstentions write no rate; the rest are exact
        self.assertEqual(out["phone_trigger"], "fires")  # 7.5% false abstention

    def test_layouts_shuffled_and_missing_passes(self):
        out = probe.readout(self.clean, self.preds, self.rows)
        passes = out["passes"]
        self.assertEqual(passes["c1640-6x2"]["sup_ba"]["diff"], 0.0)
        self.assertEqual([passes["c1640-6x2"]["sup_ba"][k] for k in ("low", "high")], [0.0, 0.0])
        self.assertLess(passes["c1640-12x1"]["sup_ba"]["diff"], 0)
        self.assertEqual(out["layout_rule"], "skip")  # one wrong MI line of 40 costs under 3 points
        self.assertEqual(out["v3_mixed_layouts"], "no")
        self.assertLess(passes["c1640-shuffled"]["sup_ba"]["diff"], -5)
        self.assertEqual(passes["c1640-bw"], {"status": "incomplete", "n": 40, "answered": 39})
        self.assertEqual(passes["c1640-low"], {"status": "missing"})
        self.assertEqual(passes["c1640-free"], {"status": "missing"})

    def test_labels_that_differ_from_the_clean_rows_stop_the_readout(self):
        rows = _rows("phone")
        rows[0]["superclasses"] = ["HYP"]
        self.rows["probe"] = _write(Path(self.tmp.name) / "probe-bad.jsonl", rows)
        with self.assertRaises(SystemExit):
            probe.readout(self.clean, self.preds, self.rows)

    def test_command_line(self):
        out_json = Path(self.tmp.name) / "readout.json"
        argv = ["readout", "--clean", str(self.clean), "--preds-dir", str(self.preds), "--out", str(out_json)]
        argv += [arg for key, path in self.rows.items() for arg in ("--rows", f"{key}={path}")]
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            probe.main(argv)
        text = printed.getvalue()
        self.assertIn(probe.PHONE_RULE + "\n-> fires", text)
        self.assertIn(probe.LAYOUT_RULE + "\n-> skip", text)
        self.assertIn("c1640-low        missing", text)
        saved = json.loads(out_json.read_text())
        self.assertEqual(saved["phone_trigger"], "fires")
        self.assertEqual(saved["passes"]["c1640-phone"]["abstain"]["diff"], 7.5)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            probe.main(["launch"])
        self.assertEqual(printed.getvalue().strip(), probe.launch_commands())


if __name__ == "__main__":
    unittest.main()
