"""Offline tests of inek3.ecg.ecgbench_score: metrics worked out by hand, files written by the real builder, agreement
with the research script the scorer was ported from."""

import gzip
import json
import random
import re
import sys
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from inek3.ecg import ecgbench, ecgbench_score
from inek3.ecg.ecgbench_score import Item, build_report, per_class, score, summarize, to_matrix
from inek3.ecg.labels import SUPERCLASSES
from inek3.ecg.report import build_abstain_answer, build_answer
from inek3.ecg.tests.test_ecgbench import MEASUREMENTS, BuildCase, _jsonl, _record


def _sets(*names: str) -> list[frozenset[str]]:
    return [frozenset(n.split()) for n in names]


def _answer(*superclasses: str, box: str | None = None) -> str:
    """A complete answer in our format; ``box`` replaces the box's content."""
    text = build_answer(_record(1, set(superclasses)), True, MEASUREMENTS)
    return text if box is None else re.sub(r"\\boxed\{.*\}", lambda _: f"\\boxed{{{box}}}", text)


# The research script's readers and metric (research/deep/r7/sota/ecgbench_score.py), unchanged but for layout.
def _ref_theirs(text):
    return [c for c in ("NORM", "MI", "STTC", "CD", "HYP") if c in text]


def _ref_ours(text):
    if re.search(r"^\s*\W*unreadable\W*:", text, re.I | re.M):
        return []
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if not m:
        return None
    toks = [t.strip().upper() for t in re.split(r"[,;/]", m[-1]) if t.strip()]
    return [c for c in ("NORM", "MI", "STTC", "CD", "HYP") if c in toks]


def _ref_metric(y_pred, y_true):
    classes = sorted({c for t in y_true for c in t})
    yt = np.array([[c in t for c in classes] for t in y_true], dtype=int)
    yp = np.array([[c in p for c in classes] for p in y_pred], dtype=int)
    hl = float((yt != yp).mean())
    f1s, aucs = [], []
    for i in range(len(classes)):
        t, p = yt[:, i], yp[:, i]
        tp = int(((t == 1) & (p == 1)).sum())
        fp = int(((t == 0) & (p == 1)).sum())
        fn = int(((t == 1) & (p == 0)).sum())
        f1s.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
        if t.min() == t.max():
            aucs.append(np.nan)
            continue
        aucs.append((p[t == 1].mean() + 1 - p[t == 0].mean()) / 2)
    return {"auc": float(np.nanmean(aucs)), "f1": float(np.mean(f1s)), "hl": hl}


class TestMetrics(unittest.TestCase):
    # NORM: caught, 1 false alarm in 3 negatives. MI: perfect. STTC, CD: 1 positive each, missed. HYP: not in gold.
    TRUTH = to_matrix(_sets("NORM", "MI STTC", "MI", "CD"))
    PRED = to_matrix(_sets("NORM", "MI", "NORM MI", ""))

    def test_values_worked_out_by_hand(self):
        got = score(self.TRUTH, self.PRED)
        self.assertAlmostEqual(got["auc"], (5 / 6 + 1 + 1 / 2 + 1 / 2) / 4)
        self.assertAlmostEqual(got["f1"], (2 / 3 + 1 + 0 + 0) / 4)
        self.assertAlmostEqual(got["hl"], 3 / 16)

    def test_per_class(self):
        auc, f1 = per_class(self.TRUTH, self.PRED)
        np.testing.assert_allclose(auc, [5 / 6, 1, 1 / 2, 1 / 2, np.nan])
        np.testing.assert_allclose(f1, [2 / 3, 1, 0, 0, np.nan])

    def test_a_class_outside_gold_costs_nothing_as_in_pulse(self):
        with_hyp = self.PRED.copy()
        with_hyp[:, SUPERCLASSES.index("HYP")] = True
        self.assertEqual(score(self.TRUTH, with_hyp), score(self.TRUTH, self.PRED))

    def test_a_class_every_item_holds_has_f1_but_no_auc(self):
        got = score(to_matrix(_sets("MI", "MI CD")), to_matrix(_sets("MI", "CD")))
        self.assertAlmostEqual(got["auc"], 1.0)  # CD alone
        self.assertAlmostEqual(got["f1"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(got["hl"], 1 / 4)

    def test_constant_answers_give_auc_50(self):
        for constant in ("", "NORM", " ".join(SUPERCLASSES)):
            self.assertAlmostEqual(score(self.TRUTH, to_matrix(_sets(*[constant] * 4)))["auc"], 0.5)

    def test_bootstrap_resamples_patients(self):
        one = summarize(self.TRUTH, self.PRED, np.array([7, 7, 7, 7]), 50)["auc"]
        self.assertEqual((one["low"], one["high"]), (one["estimate"], one["estimate"]))  # one patient: one resample
        four = summarize(self.TRUTH, self.PRED, np.arange(4), 50)["auc"]
        self.assertLess(four["low"], four["high"])


class TestReaders(unittest.TestCase):
    def test_ours_is_the_parsed_box(self):
        self.assertEqual(ecgbench_score.read_ours(_answer("MI", "CD")), {"MI", "CD"})
        self.assertEqual(ecgbench_score.read_ours(build_abstain_answer("no_ecg")), frozenset())
        for text in ("", "MI;CD", "The ECG shows \\boxed{LVH}", _answer("MI").split("\\boxed")[0]):
            self.assertIsNone(ecgbench_score.read_ours(text), text)

    def test_theirs_is_a_case_sensitive_substring_match(self):
        self.assertEqual(ecgbench_score.read_theirs("STTC;MI"), {"STTC", "MI"})
        self.assertEqual(ecgbench_score.read_theirs(_answer("NORM")), set(SUPERCLASSES))  # nine lines name every class
        self.assertIsNone(ecgbench_score.read_theirs("normal ecg"))

    def test_formats(self):
        self.assertTrue(ecgbench_score.in_our_format(_answer("MI")))
        for text in ("MI;CD", _answer("MI").split("\n", 1)[1], _answer("MI", box="LVH"),
                     build_abstain_answer("no_ecg"), "Unreadable: too dark.\n" + _answer("MI")):
            # their format, no heart rate, void box, abstention, abstention with a full read
            self.assertFalse(ecgbench_score.in_our_format(text), text)
        for text in ("MI", "STTC;MI", "CD; HYP\n"):
            self.assertTrue(ecgbench_score.in_their_format(text), text)
        for text in ("", "mi", "MI, CD", "MI: Myocardial Infarction", _answer("MI")):
            self.assertFalse(ecgbench_score.in_their_format(text), text)


def _random_text(rng: random.Random) -> str:
    """An answer in our format, in theirs, abstaining, cut off before the box or empty."""
    labels = rng.sample(SUPERCLASSES, rng.choice((1, 1, 1, 2, 3)))
    return rng.choices((_answer(*labels), ";".join(labels), build_abstain_answer("too_degraded"),
                        _answer(*labels).split("\\boxed")[0], ""), (80, 8, 4, 4, 4))[0]


def _random_items(rng: random.Random, n: int) -> list[Item]:
    return [Item(i, rng.randrange(n * 3 // 4), frozenset(rng.sample(SUPERCLASSES, rng.choice((1, 1, 2)))),
                 {"in_ecginstruct": rng.choice(("true", "false")), "header": rng.choice(("none", "meas", "demo")),
                  "fold10_split": "rare" if i < 29 else "edge" if i < 59 else "frozen"}) for i in range(n)]


class TestAgainstTheResearchScript(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.items = _random_items(rng, 400)
        self.answers = {item.ecg_id: _random_text(rng) for item in self.items}
        self.report = build_report(self.items, self.answers, n_boot=2)

    def test_same_metrics_overall_and_in_every_stratum(self):
        checked = 0
        for name, reference in (("ours", _ref_ours), ("theirs", _ref_theirs)):
            entry = self.report["readers"][name]
            groups = [(entry["overall"], self.items)]
            for stratum, values in entry["strata"].items():
                groups += [(scored, [i for i in self.items if i.strata[stratum] == value])
                           for value, scored in values.items()]
            for scored, members in groups:
                self.assertEqual(scored["n"], len(members))
                if len(members) < 30:
                    continue
                expected = _ref_metric([reference(self.answers[i.ecg_id]) or [] for i in members],
                                       [i.gold for i in members])
                for metric, value in expected.items():
                    self.assertAlmostEqual(scored[metric]["estimate"], value, places=12)
                checked += 1
        self.assertEqual(checked, 2 * (1 + 2 + 3 + 2))  # overall, then every stratum but "rare"

    def test_same_unparsed_answers(self):
        unparsed = [i for i, text in self.answers.items() if _ref_ours(text) is None]
        self.assertGreater(len(unparsed), 0)
        self.assertEqual(self.report["readers"]["ours"]["unparsed"], unparsed)

    def test_small_strata_show_their_size_only(self):
        strata = self.report["readers"]["ours"]["strata"]["fold10_split"]
        self.assertEqual(strata["rare"], {"n": 29})
        self.assertEqual((strata["edge"]["n"], "auc" in strata["edge"]), (30, True))

    def test_strata_resample_patients_too(self):
        one_patient = [replace(i, patient_id=-1) if i.strata["fold10_split"] == "edge" else i for i in self.items]
        report = build_report(one_patient, self.answers, n_boot=20)
        auc = report["readers"]["ours"]["strata"]["fold10_split"]["edge"]["auc"]
        self.assertEqual((auc["low"], auc["high"]), (auc["estimate"], auc["estimate"]))

    def test_where_the_two_box_readers_differ(self):
        """``parse_answer`` splits on commas only, voids a box with an unknown label and keeps the box of an answer
        that also abstains. No answer in our trained format does any of the three."""
        contradiction = "Unreadable: too dark.\n\\boxed{MI}"
        for text, research, ours in ((_answer("MI", box="MI; CD"), ["MI", "CD"], None),
                                     (_answer("MI", box="MI, LVH"), ["MI"], None), (contradiction, [], {"MI"})):
            self.assertEqual((_ref_ours(text), ecgbench_score.read_ours(text)), (research, ours))


class ScoreCase(BuildCase):
    """Five items the real builder writes; 1 and 2 are one patient."""

    GOLD = {1: "NORM", 2: "STTC;MI", 3: "MI", 4: "CD", 5: "HYP"}
    ANSWERS = {1: _answer("NORM"), 2: _answer("MI"), 3: _answer("NORM", "MI"), 4: "I cannot tell."}  # 5: no answer

    def setUp(self):
        super().setUp()
        records = {i: _record(i, set(g.split(";"))) for i, g in self.GOLD.items()}
        records[2] = replace(records[2], patient_id=records[1].patient_id)
        self.labels = ecgbench.Labels(records, dict.fromkeys(self.GOLD, MEASUREMENTS), {})
        self.run_build(in_ecginstruct={1, 2}, fold10={1: "frozen", 2: "frozen", 3: "fresh"})

    def preds(self, answers: dict[int, str | None], variant: str = "ecgb-up", condition: str = "image") -> list[dict]:
        return [{"ecg_id": i, "variant": variant, "condition": condition, "content": t} for i, t in answers.items()]

    def load(self, rows: list[dict], variant: str = "ecgb-up") -> dict[int, str]:
        return ecgbench_score.load_answers(_jsonl(self.tmp / "preds.jsonl", rows), variant, set(self.GOLD))


class TestLoad(ScoreCase):
    def test_items_from_a_build(self):
        items = ecgbench_score.load_items(self.out, "ecgb-up-theirs")
        self.assertEqual([i.ecg_id for i in items], [1, 2, 3, 4, 5])
        self.assertEqual([i.patient_id for i in items], [5001, 5001, 5003, 5004, 5005])
        self.assertEqual(items[1].gold, {"STTC", "MI"})
        self.assertEqual(items[1].strata, {"in_ecginstruct": "true", "header": "null", "fold10_split": "frozen"})
        self.assertEqual(items[4].strata, {"in_ecginstruct": "false", "header": "null", "fold10_split": "null"})

    def test_gold_is_ecgbenchs_where_our_label_differs(self):
        self.labels.records[4] = _record(4, {"MI"})
        self.run_build(in_ecginstruct={1, 2})
        self.assertEqual(ecgbench_score.load_items(self.out, "ecgb-up")[3].gold, {"CD"})

    def test_an_item_without_a_row_is_refused(self):
        del self.labels.measurements[3]  # the builder skips it, gold keeps it
        self.run_build(in_ecginstruct={1, 2})
        with self.assertRaises(SystemExit) as stop:
            ecgbench_score.load_items(self.out, "ecgb-up")
        self.assertIn("1 only in gold, 0 only in the other", str(stop.exception))

    def test_answers_keep_the_variant_and_the_image_condition(self):
        rows = (self.preds({8: "smoke"}, "clean") + self.preds({1: "a", 2: None}) + self.preds({1: "b"}, "ecgb-native")
                + self.preds({1: "c"}, condition="blank"))
        self.assertEqual(self.load(rows), {1: "a", 2: ""})
        self.assertEqual(self.load(rows, "ecgb-native"), {1: "b"})

    def test_gzipped_answers(self):
        path = self.tmp / "preds.jsonl.gz"
        path.write_bytes(gzip.compress(json.dumps(self.preds({1: "a"})[0]).encode()))
        self.assertEqual(ecgbench_score.load_answers(path, "ecgb-up", set(self.GOLD)), {1: "a"})

    def test_ambiguous_answer_files_are_refused(self):
        for rows, message in ((self.preds({1: "a"}, "ecgb-native"), "holds no 'image' answer"),
                              (self.preds({1: "a"}) * 2, "more than once, e.g. ECG 1"),
                              (self.preds({1: "a", 99: "b"}), "no gold item, e.g. ECG 99")):
            with self.assertRaises(SystemExit) as stop:
                self.load(rows)
            self.assertIn(message, str(stop.exception))


class TestReport(ScoreCase):
    def test_missing_and_unparsed_answers_stay_in_the_score(self):
        report = build_report(ecgbench_score.load_items(self.out, "ecgb-up"), self.ANSWERS, n_boot=2)
        ours = report["readers"]["ours"]
        self.assertEqual((report["items"], report["patients"], report["missing"], ours["unparsed"]), (5, 4, [5], [4]))
        self.assertEqual(ours["overall"]["n"], 5)
        # NORM: 1 false alarm in 4 negatives. MI: perfect. STTC, CD (unparsed) and HYP (missing) miss their positive.
        self.assertAlmostEqual(ours["overall"]["auc"]["estimate"], (7 / 8 + 1 + 3 / 2) / 5)
        self.assertAlmostEqual(ours["overall"]["f1"]["estimate"], (2 / 3 + 1) / 5)
        self.assertAlmostEqual(ours["overall"]["hl"]["estimate"], 4 / 25)
        self.assertEqual((report["format"]["ours"]["k"], report["format"]["ours"]["n"]), (3, 5))
        theirs = report["readers"]["theirs"]
        self.assertEqual((theirs["unparsed"], theirs["all_five"], ours["all_five"]), ([4], 3, 0))

    def test_abstentions_are_counted_and_are_not_unparsed(self):
        answers = self.ANSWERS | {4: build_abstain_answer("too_degraded")}
        report = build_report(ecgbench_score.load_items(self.out, "ecgb-up"), answers, n_boot=2)
        self.assertEqual((report["abstained"], report["readers"]["ours"]["unparsed"]), (1, []))

    def test_command_line_prints_every_count(self):
        rows = self.preds(self.ANSWERS) + self.preds({1: "NORM", 2: "MI;STTC", 3: "MI", 4: "CD", 5: "HYP"},
                                                     "ecgb-up-theirs")
        preds, out = _jsonl(self.tmp / "preds.jsonl", rows), self.tmp / "scores" / "up.json"

        def run(variant: str) -> str:
            argv = ["ecgbench_score", "--build", str(self.out), "--preds", str(preds), "--variant", variant, "--out",
                    str(out)]
            with mock.patch.object(sys, "argv", argv), self.assertLogs(ecgbench_score.logger, "INFO") as logs:
                ecgbench_score.main()
            return "\n".join(r.getMessage() for r in logs.records)

        text = run("ecgb-up")
        for part in ("ecgb-up (ours question): 5 items, 4 patients, 1 missing (scored as the empty set), 0 abstained",
                     "in ours format (asked): 3/5 (60.0%)", "in theirs format: 0/5 (0.0%)", "AUC 67.5 [",
                     "1 unparsed (scored as the empty set), 0 with all five classes",
                     "in_ecginstruct=true n=2: under 30 items, not scored"):
            self.assertIn(part, text)
        text = run("ecgb-up-theirs")
        self.assertIn("in theirs format (asked): 5/5 (100.0%)", text)
        self.assertIn("reader theirs: n=5: AUC 100.0 [", text)
        report = json.loads(out.read_text())
        self.assertEqual((report["question"], report["missing"]), ("theirs", []))
        self.assertEqual(report["readers"]["ours"]["unparsed"], [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
