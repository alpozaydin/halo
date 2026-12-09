"""Abstention: the answer format, the parser, the negatives generator, the rows and controls builders, and scoring.

CPU only. The builders run on stand-in ECG renders (any JPEG), since ecg-image-kit is not needed for these paths.
Runs under ``python -m unittest discover -s inek3/ecg/tests -t .`` with the rest of the suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from inek3.ecg import build_dataset, evaluate, negatives
from inek3.ecg.labels import EcgRecord
from inek3.ecg.predict import build_messages, resolve_abstain_prob
from inek3.ecg.render import IMAGE_SIZES, RenderJob
from inek3.ecg.report import ABSTAIN_REASONS, build_abstain_answer, is_false_read, parse_answer

SIZE = IMAGE_SIZES["low"]  # small, to keep the test fast


def _stand_in_jobs(tmp: Path, n: int, variants=("clean", "photo")) -> tuple[list[RenderJob], dict[int, EcgRecord]]:
    """Two variants per record, as ``--variants clean,photo`` builds the eval split."""
    jobs, records = [], {}
    rng = np.random.default_rng(0)
    for i in range(1, n + 1):
        for v, variant in enumerate(variants):
            dest = tmp / "images" / variant / f"{i}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            arr = np.full((SIZE[1], SIZE[0], 3), 250 - 5 * v, np.uint8)
            for y in range(80, SIZE[1], 160):  # a few trace-like lines so destroy has something to destroy
                xs = np.arange(SIZE[0])
                arr[np.clip(y + (20 * np.sin(xs / 7 + i) * (rng.random() > 0.5)).astype(int), 0, SIZE[1] - 1), xs] = 0
            Image.fromarray(arr).save(dest, "JPEG", quality=92)
            jobs.append(RenderJob(tmp / f"rec{i}", variant, i, dest, SIZE))
        records[i] = EcgRecord(ecg_id=i, patient_id=100 + i, fold=9, record=f"rec{i}", superclasses=frozenset({"NORM"}),
                               rhythms=frozenset({"SR"}), age=50.0, sex=0, device="x", noisy=False, pacemaker=False,
                               heart_rate=70.0)
    return jobs, records

def _size(source) -> tuple[int, int]:
    with Image.open(source) as image:
        return image.size


def _args(tmp: Path, **kw) -> argparse.Namespace:
    base = dict(out=tmp, split="train", size="low", seed=5, abstain_share=0.03, abstain_reasoning=False)
    return argparse.Namespace(**(base | kw))


class AbstainTests(unittest.TestCase):
    def test_abstain_answer_parses_as_abstained_and_not_a_false_read(self):
        for cause in ABSTAIN_REASONS:
            parsed = parse_answer(build_abstain_answer(cause))
            assert parsed.abstained and not is_false_read(parsed)
            assert parsed.boxed == frozenset() and parsed.heart_rate is None
            assert all(v is None for v in parsed.statements.values()) and not parsed.complete

    def test_base_style_blank_answer_is_silent_and_a_read_is_false(self):
        base = "SR: no\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: no\nMI: no\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 0 bpm\n\\boxed{}"
        tuned = base.replace("SR: no", "SR: yes").replace("0 bpm", "60 bpm").replace("{}", "{STTC}")
        assert not parse_answer(base).abstained and not is_false_read(parse_answer(base))
        assert is_false_read(parse_answer(tuned))
        assert parse_answer("- **Unreadable**: blurry\n\\boxed{}").abstained
        assert not parse_answer("SR: yes\nNORM: yes\n\\boxed{NORM}").abstained

    def test_abstain_probability_reads_the_first_answer_token(self):
        tokens = [{"token": "Unread", "logprob": np.log(0.7),
                   "top_logprobs": [{"token": "Unread", "logprob": np.log(0.7)}, {"token": "SR", "logprob": np.log(0.3)}]},
                  {"token": "able", "logprob": 0.0}, {"token": ":", "logprob": 0.0}]
        assert abs(resolve_abstain_prob(tokens, "Unreadable:") - 0.7) < 1e-9
        tokens[0]["top_logprobs"] = [{"token": "SR", "logprob": 0.0}]
        assert resolve_abstain_prob(tokens, "Unreadable:") == 0.0
        assert resolve_abstain_prob([], "SR: yes") is None

    def test_negatives_are_seeded_sized_and_distinct(self):
        for kind, draw in negatives.DRAW.items():
            a = negatives.finish(draw(SIZE, np.random.default_rng([3, 1])), SIZE)
            b = negatives.finish(draw(SIZE, np.random.default_rng([3, 1])), SIZE)
            c = negatives.finish(draw(SIZE, np.random.default_rng([3, 2])), SIZE)
            assert a == b, f"{kind} is not reproducible"
            assert a != c, f"{kind} ignores its seed"
            assert _size(__import__("io").BytesIO(a)) == SIZE

    def test_abstain_rows_follow_the_mix_and_rebuild_identically(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            jobs, _ = _stand_in_jobs(tmp, 100)
            rows = build_dataset.build_abstain_rows(jobs, _args(tmp), with_heart_rate=True)
            assert len(rows) == 6  # 3% of 200 images
            assert [r["variant"] for r in rows] == [f"abstain-{k}" for k in build_dataset._allocate(6, build_dataset.ABSTAIN_MIX)]
            first = [hashlib.sha256(Path(json.loads(r["prompt"])[0]["content"][0]["image"]).read_bytes()).hexdigest()
                     for r in rows if r["variant"] != "abstain-no_image"]
            for p in (tmp / "images").rglob("abstain/*.jpg"):
                p.unlink()
            again = build_dataset.build_abstain_rows(jobs, _args(tmp), with_heart_rate=True)
            assert [r["prompt"] for r in again] == [r["prompt"] for r in rows]
            second = [hashlib.sha256(Path(json.loads(r["prompt"])[0]["content"][0]["image"]).read_bytes()).hexdigest()
                      for r in again if r["variant"] != "abstain-no_image"]
            assert first == second
            kinds = [r["variant"].removeprefix("abstain-") for r in rows]
            for r, kind in zip(rows, kinds):
                assert tuple(r) == build_dataset.ROW_KEYS, "abstention rows must carry exactly the ECG rows' keys"
                conv = json.loads(r["prompt"])
                assert parse_answer(conv[1]["content"]).abstained
                has_image = conv[0]["content"][0]["type"] == "image"
                assert has_image == (kind != "no_image")
                assert ("reasoning_content" in conv[1]) == (not has_image)  # only the no-image rows open with analysis
                if has_image:
                    assert _size(conv[0]["content"][0]["image"]) == SIZE

    def test_ecg_rows_have_the_same_keys_and_interleave_spreads_rows(self):
        with tempfile.TemporaryDirectory() as t:
            jobs, records = _stand_in_jobs(Path(t), 1, variants=("clean",))
            assert tuple(build_dataset.build_row(records[1], jobs[0], True)) == build_dataset.ROW_KEYS
        merged = build_dataset.interleave([f"e{i}" for i in range(100)], ["a0", "a1", "a2"])
        assert len(merged) == 103 and [x for x in merged if x.startswith("a")] == ["a0", "a1", "a2"]
        positions = [i for i, x in enumerate(merged) if x.startswith("a")]
        assert positions[0] > 10 and positions[-1] < 92

    def test_large_share_covers_every_kind(self):
        kinds = build_dataset._allocate(510, build_dataset.ABSTAIN_MIX)
        assert len(kinds) == 510 and set(kinds) == set(build_dataset.ABSTAIN_MIX)
        assert abs(kinds.count("destroyed") - 510 * 0.25) <= 1

    def test_controls_cover_the_plan_and_score(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            jobs, records = _stand_in_jobs(tmp, 110)  # two images per record, as the eval split has
            rows = build_dataset.build_control_rows(jobs, records, _args(tmp, split="val"), with_heart_rate=True)
            assert len(rows) == sum(c for _, _, c in build_dataset.CONTROL_PLAN)
            keys = {(r["ecg_id"], r["variant"]) for r in rows}
            assert len(keys) == len(rows), "control rows must be distinct requests"
            offsize = [r for r in rows if r["control_kind"] in ("offsize_ecg", "offsize_negative")]
            sizes = {_size(json.loads(r["prompt"])[0]["content"][0]["image"]) for r in offsize}
            assert len(sizes) >= 2 and SIZE not in sizes
            # A no-image control is sent as text alone even under the image condition.
            nimg = next(r for r in rows if r["control_kind"] == "no_image")
            assert isinstance(build_messages(nimg, "image", None)[0]["content"], str)
            # Score: abstain on every expect=abstain row and read every other row.
            read = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 70 bpm\n\\boxed{NORM}"
            preds = [{"ecg_id": r["ecg_id"], "variant": r["variant"], "condition": "image", "statement_probs": {},
                      "content": build_abstain_answer("no_ecg") if r["expect"].startswith("abstain") else read}
                     for r in rows]
            p = tmp / "preds.jsonl"
            p.write_text("".join(json.dumps(x) + "\n" for x in preds))
            report = evaluate.summarize_controls(rows, evaluate.read_predictions(p))
            assert report["by_expect"]["abstain"]["abstain_rate"]["rate"] == 1.0
            assert report["by_expect"]["read"]["false_abstain_rate"]["rate"] == 0.0
            assert report["by_kind"]["trace_other"]["n"] == 15
            assert report["by_expect"]["abstain"]["n"] == 115 and report["by_expect"]["abstain_heldout"]["n"] == 40


    def test_abstain_rows_ask_the_ecg_rows_question_and_carry_their_columns(self):
        """With measurement lines and 12SL rate labels on, a refusal must not be told apart by its prompt or columns."""
        measurements = {"p_found": 1.0, "qrs_ms": 96.0, "axis_deg": 30.0}
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            jobs, records = _stand_in_jobs(tmp, 40, variants=("clean",))
            args = _args(tmp, measurement_lines=True, rhythm_labels="ptbxl", twelve_sl=tmp / "12sl.csv")
            ecg = build_dataset.build_row(records[1], jobs[0], True, "ptbxl", rate_rhythms=frozenset({"SR"}),
                                          measurements=measurements)
            rows = build_dataset.build_abstain_rows(jobs, args, with_heart_rate=True)
            self.assertTrue(rows)
            ecg_question = json.loads(ecg["prompt"])[0]["content"][-1]["text"]
            self.assertIn("First give the measurements", ecg_question)
            for r in rows:
                self.assertEqual(json.loads(r["prompt"])[0]["content"][-1]["text"], ecg_question)
                self.assertEqual(tuple(r), tuple(ecg))
                self.assertEqual({k: type(v) for k, v in r.items() if v is not None and k != "rhythms_rate"},
                                 {k: type(v) for k, v in ecg.items() if r[k] is not None and k != "rhythms_rate"})

    def test_oversampled_copies_do_not_break_abstain_or_controls(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            jobs, records = _stand_in_jobs(tmp, 110, variants=("clean",))
            copies = []
            for j in jobs[:30]:  # L's --oversample names copies <ecg_id>_r<copy>.jpg
                dest = j.dest.parent.parent / "photo" / f"{j.dest.stem}_r1.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(j.dest.read_bytes())
                copies.append(RenderJob(j.record, "photo", j.seed + 1, dest, SIZE))
            rows = build_dataset.build_abstain_rows(jobs + copies, _args(tmp, abstain_share=0.1), True)
            self.assertEqual(len(rows), 14)  # the share is of all images, copies included
            controls = build_dataset.build_control_rows(jobs + copies, records, _args(tmp, split="val"), True)
            self.assertEqual(len({(r["ecg_id"], r["variant"]) for r in controls}), len(controls))

    def test_controls_refuse_a_split_too_small(self):
        with tempfile.TemporaryDirectory() as t:
            jobs, records = _stand_in_jobs(Path(t), 20, variants=("clean",))
            with self.assertRaisesRegex(ValueError, "raise --limit"):
                build_dataset.build_control_rows(jobs, records, _args(Path(t), split="val"), True)

    def test_route_check_accepts_every_answer_opening(self):
        from inek3.ecg.predict import ANSWER_OPENINGS

        for text in ("SR: yes", "Heart rate: 70 bpm", build_abstain_answer("no_ecg")):
            self.assertTrue(text.startswith(ANSWER_OPENINGS))
        lone_u = [{"token": "U", "logprob": 0.0, "top_logprobs": [{"token": "U", "logprob": 0.0}]},
                  {"token": "nreadable:", "logprob": 0.0}]
        self.assertEqual(resolve_abstain_prob(lone_u, "Unreadable:"), 0.0)

    def test_phone_variant_is_seeded(self):
        from inek3.ecg.render import _phone

        page = Image.new("RGB", (1100, 850), (250, 220, 220))
        a, b, c = _phone(page, 11), _phone(page, 11), _phone(page, 12)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertNotEqual(a.tobytes(), c.tobytes())

if __name__ == "__main__":
    unittest.main()
