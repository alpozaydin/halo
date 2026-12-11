"""Tests for the frontier-model reader: the confidence line, the row sample, the image paths, the fold-10 part, the
prompt arms and what every answer records. No request leaves the machine: ``frontier._post`` is mocked."""

import hashlib
import io
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inek3.ecg import frontier, frontier_compare, predict, run_eval
from inek3.ecg.fold10_split import load_split
from inek3.ecg.frontier import (
    CONFIDENCE_INSTRUCTION,
    DEFINITIONS_FILE,
    DEFINITIONS_SHA256,
    check_arm,
    remap_image,
    select_rows,
    split_confidence,
)
from inek3.ecg.report import parse_answer

ANSWER = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: no\nMI: yes\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 74 bpm\n\\boxed{MI}"
PREREGISTERED_SHA256 = "9afb5fb73bd543a44ddea96c454744ea266be1eb6dfeea94e626dbc23698fab1"  # the note, section 4
VOLUME = "/mnt/halo-absent/ecg/g1"  # the rows name Volume paths that are not on this machine
QUESTION = "Read this 12-lead ECG."
REPLY = {"choices": [{"message": {"content": ANSWER + '\nConfidence: {"SR": 90, "MI": 70}'}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.01},
         "model": "carbon-2026-12-01", "provider": "Google AI Studio"}
KEY = "sk-test-value-never-written"
P1 = ("--prompt-arm", "P1")
P2 = ("--prompt-arm", "P2", "--extra-instruction-file", str(DEFINITIONS_FILE))
P2_HIGH = ("--prompt-arm", "P2-high", "--extra-instruction-file", str(DEFINITIONS_FILE), "--effort", "high")


class _Stop(Exception):
    """Raised by the patched ``run_eval._run``: the test needs only the rows run_eval writes before predict."""


def _row(ecg_id, variant="clean"):
    image = f"{VOLUME}/images/test/full/{variant}/{ecg_id}.jpg"
    prompt = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": QUESTION}]}]
    return {"ecg_id": ecg_id, "patient_id": ecg_id, "variant": variant, "prompt": json.dumps(prompt),
            "superclasses": ["MI"] if ecg_id % 3 == 0 else ["NORM"], "rhythms": ["SR"], "rhythms_rate": ["SR"],
            "heart_rate": 74.0}


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class SplitConfidenceTest(unittest.TestCase):
    def test_confidence_line_becomes_probabilities_and_leaves_the_answer(self):
        text = ANSWER + '\nConfidence: {"SR": 90, "AFIB": 5, "MI": 70, "HYP": 100, "CD": 0}'
        content, probs = split_confidence(text)
        self.assertEqual(content, ANSWER)
        self.assertAlmostEqual(probs["SR"], 0.9)
        self.assertAlmostEqual(probs["HYP"], 1.0)
        self.assertEqual(probs["CD"], 0.0)
        self.assertIsNone(probs["NORM"])
        self.assertEqual(parse_answer(content).boxed, frozenset({"MI"}))

    def test_bold_marker_and_trailing_text_are_tolerated(self):
        text = ANSWER + '\n**Confidence:** {"SR": 80}\nThis is not medical advice.'
        content, probs = split_confidence(text)
        self.assertAlmostEqual(probs["SR"], 0.8)
        self.assertEqual(content, ANSWER + "\nThis is not medical advice.")

    def test_missing_or_broken_line_gives_no_probabilities(self):
        for text in (ANSWER, ANSWER + "\nConfidence: {SR: high}"):
            content, probs = split_confidence(text)
            self.assertEqual(content, text)
            self.assertTrue(all(p is None for p in probs.values()))

    def test_out_of_range_value_is_dropped(self):
        _, probs = split_confidence(ANSWER + '\nConfidence: {"SR": 150, "MI": -1, "CD": "70"}')
        self.assertIsNone(probs["SR"])
        self.assertIsNone(probs["MI"])
        self.assertIsNone(probs["CD"])


class RowSelectionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"ecg_id": i, "variant": v, "prompt": "[]"} for i in range(10) for v in ("clean", "photo")]

    def test_sample_is_seeded_in_file_order_and_of_one_variant(self):
        first = select_rows(self.rows, "clean", 4, seed=3)
        self.assertEqual(first, select_rows(self.rows, "clean", 4, seed=3))
        self.assertEqual(len(first), 4)
        self.assertTrue(all(r["variant"] == "clean" for r in first))
        ids = [r["ecg_id"] for r in first]
        self.assertEqual(ids, sorted(ids))
        self.assertNotEqual(ids, [r["ecg_id"] for r in select_rows(self.rows, "clean", 4, seed=4)])

    def test_no_limit_keeps_every_row_of_the_variant(self):
        self.assertEqual(len(select_rows(self.rows, "photo", 0, seed=0)), 10)


class RemapImageTest(unittest.TestCase):
    def test_image_prefix_is_replaced(self):
        prompt = [{"role": "user", "content": [{"type": "image", "image": "/mnt/halo/ecg/pilot/images/val/8.jpg"},
                                               {"type": "text", "text": "Read this 12-lead ECG."}]}]
        row = remap_image({"prompt": json.dumps(prompt)}, "/mnt/halo/ecg", "/tmp/local")
        self.assertEqual(json.loads(row["prompt"])[0]["content"][0]["image"], "/tmp/local/pilot/images/val/8.jpg")


class DefinitionsFileTest(unittest.TestCase):
    def test_committed_definitions_are_the_preregistered_bytes(self):
        data = DEFINITIONS_FILE.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), PREREGISTERED_SHA256)
        self.assertEqual(DEFINITIONS_SHA256, PREREGISTERED_SHA256)
        text = data.decode("utf-8")
        self.assertTrue(text.startswith("\nDefinitions used to score your answer:\n- SR: sinus rhythm at 60 to 100"))
        self.assertTrue(text.endswith("alongside a rhythm statement."))  # no final newline: the hash covers none


class ArmCheckTest(unittest.TestCase):
    def test_labels_that_would_misdescribe_the_request_are_refused(self):
        check_arm("P1", "low", None)
        check_arm("P2", "low", DEFINITIONS_SHA256)
        check_arm("P2-high", "high", DEFINITIONS_SHA256)
        check_arm("P1", "none", None)  # an endpoint that takes no effort field
        wrong = (("P2", "low", None), ("P2", "low", "0" * 64), ("P1", "low", DEFINITIONS_SHA256),
                 ("P2-high", "low", DEFINITIONS_SHA256), ("P2", "high", DEFINITIONS_SHA256), ("P1", "high", None))
        for arm, effort, sha in wrong:
            with self.assertRaises(SystemExit, msg=f"{arm} at {effort} with {sha}"):
                check_arm(arm, effort, sha)


class MainTest(unittest.TestCase):
    """frontier.main end to end on rows that name Volume paths, with the endpoint mocked."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.images = self.root / "g1"  # a copy of the Volume folder: images/ is under it

    def write_rows(self, rows):
        for r in rows:
            image = self.images / "images" / "test" / "full" / r["variant"] / f"{r['ecg_id']}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f"jpeg {r['variant']} {r['ecg_id']}".encode())
        path = self.root / "rows.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def run_main(self, rows_path, out, *flags, reply=REPLY, post=None):
        """frontier.main with ``flags`` against a mocked endpoint, kept in ``self.post``; the calls it got."""
        argv = ["frontier", "--rows", str(rows_path), "--out", str(out), "--model", "m",
                "--api-key-env", "FRONTIER_TEST_KEY", "--max-cost", "5", "--workers", "1", *flags]
        self.post = post or mock.MagicMock(return_value=reply)
        with mock.patch.object(frontier, "_post", self.post), mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {"FRONTIER_TEST_KEY": KEY}):
            frontier.main()
        return self.post.call_args_list

    def assert_refused(self, words, rows_path, out, *flags):
        """frontier.main stops with a message that holds ``words``, before any request."""
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as caught, mock.patch.object(sys, "stderr", stderr):
            self.run_main(rows_path, out, *flags)
        self.assertIn(words, f"{caught.exception.code} {stderr.getvalue()}")
        self.assertEqual(self.post.call_count, 0)

    def run_eval_rows(self, rows_path, part):
        """The rows.jsonl that ``run_eval --part`` writes for ``rows_path``; it is stopped before predict starts."""
        out = self.root / f"run_eval-{part}"
        argv = ["run_eval", "--model", "ecg", "--rows", str(rows_path), "--out", str(out), "--part", part,
                "--variant", "clean"]
        with mock.patch.object(run_eval, "_run", side_effect=_Stop), mock.patch.object(sys, "argv", argv), \
                self.assertRaises(_Stop):
            run_eval.main()
        return out / "rows.jsonl"

    def test_image_root_sends_the_bytes_predict_sends(self):
        rows = [_row(i) for i in (1, 2, 3)]
        path = self.write_rows(rows)
        out = self.root / "out.jsonl"
        calls = self.run_main(path, out, *P1, "--image-root", str(self.images))
        self.assertEqual(len(calls), 3)
        for call, row, answer in zip(calls, rows, _lines(out), strict=True):
            sent = call.args[2]["messages"][0]["content"][0]
            self.assertEqual(sent, predict.build_messages(row, "image", None, self.images)[0]["content"][0])
            file = predict.resolve_image(predict.image_ref(row), self.images)
            self.assertEqual(file, self.images / "images" / "test" / "full" / "clean" / f"{row['ecg_id']}.jpg")
            self.assertEqual(answer["image"], predict.image_ref(row))  # the Volume path, as the rows name it
            self.assertEqual(answer["image_sha256"], hashlib.sha256(file.read_bytes()).hexdigest())

    def test_older_image_flags_still_work_and_do_not_mix_with_image_root(self):
        row = _row(1)
        path = self.write_rows([row])
        calls = self.run_main(path, self.root / "old.jsonl", *P1, "--image-from", VOLUME,
                              "--image-to", str(self.images))
        self.assertEqual(calls[0].args[2]["messages"][0]["content"][0],
                         predict.build_messages(row, "image", None, self.images)[0]["content"][0])
        self.assert_refused("--image-root replaces --image-from/--image-to", path, self.root / "both.jsonl", *P1,
                            "--image-root", str(self.images), "--image-to", str(self.images))
        # --image-to reads the swapped path itself: a copy that is not there is refused, never replaced by an image
        # that happens to sit under the rows' own folder.
        beside = self.images / "rows.jsonl"
        beside.write_text(path.read_text())
        self.assert_refused("1 of 1 images are not here", beside, self.root / "elsewhere.jsonl", *P1,
                            "--image-from", VOLUME, "--image-to", str(self.root / "empty"))

    def test_missing_images_stop_the_run_before_any_request(self):
        path = self.write_rows([_row(1)])
        # The default root is the rows' folder, which holds no images/.
        self.assert_refused("1 of 1 images are not here", path, self.root / "out.jsonl", *P1)

    def test_part_selects_the_rows_run_eval_scores(self):
        split = load_split(run_eval.SPLIT_FILE)
        frozen, fresh, excluded = (sorted(split[k])[:4] for k in ("frozen", "fresh", "excluded"))
        fold10 = split["frozen"] | split["fresh"] | split["excluded"]
        other = [i for i in range(1, 100) if i not in fold10][:3]  # rows of another fold
        ids = [*frozen, *fresh, *excluded, *other]
        random.Random(0).shuffle(ids)  # file order is not id order
        rows = [_row(i, v) for i in ids for v in ("clean", "photo")]
        path = self.write_rows(rows)
        for part, half in (("frozen", frozen), ("fresh", fresh)):
            scored = self.run_eval_rows(path, part)
            out, rows_out = self.root / f"preds-{part}.jsonl", self.root / f"rows-{part}.jsonl"
            self.run_main(path, out, *P1, "--part", part, "--image-root", str(self.images),
                          "--rows-out", str(rows_out))
            self.assertEqual(rows_out.read_text(), scored.read_text())  # byte for byte the rows run_eval writes
            self.assertEqual([a["ecg_id"] for a in _lines(out)], [r["ecg_id"] for r in _lines(scored)])
            self.assertEqual({a["ecg_id"] for a in _lines(out)}, set(half))
            self.assertEqual({a["variant"] for a in _lines(out)}, {"clean"})
        sample = select_rows(rows, "clean", 2, 0, "frozen")  # --limit samples within the selected half
        self.assertEqual(len(sample), 2)
        self.assertLessEqual({r["ecg_id"] for r in sample}, set(frozen))

    def test_extra_instruction_goes_between_the_question_and_the_confidence_line(self):
        path = self.write_rows([_row(1)])
        definitions = DEFINITIONS_FILE.read_bytes().decode("utf-8")
        for arm, flags, extra, sha in (("P1", P1, "", None), ("P2", P2, definitions, PREREGISTERED_SHA256)):
            out = self.root / f"{arm}.jsonl"
            calls = self.run_main(path, out, *flags, "--image-root", str(self.images))
            text = calls[0].args[2]["messages"][0]["content"][-1]["text"]
            self.assertEqual(text, QUESTION + extra + CONFIDENCE_INSTRUCTION)
            answer = _lines(out)[0]
            self.assertEqual((answer["prompt_arm"], answer["extra_instruction_sha256"]), (arm, sha))
        self.assertIn(QUESTION + "\nDefinitions used to score your answer:\n- SR: ", text)
        self.assertIn("alongside a rhythm statement.\nAfter the \\boxed{...} line", text)
        edited = self.root / "edited.txt"
        edited.write_bytes(DEFINITIONS_FILE.read_bytes() + b"\n")  # one added newline is another file
        self.assert_refused(f"not the pre-registered {PREREGISTERED_SHA256}", path, self.root / "edited.jsonl",
                            "--prompt-arm", "P2", "--extra-instruction-file", str(edited), "--image-root",
                            str(self.images))

    def test_prompt_arm_reaches_the_scorer(self):
        rows = [_row(i) for i in (1, 2, 3, 4)]
        path = self.write_rows(rows)
        for arm, flags in (("P1", P1), ("P2", P2), ("P2-high", P2_HIGH)):
            out = self.root / f"{arm}.jsonl"
            calls = self.run_main(path, out, *flags, "--image-root", str(self.images))
            self.assertEqual({c.args[2]["reasoning"]["effort"] for c in calls}, {"high" if "high" in arm else "low"})
            answers = frontier_compare.load_answers(out)
            self.assertEqual({a["prompt_arm"] for a in answers.values()}, {arm})
            result = frontier_compare.compare(rows, answers, {"them": answers}, primary="them", draws=20)
            self.assertEqual(result["contrasts"]["them"]["definitions_given"], arm.startswith("P2"))

    def test_every_answer_records_model_endpoint_provider_effort_and_date(self):
        path = self.write_rows([_row(1)])
        out = self.root / "astra.jsonl"
        reply = {**REPLY, "usage": {"prompt_tokens": 1000, "completion_tokens": 100}, "model": "astra-2026-11-20"}
        del reply["provider"]  # a provider's own endpoint names no provider
        calls = self.run_main(path, out, *P1, "--image-root", str(self.images), "--base-url", "https://api.x.test/v1/",
                              "--effort-field", "openai", "--price-in", "8", "--price-out", "40",
                              "--max-tokens", "4000", reply=reply)
        url, headers, body = calls[0].args
        self.assertEqual(url, "https://api.x.test/v1/chat/completions")
        self.assertEqual((body["reasoning_effort"], body["max_completion_tokens"]), ("low", 4000))
        self.assertNotIn("temperature", body)
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        a = _lines(out)[0]
        self.assertEqual((a["model"], a["model_served"], a["endpoint"], a["provider"], a["provider_pin"]),
                         ("m", "astra-2026-11-20", url, None, None))
        self.assertEqual((a["effort"], a["max_tokens"], a["prompt_arm"]), ("low", 4000, "P1"))
        self.assertEqual(a["selection"], {"part": "all", "limit": 0, "sample_seed": 0})
        self.assertRegex(a["date"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertAlmostEqual(a["cost_usd"], (1000 * 8 + 100 * 40) / 1e6)

        pinned = self.root / "carbon.jsonl"
        calls = self.run_main(path, pinned, *P1, "--image-root", str(self.images), "--provider", "google-ai-studio")
        self.assertEqual(calls[0].args[2]["provider"],
                         {"only": ["google-ai-studio"], "allow_fallbacks": False, "require_parameters": True})
        a = _lines(pinned)[0]
        self.assertEqual((a["provider_pin"], a["provider"], a["model_served"], a["cost_usd"]),
                         ("google-ai-studio", "Google AI Studio", "carbon-2026-12-01", 0.01))
        for answers in (out, pinned):
            self.assertNotIn(KEY, answers.read_text())  # the key is sent, never written

    def test_an_endpoint_without_cost_needs_prices(self):
        path = self.write_rows([_row(1)])
        self.assert_refused("--max-cost needs --price-in and --price-out", path, self.root / "out.jsonl", *P1,
                            "--image-root", str(self.images), "--base-url", "https://api.x.test/v1",
                            "--effort-field", "openai")

    def test_resume_asks_only_failed_rows_and_refuses_another_setting(self):
        path = self.write_rows([_row(1), _row(2)])
        out = self.root / "p1.jsonl"
        flags = (*P1, "--image-root", str(self.images))
        self.run_main(path, out, *flags, post=mock.MagicMock(side_effect=[REPLY, RuntimeError("request failed")]))
        self.assertEqual([a["error"] is None for a in _lines(out)], [True, False])
        self.assertEqual(len(self.run_main(path, out, *flags)), 1)  # the failed request is asked again
        self.assertEqual(len(self.run_main(path, out, *flags)), 0)  # a plain resume asks nothing
        for other in (P2, ("--prompt-arm", "P1", "--effort", "medium"), ("--prompt-arm", "P1", "--limit", "1")):
            self.assert_refused("holds answers from another setting", path, out, *other, "--image-root",
                                str(self.images))
        self.assertEqual(len(_lines(out)), 3)  # the refused runs wrote nothing

    def test_shared_budget_counts_toward_max_cost(self):
        path = self.write_rows([_row(1)])
        other = self.root / "other-arm.jsonl"
        other.write_text(json.dumps({"ecg_id": 9, "cost_usd": 5.0}) + "\n")  # the whole --max-cost 5
        flags = (*P1, "--image-root", str(self.images))
        self.assertEqual(len(self.run_main(path, self.root / "a.jsonl", *flags, "--shared-budget", str(other))), 0)
        absent = self.root / "not-yet-run.jsonl"
        self.assertEqual(len(self.run_main(path, self.root / "b.jsonl", *flags, "--shared-budget", str(absent))), 1)


if __name__ == "__main__":
    unittest.main()
