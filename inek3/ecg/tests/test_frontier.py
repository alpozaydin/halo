"""Tests for the frontier-model reader: the confidence line, the row sample and the image path remap."""

import json
import unittest

from inek3.ecg.frontier import remap_image, select_rows, split_confidence
from inek3.ecg.report import parse_answer

ANSWER = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: no\nMI: yes\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 74 bpm\n\\boxed{MI}"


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


if __name__ == "__main__":
    unittest.main()
