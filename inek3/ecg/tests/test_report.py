"""Tests for the answer format, its parser and the per-statement probabilities read from token log-probabilities."""

import math
import unittest

from inek3.ecg.labels import EcgRecord
from inek3.ecg.predict import build_shuffle, resolve_statement_probs
from inek3.ecg.report import STATEMENTS, build_answer, parse_answer


def _record(superclasses, rhythms, heart_rate=None):
    return EcgRecord(ecg_id=1, patient_id=7, fold=10, record="records500/00000/00001_hr",
                     superclasses=frozenset(superclasses), rhythms=frozenset(rhythms), age=60.0, sex=0,
                     device="CS-12", noisy=False, pacemaker=False, heart_rate=heart_rate)


def _tokens(text, alternatives):
    """Split ``text`` into one token per line piece; ``alternatives`` maps a token index to its top logprobs."""
    pieces = []
    for line in text.split("\n"):
        if ":" in line:
            name, value = line.split(":", 1)
            pieces += [name, ":", value]
        else:
            pieces.append(line)
        pieces.append("\n")
    tokens = [{"token": p, "logprob": 0.0} for p in pieces[:-1]]
    for i, alts in alternatives.items():
        tokens[i]["top_logprobs"] = [{"token": t, "logprob": lp} for t, lp in alts]
    return tokens


class AnswerRoundTripTest(unittest.TestCase):
    def test_multilabel_answer_parses_back(self):
        answer = build_answer(_record({"MI", "CD"}, {"SR"}, heart_rate=71.6), with_heart_rate=True)
        self.assertTrue(answer.endswith("Heart rate: 72 bpm\n\\boxed{MI, CD}"))
        parsed = parse_answer(answer)
        self.assertTrue(parsed.complete)
        self.assertEqual(parsed.boxed, frozenset({"MI", "CD"}))
        self.assertEqual(parsed.heart_rate, 72.0)
        self.assertEqual({n for n, v in parsed.statements.items() if v}, {"SR", "MI", "CD"})

    def test_record_without_superclass_is_refused(self):
        with self.assertRaises(ValueError):
            build_answer(_record(set(), {"SR"}), with_heart_rate=False)

    def test_unknown_label_voids_the_box_and_missing_lines_stay_none(self):
        parsed = parse_answer("SR: yes\nAFIB: no\n\\boxed{NORM, LBBB}")
        self.assertIsNone(parsed.boxed)
        self.assertIsNone(parsed.statements["MI"])
        self.assertFalse(parsed.complete)

    def test_rhythm_names_in_the_box_are_dropped(self):
        self.assertEqual(parse_answer("\\boxed{SR, STTC, HYP}").boxed, frozenset({"STTC", "HYP"}))
        self.assertEqual(parse_answer("\\boxed{AFIB}").boxed, frozenset())

    def test_last_line_per_statement_and_last_box_count(self):
        parsed = parse_answer("MI: yes\nMI: no\n\\boxed{MI}\nfinal \\boxed{STTC}")
        self.assertFalse(parsed.statements["MI"])
        self.assertEqual(parsed.boxed, frozenset({"STTC"}))


class StatementProbabilityTest(unittest.TestCase):
    def test_yes_probability_renormalizes_over_yes_and_no(self):
        text = "\n".join(f"{n}: no" for n in STATEMENTS) + "\n\\boxed{}"
        # Token layout per statement line: name, ':', ' no', '\n'; statement k's value token is at 4k + 2.
        mi = STATEMENTS.index("MI")
        tokens = _tokens(text, {4 * mi + 2: [(" no", math.log(0.6)), (" yes", math.log(0.2)), (" maybe", math.log(0.2))]})
        probs = resolve_statement_probs(tokens, text)
        self.assertAlmostEqual(probs["MI"], 0.25)
        self.assertEqual(probs["SR"], 0.0)  # no alternatives recorded: the chosen token alone, " no"

    def test_reasoning_before_the_answer_is_skipped(self):
        answer = "\n".join(f"{n}: yes" for n in STATEMENTS) + "\n\\boxed{NORM}"
        text = "Thinking: SR: no maybe\n" + answer
        probs = resolve_statement_probs(_tokens(text, {}), answer)
        self.assertEqual(probs["SR"], 1.0)

    def test_value_token_merged_with_the_colon_is_found(self):
        text = "\n".join(f"{n}: no" for n in STATEMENTS) + "\n\\boxed{}"
        tokens = []
        for line in text.split("\n"):
            if ":" in line:
                name, value = line.split(": ", 1)
                tokens += [{"token": name, "logprob": 0.0}, {"token": ": ", "logprob": 0.0},
                           {"token": value, "logprob": 0.0, "top_logprobs": [{"token": "no", "logprob": math.log(0.7)},
                                                                              {"token": "yes", "logprob": math.log(0.3)}]}]
            else:
                tokens.append({"token": line, "logprob": 0.0})
            tokens.append({"token": "\n", "logprob": 0.0})
        probs = resolve_statement_probs(tokens[:-1], text)
        self.assertAlmostEqual(probs["HYP"], 0.3)

    def test_first_line_after_the_channel_header_is_found(self):
        answer = "\n".join(f"{n}: yes" for n in STATEMENTS) + "\n\\boxed{NORM}"
        text = "We need to read it.<|end|><|start|>assistant to=user<|message|>" + answer
        tokens = _tokens(text, {})
        self.assertEqual(resolve_statement_probs(tokens, answer)["SR"], 1.0)

    def test_empty_answer_gives_no_probabilities(self):
        self.assertTrue(all(v is None for v in resolve_statement_probs([{"token": "x", "logprob": 0.0}], "").values()))


class MarkdownAnswerTest(unittest.TestCase):
    def test_bulleted_bold_lines_parse(self):
        parsed = parse_answer("- **SR**: yes\n* AFIB: **no**\n1. MI: no")
        self.assertTrue(parsed.statements["SR"])
        self.assertFalse(parsed.statements["AFIB"])
        self.assertFalse(parsed.statements["MI"])


class ShuffleTest(unittest.TestCase):
    def test_every_row_gets_another_patients_image_of_the_same_variant(self):
        rows = [{"patient_id": p, "variant": v} for p in (1, 1, 2, 3, 4, 5) for v in ("clean", "photo")]
        mapping = build_shuffle(rows, seed=3)
        self.assertEqual(sorted(mapping.values()), list(range(len(rows))))
        self.assertTrue(all(rows[i]["patient_id"] != rows[j]["patient_id"] for i, j in mapping.items()))
        self.assertTrue(all(rows[i]["variant"] == rows[j]["variant"] for i, j in mapping.items()))


if __name__ == "__main__":
    unittest.main()
