"""The demo sends the eval's request for one image and reads the reply as the eval does. No server, GPU or network.

The eval side is the team's own code, not a copy: ``run_eval.main`` builds the predict command from its defaults (the
call is captured instead of run), then ``predict.main`` runs that command on a one-row split written by
``build_dataset.build_row`` in answer format (b), with its HTTP post captured and answered by a vLLM-shaped reply.

    python -I -B -m unittest discover -s inek3/ege/demo/backend/tests -p test_eval_request.py

One field differs, by design: ``model``, the served name. The demo's server names come from
``glimmer_serving.serve_argv`` (glimmer-base, ecg-lora); the eval's from serve.sh (base, ecg). It routes the request
to the base model or the adapter and never enters the prompt. The seed is the eval's first (run_eval --seeds 0,1,2);
seeds 1 and 2 differ from the demo body in ``seed`` alone, which changes nothing at temperature 0.
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
import ecg_demo_core as core  # noqa: E402  (puts the team repo on sys.path)
from inek3.ecg import build_dataset, predict, run_eval  # noqa: E402
from inek3.ecg.labels import EcgRecord  # noqa: E402
from inek3.ecg.render import RenderJob  # noqa: E402
from inek3.ecg.report import (REASONING_EFFORT, STATEMENTS, build_abstain_answer, build_answer, build_question,  # noqa: E402
                               measurement_lines)

EVAL_NAMES = {"base": "base", "ecg": "ecg"}  # inek3/ecg/serve.sh --served-model-name base, --lora-modules ecg=...
MEASUREMENTS = {"p_found": 0.0, "qrs_ms": 128.4, "axis_deg": -42.0}  # 12SL-style values, as labels.load_measurements
RECORD = EcgRecord(ecg_id=9001, patient_id=19001, fold=10, record="records500/09000/09001_hr",
                   superclasses=frozenset({"CD", "HYP"}), rhythms=frozenset({"SR"}), age=61.0, sex=1, device="CS-12",
                   noisy=False, pacemaker=False, heart_rate=71.6)
P_YES = {name: 0.05 + 0.1 * i for i, name in enumerate(STATEMENTS)}


class _Captured(Exception):
    pass


def ecg_jpeg() -> bytes:
    """A 2016x1568 RGB JPEG q92, the file build_dataset writes (render.py's size and quality)."""
    img = Image.new("RGB", (2016, 1568), "white")
    draw = ImageDraw.Draw(img)
    for y in range(120, 1568, 260):
        draw.line([(x, y + (40 if x % 180 < 12 else 0)) for x in range(0, 2016, 6)], fill="black", width=3)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def vllm_reply(content: str, p_yes: dict[str, float], reasoning: str | None = None) -> dict:
    """A vLLM 0.32 chat completion under the forced route: the answer body only, logprobs for every generated token
    (final <|eot|> included) and the top alternatives at each yes/no word, as top_logprobs returns them."""
    tokens, line = [], ""
    for piece in re.findall(r" ?\w+| ?[^\w\s]|\s", content) + ["<|eot|>"]:
        name = line.strip().rstrip(":")
        if piece.strip() in ("yes", "no") and name in p_yes:
            p = p_yes[name]
            alts = [{"token": " yes", "logprob": math.log(p)}, {"token": " no", "logprob": math.log(1 - p)},
                    {"token": " Yes", "logprob": -9.0}, {"token": ":", "logprob": -11.0}]
            chosen = next(a["logprob"] for a in alts if a["token"] == piece)
        else:
            alts, chosen = [{"token": piece, "logprob": -0.02}, {"token": " the", "logprob": -6.0}], -0.02
        tokens.append({"token": piece, "logprob": chosen, "bytes": list(piece.encode()), "top_logprobs": alts})
        line = "" if piece == "\n" else line + piece
    return {"id": "chatcmpl-test", "object": "chat.completion", "model": "x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "reasoning": reasoning},
                         "logprobs": {"content": tokens}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4190, "completion_tokens": len(tokens), "total_tokens": 4190 + len(tokens)}}


class DemoSendsTheEvalRequest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        dest = tmp / "images" / "test" / "full" / "clean" / f"{RECORD.ecg_id}.jpg"
        dest.parent.mkdir(parents=True)
        cls.jpeg = ecg_jpeg()
        dest.write_bytes(cls.jpeg)
        row = build_dataset.build_row(RECORD, RenderJob(tmp / "rec", "clean", RECORD.ecg_id, dest, (2016, 1568)), True,
                                      measurements=MEASUREMENTS)
        cls.row = row
        rows = tmp / "test.jsonl"
        rows.write_text(json.dumps(row) + "\n")
        cls.answer = build_answer(RECORD, True, MEASUREMENTS)  # the trained reference answer, format (b)
        cls.reply = vllm_reply(cls.answer, P_YES)
        cls.eval_argv, cls.eval_bodies, cls.eval_preds = {}, {}, {}
        for key, name in EVAL_NAMES.items():
            out = tmp / f"run-{key}"
            calls = []

            def capture(module, *args, _calls=calls):
                _calls.append((module, list(args)))
                raise _Captured

            argv = ["run_eval", "--model", name, "--rows", str(rows), "--out", str(out), "--part", "all",
                    "--base-url", "http://eval.invalid/v1"]
            with mock.patch.object(run_eval, "_run", capture), mock.patch.object(sys, "argv", argv):
                try:
                    run_eval.main()  # stops at its first predict call: seed 0
                except _Captured:
                    pass
            module, predict_args = calls[0]
            assert module == "predict", calls
            cls.eval_argv[key] = predict_args
            bodies, lock = [], threading.Lock()

            def post(url, headers, body, _bodies=bodies, _lock=lock):
                with _lock:
                    _bodies.append(json.loads(json.dumps(body)))
                return json.loads(json.dumps(cls.reply))

            with mock.patch.object(predict, "_post", post), mock.patch.object(sys, "argv", ["predict", *predict_args]):
                predict.main()
            image_url = predict._image_part(cls.jpeg)["image_url"]["url"]
            image_bodies = [b for b in bodies if isinstance(b["messages"][0]["content"], list)
                            and b["messages"][0]["content"][0].get("image_url", {}).get("url") == image_url]
            assert len(image_bodies) == 1, f"{len(bodies)} bodies, {len(image_bodies)} for the image condition"
            cls.eval_bodies[key] = image_bodies[0]
            preds = predict.read_jsonl_tolerant(Path(predict_args[predict_args.index("--out") + 1]))
            cls.eval_preds[key] = next(p for p in preds if p["condition"] == "image")
        cls.cfg = core.DemoConfig(with_heart_rate=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def demo_body(self, key: str) -> dict:
        jpeg = core.prepare_upload(self.jpeg, self.cfg.upload_fit)
        return json.loads(json.dumps(core.request_body(key, jpeg, self.cfg)))

    def test_run_eval_defaults_are_what_the_demo_sends(self):
        a = self.eval_argv["ecg"]
        value = {flag: a[a.index(flag) + 1] for flag in ("--answer-route", "--reasoning-effort", "--max-tokens", "--seed")}
        self.assertEqual(value, {"--answer-route": core.EVAL_ANSWER_ROUTE, "--reasoning-effort": REASONING_EFFORT,
                                 "--max-tokens": str(core.EVAL_MAX_TOKENS), "--seed": str(core.EVAL_SEED)})

    def test_eval_rows_ask_the_demo_question_format_b(self):
        asked = json.loads(self.row["prompt"])[0]["content"][-1]["text"]
        self.assertEqual(asked, build_question(True, with_measurements=True))
        self.assertEqual(core.question(self.cfg), asked)
        self.assertIn("'Heart rate: <n> bpm'", asked)  # the heart rate is a measurement line, not a later line

    def test_demo_body_equals_the_eval_body_but_the_served_name(self):
        self.assertEqual(core.prepare_upload(self.jpeg, self.cfg.upload_fit), self.jpeg)  # same bytes reach both
        for key in EVAL_NAMES:
            with self.subTest(model=key):
                demo, ev = self.demo_body(key), self.eval_bodies[key]
                self.assertEqual(set(demo), set(ev))
                strip = lambda b: json.dumps({k: v for k, v in b.items() if k != "model"}, sort_keys=True)  # noqa: E731
                self.assertEqual(strip(demo), strip(ev))  # JSON text, so 0 and 0.0 would differ too
                self.assertEqual((demo["model"], ev["model"]), (core.MODELS[key], EVAL_NAMES[key]))
        ev = self.eval_bodies["ecg"]
        self.assertEqual(ev["chat_template_kwargs"], {"reasoning_effort": "low", "answer_route": "user"})
        self.assertNotIn("reasoning_effort", ev)  # effort is a template kwarg in the eval, not a top-level field
        self.assertNotIn("logprob_token_ids", ev)  # the eval scores P(yes) from top_logprobs, so the demo does too

    def test_demo_reads_the_reply_as_the_eval_does(self):
        for key in EVAL_NAMES:
            with self.subTest(model=key):
                demo, ev = core.model_read(key, self.reply, 0), self.eval_preds[key]
                self.assertEqual({n: s["answer"] for n, s in demo["statements"].items()}, ev["statements"])
                self.assertEqual(demo["heart_rate"], ev["heart_rate"])
                self.assertEqual(set(demo["boxed"]), set(ev["boxed"]))  # predict sorts by name, the demo by STATEMENTS
                self.assertEqual(demo["abstained"], ev["abstained"])
                self.assertTrue(demo["complete"])
                for n in STATEMENTS:
                    self.assertAlmostEqual(demo["statements"][n]["p_yes"], ev["statement_probs"][n], places=4)
                    self.assertAlmostEqual(ev["statement_probs"][n], P_YES[n], places=3)  # the fixture reached them
                lines = measurement_lines(RECORD.heart_rate, MEASUREMENTS)
                self.assertEqual(self.answer.splitlines()[:4], lines)
                self.assertEqual(demo["measurements"], {"heart_rate_bpm": 72.0, "p_waves": "absent",
                                                        "qrs_duration_ms": 128.0, "qrs_axis_deg": -42.0})

    def test_demo_reads_an_abstention_as_the_eval_does(self):
        # The trained abstention (report.build_abstain_answer), through predict.main with run_eval's flags and through
        # the demo: same abstained flag, no statement or rate, empty box; the page gets the line as the model wrote it.
        answer = build_abstain_answer("too_degraded")
        reply = vllm_reply(answer, {})
        args = list(self.eval_argv["ecg"])
        args[args.index("--out") + 1] = str(Path(self.tmp.name) / "abstain" / "preds.jsonl")
        with mock.patch.object(predict, "_post", lambda url, headers, body: json.loads(json.dumps(reply))), \
                mock.patch.object(sys, "argv", ["predict", *args]):
            predict.main()
        ev = next(p for p in predict.read_jsonl_tolerant(Path(args[args.index("--out") + 1])) if p["condition"] == "image")
        demo = core.model_read("ecg", reply, 0)
        self.assertTrue(ev["abstained"])  # the fixture reached the eval's abstention path
        self.assertEqual(demo["abstained"], ev["abstained"])
        self.assertEqual({n: s["answer"] for n, s in demo["statements"].items()}, ev["statements"])
        self.assertEqual((demo["heart_rate"], set(demo["boxed"])), (ev["heart_rate"], set(ev["boxed"])))
        self.assertEqual(demo["abstain_line"], answer.splitlines()[0])
        self.assertEqual(demo["measurements"], dict.fromkeys(demo["measurements"]))

    def test_a_reasoning_turn_under_the_forced_route_is_refused(self):
        # predict.main stops on it (the server's template ignored answer_route); the demo must not show it as a read.
        with self.assertRaises(RuntimeError):
            core.model_read("base", vllm_reply(self.answer, P_YES, reasoning="Let me look at lead II."), 0)

    def test_measurement_reader_reads_what_report_writes(self):
        for hr, m in ((48.4, {"p_found": 1.0, "qrs_ms": 88.0, "axis_deg": 0.0}),
                      (151.0, {"p_found": 0.0, "qrs_ms": 162.6, "axis_deg": -89.5}),
                      (60.0, {"p_found": 1.0, "qrs_ms": 100.0, "axis_deg": 105.0})):
            text = "\n".join(measurement_lines(hr, m) + ["SR: yes", "\\boxed{NORM}"])
            got = core.parse_measurements(text, core.parse_answer(text).heart_rate)
            self.assertEqual(got, {"heart_rate_bpm": float(round(hr)), "p_waves": "present" if m["p_found"] else "absent",
                                   "qrs_duration_ms": float(round(m["qrs_ms"])), "qrs_axis_deg": float(round(m["axis_deg"]))})
        self.assertEqual(core.parse_measurements("SR: yes\n\\boxed{NORM}", None),
                         {"heart_rate_bpm": None, "p_waves": None, "qrs_duration_ms": None, "qrs_axis_deg": None})
        bold = "- **P waves**: present\n- **QRS duration**: 92 ms\n- **QRS axis**: 15 deg"  # base-model markdown
        self.assertEqual(core.parse_measurements(bold, None)["qrs_axis_deg"], 15.0)


if __name__ == "__main__":
    unittest.main()
