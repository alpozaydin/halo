"""End-to-end checks without a GPU: the team's unmodified predict.py and our glimmer_serving module against stub_server.

Run (from anywhere):
  python -I research/deep/r2-serving/tests/test_e2e_stub.py --tokenizer <tokenizer.json> --halo <team-repos/halo-private>
It starts the stub on a free port, writes a 3-row split like build_dataset.py, runs predict.py as a subprocess with
PYTHONPATH=<halo> (read-only use of the team repo), and asserts on the results. Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import glimmer_serving as gs  # noqa: E402
import stub_server  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_stub(tokenizer: str | None, extra: list[str] = ()) -> str:
    port = free_port()
    argv = ["--port", str(port), "--lora-name", gs.LORA_NAME, *extra] + (["--tokenizer", tokenizer] if tokenizer else [])
    t = threading.Thread(target=stub_server.main, args=(argv,), daemon=True)
    t.start()
    import requests

    for _ in range(100):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return f"http://127.0.0.1:{port}/v1"
        except Exception:
            time.sleep(0.05)
    raise RuntimeError("stub did not start")


def write_split(tmp: Path) -> Path:
    from PIL import Image, ImageDraw

    rows = []
    for k, ecg_id in enumerate((101, 202, 303)):
        img = Image.new("RGB", (2200, 1700), "white")  # an ecg-image-kit page size; prepare_image takes it to 2016x1568
        d = ImageDraw.Draw(img)
        for x in range(0, 2200, 40):
            d.line([(x, 0), (x, 1700)], fill=(255, 200, 200))
        d.line([(0, 850), (2200, 850 + 30 * k)], fill="black", width=3)
        path = tmp / f"{ecg_id}.jpg"
        path.write_bytes(gs.prepare_image(img))
        conv = [{"role": "user", "content": [{"type": "image", "image": str(path)}, {"type": "text", "text": gs.ecg_question()}]},
                {"role": "assistant", "content": "SR: yes"}]
        rows.append({"prompt": json.dumps(conv), "reasoning_effort": "low", "ecg_id": ecg_id, "patient_id": k,
                     "variant": "clean"})
    split = tmp / "val.jsonl"
    split.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return split


def run_predict(halo: Path, split: Path, out: Path, url: str, model: str, max_tokens: int, conditions="image") -> list[dict]:
    env = {**os.environ, "PYTHONPATH": str(halo)}
    cmd = [sys.executable, "-m", "inek3.ecg.predict", "--rows", str(split), "--out", str(out), "--base-url", url,
           "--model", model, "--conditions", conditions, "--max-tokens", str(max_tokens), "--workers", "2"]
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    return [json.loads(line) for line in out.read_text().splitlines()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer")
    ap.add_argument("--halo", type=Path, required=True)
    a = ap.parse_args()
    import requests

    url = start_stub(a.tokenizer)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        split = write_split(tmp)

        # 1. Image size contract
        w, h, n = gs.glimmer_grid(2200, 1700)
        check("kit page 2200x1700 -> processor grid 2016x1568, 4032 tokens", (w, h, n) == (2016, 1568, 4032), f"{w}x{h} {n}")
        check("2016x1568 is a no-op grid", gs.glimmer_grid(2016, 1568) == (2016, 1568, 4032))
        check("1120x868 -> 1240 tokens", gs.glimmer_grid(1120, 868)[2] == 1240)
        check("1680x784 -> 1680 tokens", gs.glimmer_grid(1680, 784)[2] == 1680)
        check("small images are scaled UP (300x200 -> 308x196)", gs.glimmer_grid(300, 200)[:2] == (308, 196), str(gs.glimmer_grid(300, 200)))

        # 2. predict.py, LoRA name at low: no reasoning, max_tokens 400 is enough
        rows = run_predict(a.halo, split, tmp / "lora.jsonl", url, gs.LORA_NAME, 400)
        ok = all(all(v is not None for v in r["statement_probs"].values()) and r["boxed"] is not None for r in rows)
        check("predict.py vs LoRA (no reasoning): all 9 probs + boxed parsed", ok)

        # 3. predict.py, base at low with reasoning (decoy lines inside): anchoring on content must skip reasoning
        rows = run_predict(a.halo, split, tmp / "base1536.jsonl", url, gs.BASE_NAME, 1536)
        ok = all(all(v is not None for v in r["statement_probs"].values()) for r in rows)
        check("predict.py vs base+reasoning at max_tokens 1536: probs read from the answer, not the reasoning", ok)
        # compare against the stub's invented p_yes for statement SR: a probability read from the decoy line would be None
        # Reasoning at the probe's p90 (379 tokens, clean_full-low) + decoy + 9-line answer > 400 tokens.
        url_p90 = start_stub(a.tokenizer, ["--reasoning-low", "379"])
        rows_trunc = run_predict(a.halo, split, tmp / "base400.jsonl", url_p90, gs.BASE_NAME, 400)
        trunc = [r for r in rows_trunc if (r.get("usage") or {}).get("completion_tokens") == 400]
        check("fixture reached truncation: every row hit max_tokens=400", len(trunc) == len(rows_trunc) == 3,
              f"{len(trunc)}/{len(rows_trunc)}")
        check("truncated rows lose the answer (boxed None, all probs None) and predict.py records no finish_reason",
              all(r["boxed"] is None and all(v is None for v in r["statement_probs"].values()) for r in trunc)
              and "finish_reason" not in rows_trunc[0])
        rows_ok = run_predict(a.halo, split, tmp / "base1536p90.jsonl", url_p90, gs.BASE_NAME, gs.ECG_MAX_TOKENS)
        check("same p90 reasoning at max_tokens 1536: complete answers",
              all(r["boxed"] is not None for r in rows_ok))

        # 3b. truncation INSIDE the reasoning, with draft lines "SR: yes" in it (advisor item 9)
        url_dec = start_stub(a.tokenizer, ["--reasoning-low", "379", "--decoy-word", "yes"])
        rows_dec = run_predict(a.halo, split, tmp / "base_decoy.jsonl", url_dec, gs.BASE_NAME, 120)
        reached = all(r["content"] == "" and (r.get("usage") or {}).get("completion_tokens") == 120 for r in rows_dec)
        check("fixture reached: generation stopped inside the reasoning (content empty)", reached)
        leaked = [r for r in rows_dec if r["statement_probs"]["SR"] is not None and r["statements"]["SR"] is None]
        check("predict.py then reads P(SR) from the reasoning's draft line (prob set, decision None)",
              len(leaked) == len(rows_dec), json.dumps(rows_dec[0]["statement_probs"]))

        # 4. predict.py bug class: no reasoning parser -> content includes reasoning; rfind fails -> start at 0.
        sys.path.insert(0, str(a.halo))
        from inek3.ecg.predict import resolve_statement_probs  # noqa: E402

        body = gs.ecg_request(gs.BASE_NAME, (tmp / "101.jpg").read_bytes())
        body.pop("logprob_token_ids")
        body["top_logprobs"] = 5
        rep = requests.post(url + "/chat/completions", json=body, timeout=30).json()
        r = gs.parse_reply(rep)
        p_alp = resolve_statement_probs(r.tokens, r.content)
        p_ours = gs.statement_probs(r.tokens, r.content)
        check("with the reasoning parser on, predict.py and glimmer_serving read the same P(yes)",
              all((p_alp[k] is None and p_ours[k] is None) or abs(p_alp[k] - p_ours[k]) < 1e-9 for k in gs.STATEMENTS))
        wrong_content = r.reasoning + r.content  # what content would hold if the server ran without the parser
        p_bad = resolve_statement_probs(r.tokens, "x" + wrong_content)
        check("if content cannot be found in the token text, predict.py falls back to offset 0 and reads the "
              "reasoning's decoy lines (SR/AFIB/NORM -> None)", p_bad["SR"] is None and p_bad["NORM"] is None,
              json.dumps({k: p_bad[k] for k in ("SR", "AFIB", "NORM", "MI")}))
        check("glimmer_serving anchors on the last to=user header instead", all(v is not None for v in gs.statement_probs(r.tokens, "x").values()))

        # 5. logprob_token_ids: exact P(yes), both yes and no always present
        body = gs.ecg_request(gs.BASE_NAME, (tmp / "101.jpg").read_bytes())
        rep = requests.post(url + "/chat/completions", json=body, timeout=30).json()
        r = gs.parse_reply(rep)
        probs = gs.statement_probs(r.tokens, r.content)
        check("logprob_token_ids request parses all 9 probabilities", all(v is not None for v in probs.values()))
        check("reasoning field populated and logprobs include reasoning tokens",
              bool(r.reasoning) and len(r.tokens) > rep["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0)

        # 6. teacher-forced probe request (continue_final_message, max_tokens 1)
        try:
            gs.statement_probe_request(gs.LORA_NAME, b"", "NORM")
            check("probe refuses a prefix that skips earlier statements", False)
        except ValueError:
            check("probe refuses a prefix that skips earlier statements", True)
        earlier = {"SR": True, "AFIB": False, "STACH": False, "SBRAD": False}
        body = gs.statement_probe_request(gs.LORA_NAME, (tmp / "101.jpg").read_bytes(), "NORM", earlier)
        check("probe body prefills the answer channel",
              body["messages"][-1] == {"role": "assistant", "content": "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM:"}
              and body["continue_final_message"] and body["add_generation_prompt"] is False)
        rep = requests.post(url + "/chat/completions", json=body, timeout=30).json()
        p = gs.probe_prob(rep)
        check("probe returns one token and a probability", p is not None and len(gs.parse_reply(rep).tokens) <= 2, f"p={p}")

        # 6b. yes_no_prob (S1, review 02): sampled token outside top list, duplicates, missing logprob
        ln = math.log
        e = {"token": " no", "logprob": ln(0.3), "top_logprobs": [{"token": " yes", "logprob": ln(0.6)}]}
        check("yes_no_prob counts the sampled token when the top list lacks it", abs(gs.yes_no_prob(e) - 0.6 / 0.9) < 1e-9)
        e = {"token": " yes", "logprob": ln(0.6), "top_logprobs": [{"token": " yes", "logprob": ln(0.6)},
                                                                     {"token": " no", "logprob": ln(0.2)}]}
        check("yes_no_prob counts a token present in both lists once", abs(gs.yes_no_prob(e) - 0.75) < 1e-9)
        e = {"token": " yes", "logprob": ln(0.5), "top_logprobs": [{"token": " no", "logprob": None},
                                                                     {"token": "no", "logprob": ln(0.25)}]}
        check("yes_no_prob skips alternatives without a logprob", abs(gs.yes_no_prob(e) - 0.5 / 0.75) < 1e-9)
        check("probe_prob uses the same rule", gs.probe_prob({"choices": [{"message": {}, "logprobs": {"content": [
            {"token": " no", "logprob": ln(0.3), "top_logprobs": [{"token": " yes", "logprob": ln(0.6)}]}]}}]})
              == gs.yes_no_prob({"token": " no", "logprob": ln(0.3), "top_logprobs": [{"token": " yes", "logprob": ln(0.6)}]}))

        # 6c. portable logprobs mode (S3a, review 02)
        b = gs.ecg_request(gs.BASE_NAME, None, logprobs="top", openrouter=True)
        check("logprobs='top' sends top_logprobs 20 and no vLLM-only field; openrouter sends reasoning object",
              b.get("top_logprobs") == 20 and "logprob_token_ids" not in b and b.get("reasoning") == {"effort": "low"}
              and "reasoning_effort" not in b)
        rep = requests.post(url + "/chat/completions", json=gs.ecg_request(gs.BASE_NAME, (tmp / "101.jpg").read_bytes(), logprobs="top"), timeout=30).json()
        r = gs.parse_reply(rep)
        check("logprobs='top' still yields 9 probabilities", all(v is not None for v in gs.statement_probs(r.tokens, r.content).values()))

        # 6d. v1 bool signature still works; EXIF rotation applied; training JPEG passes through byte for byte
        check("ecg_request(logprobs=True) == 'ids', False == none",
              "logprob_token_ids" in gs.ecg_request("m", None, logprobs=True)
              and "logprobs" not in gs.ecg_request("m", None, logprobs=False))
        raw = (tmp / "101.jpg").read_bytes()
        check("prepare_image passes a 2016x1568 JPEG through unchanged", gs.prepare_image(tmp / "101.jpg") == raw)
        from PIL import Image as _I
        import io as _io
        portrait = _I.new("RGB", (1700, 2200), "black")
        ex = portrait.getexif(); ex[0x0112] = 6  # "rotate 90 CW to display": stored portrait, shown landscape
        buf = _io.BytesIO(); portrait.save(buf, "JPEG", exif=ex.tobytes())
        out = _I.open(_io.BytesIO(gs.prepare_image(buf.getvalue(), fit="pad")))
        # Transposed -> a 2200x1700 black page fills the width (left edge dark); untransposed it would be padded
        # left and right with white (left edge white).
        check("EXIF-rotated phone photo is transposed before resize", out.size == gs.TRAIN_IMAGE_SIZE
              and sum(out.getpixel((5, 784))) < 60, str(out.getpixel((5, 784))))
        ecg_body = gs.ecg_request(gs.LORA_NAME, raw)
        check("ECG requests carry no system message", all(m["role"] != "system" for m in ecg_body["messages"]))

        # 7. reasoning effort default and precedence
        def effort(**kw):
            b = {"model": gs.BASE_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5000, **kw}
            return requests.post(url + "/chat/completions", json=b, timeout=30).json()["stub"]["reasoning_effort"]
        check("no effort sent -> high (template default)", effort() == "high")
        check("chat_template_kwargs effort honoured", effort(chat_template_kwargs={"reasoning_effort": "low"}) == "low")
        check("top-level effort wins over chat_template_kwargs",
              effort(reasoning_effort="medium", chat_template_kwargs={"reasoning_effort": "low"}) == "medium")

        # 8. tool call
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                 "required": ["city"]}}}]
        body = gs.tool_request(gs.BASE_NAME, [{"role": "user", "content": "Weather in Paris?"}], tools, reasoning_effort="low")
        rep = requests.post(url + "/chat/completions", json=body, timeout=30).json()
        r = gs.parse_reply(rep)
        check("tool call parsed into OpenAI tool_calls with JSON args",
              r.tool_calls == [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}] and rep["choices"][0]["finish_reason"] == "tool_calls",
              json.dumps(r.tool_calls))

        # 9. errors that the real server also returns
        conv = json.loads(json.loads(split.read_text().splitlines()[0])["prompt"])
        st = requests.post(url + "/chat/completions", json={"model": gs.BASE_NAME, "messages": conv[:1]}, timeout=30).status_code
        check("Halo training-row image part -> HTTP 400", st == 400)
        st = requests.post(url + "/chat/completions", json={"model": "nope", "messages": [{"role": "user", "content": "x"}]}, timeout=30).status_code
        check("unknown model name -> HTTP 404", st == 404)

        # 10. serve command sanity
        argv = gs.serve_argv("/repo", "/vol/ckpt/checkpoint-50")
        check("serve argv has parsers, template, LoRA rank 64, revision",
              all(x in argv for x in ("--reasoning-parser", "--tool-call-parser", "--enable-auto-tool-choice", "--chat-template",
                                      "--max-lora-rank", "64", gs.MODEL_REVISION)))

    failed = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
