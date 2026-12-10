"""A label-aware stub of a vLLM chat server, to prove that fresh items flow through predict.py and evaluate.py.

It knows the reference labels: it reads the items file, keys every row by the SHA-256 of its image bytes and answers
with a noisy copy of that row's labels. So the scores evaluate.py prints are known in advance (higher --skill gives a
higher AUROC), which is what makes this a test of the plumbing and not of a model. The response shape follows the
serving CONTRACT (supervision/agent-notes/r2-serving.md items 6-7): a ``to=self`` reasoning segment before the
``to=user`` answer, logprobs over every generated token (reasoning included), P(yes) in top_logprobs on each yes/no.

Knobs for the failure modes: --no-logprobs-every K drops logprobs from every K-th reply, --truncate-every M returns
every M-th reply cut inside the reasoning (empty content, draft lines with the opposite answers in the reasoning),
--require-no-system answers HTTP 400 if a request carries a system message (CONTRACT item 15).

Run: python -I stub_oracle.py --items items.jsonl --port 8021 [--skill 0.8] [--model ecg-lora]
Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATEMENTS = ("SR", "AFIB", "STACH", "SBRAD", "NORM", "MI", "STTC", "CD", "HYP")
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
_TOKEN = re.compile(r"<\|[a-z]+\|>|\s*[^\s<]+|\s+")


def unit(*parts) -> float:
    """A deterministic number in [0, 1) from ``parts``."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16**12


class Oracle:
    def __init__(self, args):
        self.args = args
        self.by_image = {}
        for line in open(args.items):
            if line.strip():
                row = json.loads(line)
                path = json.loads(row["prompt"])[0]["content"][0]["image"]  # relative paths: run from the items folder
                with open(path, "rb") as f:
                    self.by_image[hashlib.sha256(f.read()).hexdigest()] = row
        self.count = 0
        self.lock = threading.Lock()
        self.system_seen = 0

    def answer(self, row: dict | None, key: str, with_rate: bool) -> tuple[list[tuple[str, float]], float | None]:
        """(statement, P(yes)) per statement and a heart rate; no row (blank page, no image) = a 'normal' prior."""
        out = []
        for name in STATEMENTS:
            if row is None:
                p = 0.9 if name in ("SR", "NORM") else 0.1
            else:
                truth = name in set(row["rhythms"]) | set(row["superclasses"])
                noise = unit(self.args.seed, key, name)
                # skill s: positives centre at 0.5 + s/2, negatives at 0.5 - s/2, spread by noise
                p = min(max((0.5 + self.args.skill / 2 if truth else 0.5 - self.args.skill / 2) + (noise - 0.5) * 0.9, 0.01), 0.99)
            out.append((name, p))
        rate = None
        if with_rate:
            rate = 72.0 if row is None or row.get("heart_rate") is None else row["heart_rate"] + (unit(key, "hr") - 0.5) * 20
        return out, rate

    def reply(self, req: dict) -> tuple[int, dict]:
        msgs = req.get("messages", [])
        if any(m.get("role") == "system" for m in msgs):
            self.system_seen += 1
            if self.args.require_no_system:
                return 400, {"error": {"message": "system message on an ECG request (CONTRACT item 15)"}}
        if req.get("model") != self.args.model:
            return 404, {"error": {"message": f"model {req.get('model')} not served"}}
        user = msgs[-1]["content"]
        parts = user if isinstance(user, list) else [{"type": "text", "text": user}]
        text = " ".join(p.get("text", "") for p in parts if p.get("type") == "text")
        image = next((p for p in parts if p.get("type") == "image_url"), None)
        row, key = None, "no-image"
        if image is not None:
            data = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
            key = hashlib.sha256(data).hexdigest()
            row = self.by_image.get(key)
        with self.lock:
            self.count += 1
            n = self.count
        probs, rate = self.answer(row, key, "Heart rate" in text)
        lines = [f"{name}: {'yes' if p > 0.5 else 'no'}" for name, p in probs]
        if rate is not None:
            lines.append(f"Heart rate: {round(rate)} bpm")
        boxed = [name for name, p in probs if name in SUPERCLASSES and p > 0.5]
        lines.append("\\boxed{" + ", ".join(boxed) + "}")
        content = "\n".join(lines)
        draft = " ".join(f"{name}: {'no' if p > 0.5 else 'yes'}" for name, p in probs)  # opposite answers, as a decoy
        reasoning = f"Checking the rhythm strip and the twelve leads. Draft {draft}. Now the final answer."
        truncated = self.args.truncate_every and n % self.args.truncate_every == 0
        raw = f" to=self<|message|>{reasoning}<|eom|><|start|>assistant to=user<|message|>{content}<|eot|>"
        if (req.get("chat_template_kwargs") or {}).get("answer_route") == "user":  # forced route: no reasoning turn
            raw, reasoning = f" to=user<|message|>{content}<|eot|>", None
        if truncated:
            raw, content = f" to=self<|message|>{reasoning}", ""
        tokens = []
        pending = dict(probs)
        in_answer = False
        for tok in _TOKEN.findall(raw):
            entry = {"token": tok, "logprob": 0.0, "top_logprobs": []}
            if tok.strip() == "to=user":
                in_answer = True
            word = tok.strip().lower()
            if word in ("yes", "no") and tokens:
                prev = tokens[-1]["token"].strip().rstrip(":")
                if prev in pending:
                    p = pending[prev] if in_answer else 1 - pending[prev]
                    chosen = p if word == "yes" else 1 - p
                    entry["logprob"] = math.log(chosen)
                    entry["top_logprobs"] = [{"token": " yes", "logprob": math.log(p)}, {"token": " no", "logprob": math.log(1 - p)}]
                    if in_answer:
                        pending.pop(prev)
            tokens.append(entry)
        choice = {"index": 0, "message": {"role": "assistant", "content": content, "reasoning": reasoning},
                  "finish_reason": "length" if truncated else "stop"}
        if req.get("logprobs") and not (self.args.no_logprobs_every and n % self.args.no_logprobs_every == 0):
            choice["logprobs"] = {"content": tokens}
        return 200, {"id": f"stub-{n}", "object": "chat.completion", "model": self.args.model, "choices": [choice],
                     "usage": {"prompt_tokens": 4180, "completion_tokens": len(tokens), "matched_row": row is not None}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--port", type=int, default=8021)
    ap.add_argument("--model", default="ecg-lora")
    ap.add_argument("--skill", type=float, default=0.6, help="0 = labels ignored, 1 = perfectly separated")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-logprobs-every", type=int, default=0)
    ap.add_argument("--truncate-every", type=int, default=0)
    ap.add_argument("--require-no-system", action="store_true")
    args = ap.parse_args()
    oracle = Oracle(args)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code, obj = oracle.reply(body)
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"stub_oracle: {len(oracle.by_image)} images, model {args.model}, port {args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
