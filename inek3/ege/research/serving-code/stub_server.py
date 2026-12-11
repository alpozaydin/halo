"""A CPU stub of vLLM 0.32's OpenAI chat server serving Muse Glimmer, for testing clients without a GPU.

It mimics the RESPONSE SHAPE of `vllm serve ... --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer
--enable-auto-tool-choice --enable-lora`, not the model's judgement. What it copies from vLLM 0.32.0 source:
- the raw output text a Glimmer turn has after the prompt's "<|start|>assistant": " to=self<|message|>…<|eom|>
  <|start|>assistant to=user<|message|>…", the final <|eot|> kept in token ids/logprobs but not in the text
  (vllm/v1/engine/detokenizer.py:107);
- the reasoning/content split (regexes copied from vllm/reasoning/muse_glimmer_reasoning_parser.py, Apache-2.0);
- logprobs over EVERY generated token, reasoning included (chat_completion/serving.py:984-995), dropped when
  include_reasoning is false (serving.py:1003-1009);
- `logprob_token_ids` (exact ids scored at each step), `continue_final_message`, `seed`, finish_reason "length";
- reasoning effort resolution: top-level `reasoning_effort` > `chat_template_kwargs.reasoning_effort` >
  server `--default-chat-template-kwargs` > template default "high";
- HTTP 400 for Halo's training-row image part {"type": "image"} and for an unknown model name;
- the eval's route template (inek3/ecg/muse-glimmer-ecg-route.jinja): ``chat_template_kwargs.answer_route`` opens the
  answer channel in the prompt, so the output is the answer body alone, with no reasoning turn.

What is invented (do not read results as model behaviour): the yes/no answers and the measurement lines a format (b)
question asks for (a hash of the image bytes and the model name), the LoRA's abstention (an "Unreadable:" line and an
empty box, report.build_abstain_answer's shape, when the image is near uniform: a blank page, or a dark low-contrast
one), the reasoning text and its length per effort
(defaults below are rough medians from Alp's OpenRouter probe: low ~255 reasoning tokens, high ~1265;
exp/ecg-baseline/run1/results/*.jsonl), and the tool-call arguments.
The LoRA name answers at "low" with no reasoning, as the ECG rows train it (no reasoning_content in the rows).

Run:  python -I stub_server.py --port 8011 [--tokenizer path/to/tokenizer.json] [--lora-name ecg-lora]
Standard library only; uses `tokenizers` for exact Glimmer tokens and Pillow for image sizes when installed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import random
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_serving as gs  # noqa: E402

# ---- reasoning split, copied from vllm/reasoning/muse_glimmer_reasoning_parser.py (vLLM 0.32.0, Apache-2.0) ----
_HEADER_PAT = r"to=[^\s<]+<\|message\|>"
_COLLAPSE_RE = re.compile(r"<\|eom\|>(?:(?!to=self<\|message\|>).)*?to=self<\|message\|>", re.DOTALL)
_REASONING_RE = re.compile(r"to=self<\|message\|>(.*?)<\|eom\|>", re.DOTALL)
_CONTENT_RE = re.compile(r"to=user<\|message\|>(.*?)(?=<\|eot\|>|<\|eom\|>|$)", re.DOTALL)
_STRIP_REASONING_RE = re.compile(r"(?:<\|start\|>assistant\s*)?to=self<\|message\|>.*?<\|eom\|>", re.DOTALL)
_STRIP_OPEN_REASONING_RE = re.compile(
    r"(?:<\|start\|>assistant\s*)?to=self<\|message\|>(?:(?!<\|eom\|>)(?!" + _HEADER_PAT + r").)*(?=" + _HEADER_PAT + r"|$)",
    re.DOTALL)
_OPEN_REASONING_RE = re.compile(
    r"to=self<\|message\|>((?:(?!<\|eom\|>)(?!" + _HEADER_PAT + r").)*)(?=" + _HEADER_PAT + r"|$)", re.DOTALL)


def extract_reasoning(model_output: str) -> tuple[str | None, str | None]:
    collapsed = _COLLAPSE_RE.sub("\n", model_output)
    matches = _REASONING_RE.findall(collapsed)
    reasoning = "\n".join(matches) if matches else None
    open_match = _OPEN_REASONING_RE.search(model_output)
    if open_match and open_match.group(1):
        partial = open_match.group(1)
        reasoning = f"{reasoning}\n{partial}" if reasoning else partial
    remainder = _STRIP_REASONING_RE.sub("", model_output)
    remainder = _STRIP_OPEN_REASONING_RE.sub("", remainder)
    if "<atem:invoke" in remainder or "<atem:function_calls>" in remainder:
        return reasoning, (remainder or None)
    content_match = _CONTENT_RE.search(model_output)
    if content_match:
        content = content_match.group(1) or None
    elif "to=self<|message|>" in model_output:
        content = None
    else:
        content = model_output or None
        reasoning = None
    return reasoning, content


# ---- ATEM tool-call extraction (regexes from vllm/tool_parsers/muse_glimmer_tool_parser.py) ----
_INVOKE_RE = re.compile(r"(<atem:invoke\b.*?</atem:invoke>)", re.DOTALL)
_NAME_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"')
_PARAM_RE = re.compile(r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>', re.DOTALL)


def extract_tool_calls(text: str) -> list[dict]:
    calls = []
    for invoke in _INVOKE_RE.findall(text):
        name = _NAME_RE.search(invoke)
        if not name:
            continue
        args = {}
        for pm in _PARAM_RE.finditer(invoke):
            try:
                args[pm.group("key")] = json.loads(pm.group("value"))
            except (json.JSONDecodeError, ValueError):
                args[pm.group("key")] = pm.group("value")
        calls.append({"id": "chatcmpl-tool-" + uuid.uuid4().hex[:16], "type": "function",
                      "function": {"name": name.group(1), "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls


# ---- tokenisation ----
SPECIALS = list(gs.TOKEN_IDS)
_SPECIAL_SPLIT = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")


class Tok:
    """Glimmer's tokenizer when `tokenizers` and tokenizer.json are available, else a crude word splitter."""

    def __init__(self, path: str | None):
        self.hf = None
        if path:
            from tokenizers import Tokenizer

            self.hf = Tokenizer.from_file(path)

    def encode(self, text: str) -> list[tuple[int, str]]:
        out = []
        for piece in _SPECIAL_SPLIT.split(text):
            if not piece:
                continue
            if piece in gs.TOKEN_IDS:
                out.append((gs.TOKEN_IDS[piece], piece))
            elif self.hf:
                ids = self.hf.encode(piece, add_special_tokens=False).ids
                out += [(i, self.hf.decode([i], skip_special_tokens=False)) for i in ids]
            else:
                for w in re.findall(r" ?\w+| ?[^\w\s]|\s", piece):
                    out.append((int(hashlib.md5(w.encode()).hexdigest()[:5], 16), w))
        return out

    def id_text(self, tid: int) -> str:
        for k, v in gs.TOKEN_IDS.items():
            if v == tid:
                return k
        if self.hf:
            return self.hf.decode([tid], skip_special_tokens=False)
        inv = {v: k for k, v in {**gs.YES_IDS, **gs.NO_IDS}.items()}
        return inv.get(tid, f"<{tid}>")


class Stub:
    def __init__(self, args):
        self.tok = Tok(args.tokenizer)
        self.base = args.served_model_name
        self.loras = set(args.lora_name or [])
        self.default_kwargs = json.loads(args.default_chat_template_kwargs or "{}")
        self.reasoning_tokens = {"low": args.reasoning_low, "medium": args.reasoning_low * 2,
                                 "high": args.reasoning_high, "xhigh": args.reasoning_high * 2}
        self.max_model_len = args.max_model_len
        self.decoy_word = args.decoy_word

    # -- request handling --
    def chat(self, req: dict) -> tuple[int, dict]:
        model = req.get("model") or self.base
        if model != self.base and model not in self.loras:
            return 404, _error(f"The model `{model}` does not exist.", "NotFoundError", 404)
        images = []
        for m in req.get("messages", []):
            if isinstance(m.get("content"), list):
                for part in m["content"]:
                    if part.get("type") == "image":
                        return 400, _error("Unknown part type: image (send image_url)", "BadRequestError", 400)
                    if part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        images.append(base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else url.encode())
        if req.get("logprob_token_ids") and not req.get("logprobs"):
            return 400, _error("when using `logprob_token_ids`, `logprobs` must be set to true.", "BadRequestError", 400)
        effort = (req.get("reasoning_effort") or (req.get("chat_template_kwargs") or {}).get("reasoning_effort")
                  or self.default_kwargs.get("reasoning_effort") or "high")
        prompt_tokens = 60 + sum(len(json.dumps(m.get("content")))//4 for m in req["messages"]) + sum(map(_image_tokens, images))
        temperature = req.get("temperature", 1.0) or 0.0
        rng = random.Random(req.get("seed")) if req.get("seed") is not None else random.Random()
        max_tokens = req.get("max_completion_tokens") or req.get("max_tokens") or (self.max_model_len - prompt_tokens)
        text, yes_probs = self.generate(req, model, images, effort, temperature, rng)
        toks = self.tok.encode(text)
        finish = "stop"
        if len(toks) > max_tokens:
            toks, finish = toks[:max_tokens], "length"
        else:
            toks.append((gs.TOKEN_IDS["<|eot|>"], "<|eot|>"))  # EOS id kept in token_ids, not in text
        out_text = "".join(t for _, t in (toks[:-1] if finish == "stop" else toks))
        reasoning, content = extract_reasoning(out_text)
        tool_calls = extract_tool_calls(content or "") if (req.get("tools") and req.get("tool_choice", "auto") != "none") else []
        if tool_calls:
            content = None
        logprobs = self.logprobs(req, toks, yes_probs) if req.get("logprobs") else None
        if not req.get("include_reasoning", True):
            reasoning, logprobs = None, None
        n_reason = len(self.tok.encode(reasoning)) if reasoning else 0
        msg = {"role": "assistant", "content": content, "reasoning": reasoning, "tool_calls": tool_calls}
        return 200, {
            "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": msg, "logprobs": logprobs,
                         "finish_reason": "tool_calls" if tool_calls else finish, "stop_reason": None}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(toks),
                      "total_tokens": prompt_tokens + len(toks),
                      "completion_tokens_details": {"reasoning_tokens": n_reason}},
            "stub": {"reasoning_effort": effort, "n_images": len(images)},
        }

    def generate(self, req, model, images, effort, temperature, rng) -> tuple[str, list[float]]:
        msgs = req["messages"]
        user_text = " ".join(p.get("text", "") for m in msgs if m["role"] == "user"
                             for p in (m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}]))
        key = hashlib.sha256(b"".join(images) + model.encode() + user_text.encode()).digest()
        is_ecg = "12-lead ECG" in user_text
        p_yes = [((key[i] + 1) / 258) for i in range(len(gs.STATEMENTS))]  # invented, deterministic per image
        if req.get("continue_final_message"):  # prefill: continue the assistant message, no reasoning
            prefix = msgs[-1]["content"]
            name = prefix.strip().split("\n")[-1].rstrip(":").strip()
            i = gs.STATEMENTS.index(name) if name in gs.STATEMENTS else 0
            word = (rng.random() < p_yes[i]) if temperature > 0 else p_yes[i] >= 0.5
            return (" yes" if word else " no"), [p_yes[i]]
        lora_trained_path = model in self.loras and is_ecg and effort == "low"
        n_reason = 0 if lora_trained_path else self.reasoning_tokens.get(effort, self.reasoning_tokens["high"])
        if req.get("tools") and req.get("tool_choice", "auto") != "none":
            tool = req["tools"][0]["function"]
            props = (tool.get("parameters") or {}).get("properties", {})
            args = "".join(f'<atem:parameter name="{k}">{_dummy(v)}</atem:parameter>\n' for k, v in props.items())
            call = (f'<atem:function_calls>\n<atem:invoke name="{tool["name"]}">\n{args}</atem:invoke>\n</atem:function_calls>')
            head = f" to=self<|message|>{_filler(min(n_reason, 60))}<|eom|><|start|>assistant" if n_reason else ""
            return f"{head} to={tool['name']}<|message|>{call}", []
        cause = _abstain_cause(images[0]) if (is_ecg and model in self.loras and images) else None
        if cause:  # the LoRA's trained abstention (report.build_abstain_answer); the base was never taught it
            answer = f"{ABSTAIN_PREFIX} {ABSTAIN_REASONS[cause]}\n\\boxed{{}}"
        elif is_ecg:
            ans = []
            for i, n in enumerate(gs.STATEMENTS):
                yes = (rng.random() < p_yes[i]) if temperature > 0 else p_yes[i] >= 0.5
                ans.append(f"{n}: {'yes' if yes else 'no'}")
            sup = [n for i, n in enumerate(gs.STATEMENTS) if i >= 4 and ans[i].endswith("yes")] or ["NORM"]
            if "First give the measurements" in user_text:  # answer format (b), report.measurement_lines (invented)
                ans = [f"Heart rate: {50 + key[9] % 70} bpm", f"P waves: {'present' if key[10] % 4 else 'absent'}",
                       f"QRS duration: {80 + key[11] % 70} ms", f"QRS axis: {key[12] % 150 - 40} deg"] + ans
            answer = "\n".join(ans) + "\n\\boxed{" + ", ".join(sup) + "}"
        else:
            answer = "This is a stub answer."
        if (req.get("chat_template_kwargs") or {}).get("answer_route"):
            # inek3/ecg/muse-glimmer-ecg-route.jinja: the prompt already ends "<|start|>assistant to=<route><|message|>",
            # so the model writes the answer body straight away: no reasoning turn and no header in the output.
            return answer, p_yes
        if n_reason:
            # Reasoning carries decoy answer lines so clients that read the wrong span fail visibly.
            w = self.decoy_word
            decoy = f"Draft:\nSR: {w}\nAFIB: {w}\nNORM: {w}\n"
            return f" to=self<|message|>{decoy}{_filler(n_reason)}<|eom|><|start|>assistant to=user<|message|>{answer}", p_yes
        return f" to=user<|message|>{answer}", p_yes

    def logprobs(self, req, toks, yes_probs) -> dict:
        ids = req.get("logprob_token_ids")
        k = int(req.get("top_logprobs") or 0)
        text = "".join(t for _, t in toks)
        # positions of the yes/no word after "NAME:" (answer channel only), mapped to that statement's p_yes
        yn = {}
        ans = text.rfind("to=user<|message|>")
        off = 0
        for idx, (_, t) in enumerate(toks):
            if t.strip().lower() in ("yes", "no") and (ans < 0 or off > ans or req.get("continue_final_message")):
                line = text[:off].split("\n")[-1].strip().rstrip(":").split("<|message|>")[-1]
                if req.get("continue_final_message"):
                    yn[idx] = yes_probs[0]
                elif line in gs.STATEMENTS:
                    yn[idx] = yes_probs[gs.STATEMENTS.index(line)]
            off += len(t)
        content = []
        for idx, (tid, t) in enumerate(toks):
            if idx in yn:
                p = yn[idx]
                dist = {gs.YES_IDS[" yes"]: 0.97 * p, gs.NO_IDS[" no"]: 0.97 * (1 - p), gs.YES_IDS["yes"]: 0.01 * p,
                        gs.NO_IDS["no"]: 0.01 * (1 - p), gs.YES_IDS[" Yes"]: 0.005, 220: 0.005, 34: 0.005}
            else:
                dist = {tid: 0.9, 13: 0.04, 11: 0.03, 220: 0.02, 323: 0.01}
            dist.setdefault(tid, 0.5)
            lp = {i: math.log(max(v, 1e-12)) for i, v in dist.items()}
            if ids:
                alts = [i for i in ids] + ([tid] if tid not in ids else [])
            else:
                alts = sorted(lp, key=lambda i: -lp[i])[:k] if k else []
            content.append({"token": t, "logprob": lp[tid], "bytes": list(t.encode()),
                            "top_logprobs": [{"token": self.tok.id_text(i), "logprob": lp.get(i, -30.0),
                                              "bytes": list(self.tok.id_text(i).encode())} for i in alts]})
        return {"content": content}


# report.ABSTAIN_PREFIX / ABSTAIN_REASONS (inek3/ecg/report.py), copied because the stub runs without the team package;
# the demo's test_demo_backend.py checks the copy against report.py.
ABSTAIN_PREFIX = "Unreadable:"
ABSTAIN_REASONS = {"no_ecg": "no 12-lead ECG is visible in this image.",
                   "too_degraded": "the ECG in this image is too blurred, small or dark to read."}


def _abstain_cause(data: bytes) -> str | None:
    """Invented rule for when the stub's LoRA abstains: grey range of a 504x392 copy under 24 (a blank page) gives
    no_ecg; under 64 with a mean below 100 (dark and flat, like the gallery's hard image) gives too_degraded.
    Every gallery ECG render spans 159 or more."""
    try:
        from PIL import Image, ImageStat

        img = Image.open(io.BytesIO(data)).convert("L").resize((504, 392), Image.BILINEAR)
    except Exception:
        return None
    lo, hi = img.getextrema()
    if hi - lo < 24:
        return "no_ecg"
    if hi - lo < 64 and ImageStat.Stat(img).mean[0] < 100:
        return "too_degraded"
    return None


def _image_tokens(data: bytes) -> int:
    try:
        from PIL import Image

        w, h = Image.open(io.BytesIO(data)).size
        return gs.image_prompt_tokens(w, h)
    except Exception:
        return gs.MAX_IMAGE_TOKENS + 2


def _filler(n_tokens: int) -> str:
    words = ("The rhythm strip in lead II shows regular narrow complexes with a rate near seventy and visible P waves "
             "before each QRS so the axis and intervals look ").split()
    return " ".join(words[i % len(words)] for i in range(max(n_tokens, 0)))


def _dummy(schema: dict) -> str:
    t = schema.get("type")
    return {"integer": "3", "number": "2.5", "boolean": "true", "array": "[1, 2]", "object": '{"k": "v"}'}.get(t, "Paris")


def _error(message: str, typ: str, code: int) -> dict:
    return {"error": {"message": message, "type": typ, "param": None, "code": code}}


def make_handler(stub: Stub):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {})
            if self.path == "/v1/models":
                names = [stub.base, *sorted(stub.loras)]
                return self._send(200, {"object": "list", "data": [
                    {"id": n, "object": "model", "owned_by": "vllm", "root": gs.MODEL_ID if n == stub.base else n,
                     "parent": None if n == stub.base else stub.base, "max_model_len": stub.max_model_len} for n in names]})
            self._send(404, _error("Not Found", "NotFoundError", 404))

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._send(404, _error("Not Found", "NotFoundError", 404))
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if req.get("stream"):
                return self._send(400, _error("the stub does not stream", "BadRequestError", 400))
            code, obj = stub.chat(req)
            self._send(code, obj)

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--served-model-name", default=gs.BASE_NAME)
    ap.add_argument("--lora-name", action="append", help=f"LoRA names to accept (e.g. {gs.LORA_NAME}); repeatable")
    ap.add_argument("--tokenizer", help="Glimmer tokenizer.json for exact tokens")
    ap.add_argument("--default-chat-template-kwargs", help='e.g. {"reasoning_effort": "low"}')
    ap.add_argument("--reasoning-low", type=int, default=255, help="invented reasoning length at low (tokens)")
    ap.add_argument("--reasoning-high", type=int, default=1265, help="invented reasoning length at high (tokens)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--decoy-word", default="maybe", help="word on the draft answer lines inside the reasoning")
    args = ap.parse_args(argv)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(Stub(args)))
    print(f"stub vLLM/Glimmer on http://{args.host}:{args.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
