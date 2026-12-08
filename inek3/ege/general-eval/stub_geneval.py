"""Benchmark-aware CPU stub of vLLM 0.32 serving Glimmer + ecg-lora, for running geneval end to end at real sizes.

Thin wrapper over r2-serving's stub (research/deep/r2-serving/stub_server.py): the HTTP layer, the response shape,
the reasoning split (regexes copied from vLLM's muse_glimmer reasoning parser), the ATEM tool-call extraction and the
effort resolution are theirs. This file only replaces *what the model says* for general-benchmark requests:

- right or wrong on purpose, from an oracle file written by `python -m geneval.oracle` (keyed by the request's
  messages), with an item difficulty and a per-(model, effort, category) logit shift, so an injected LoRA drop must
  come out of geneval.compare / geneval.decision at the far end;
- reasoning length per (bench, effort) drawn around a target (round-1 estimates, research/06-general-eval.md §6) -
  INVENTED, so completion tokens measure only our assumptions;
- prompt tokens EXACT for text: the request is rendered with Halo's Glimmer template (as vLLM's HF renderer would:
  image_url parts -> {"type": "image"}, --chat-template-content-format openai) and tokenized with Glimmer's
  tokenizer.json; each image adds the processor's patch count + 2 (glimmer_serving.image_prompt_tokens).

Run (venv-r2-serving has tokenizers + jinja2 + pillow):
  python -I stub_geneval.py --port 8011 --oracle oracle.jsonl --tokenizer tokenizer.json --halo <halo repo> \
      --lora-name ecg-lora --lora-shift '{"low": {"math": -0.5}}'
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import random
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from geneval._paths import serving_dir  # noqa: E402
sys.path.insert(0, str(serving_dir(HERE)))  # r3: any copy depth
import glimmer_serving as gs  # noqa: E402
import stub_server  # noqa: E402

# Target reasoning tokens at "high" (round-1 per-request estimates minus a short answer); low = 25% of high,
# medium = 50%, xhigh = 200%. INVENTED for the stub; the 20-item GPU probe replaces them.
REASONING_HIGH = {"ifeval": 1200, "ifbench": 1700, "mmlu_pro": 2700, "mmlu": 1500, "gpqa_diamond": 7500,
                  "gsm8k": 1000, "math500": 3700, "aime2026": 19000, "bfcl": 600, "mmmu_pro": 3700,
                  "mmmu_val": 2500, "chartqa": 800, "docvqa": 600, "global_mmlu_tr": 1500}
EFFORT_SCALE = {"low": 0.25, "medium": 0.5, "high": 1.0, "xhigh": 2.0}
BASE_ACC = {"instruction": 0.85, "knowledge": 0.78, "math": 0.90, "tool": 0.80, "vision": 0.70, "multilingual": 0.7}


def _u(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def _logit(p):
    return math.log(p / (1 - p))


class FastTok(stub_server.Tok):
    """Same tokens as r2-serving's Tok, but token strings come from offsets (one encode call, no per-id decode)."""

    def encode(self, text):
        if not self.hf:
            return super().encode(text)
        out = []
        for piece in stub_server._SPECIAL_SPLIT.split(text):
            if not piece:
                continue
            if piece in gs.TOKEN_IDS:
                out.append((gs.TOKEN_IDS[piece], piece))
                continue
            enc = self.hf.encode(piece, add_special_tokens=False)
            out += [(i, piece[a:b]) for i, (a, b) in zip(enc.ids, enc.offsets)]
        return out

    def count(self, text: str) -> int:
        n = 0
        for piece in stub_server._SPECIAL_SPLIT.split(text):
            if piece:
                n += 1 if piece in gs.TOKEN_IDS else len(self.hf.encode(piece, add_special_tokens=False).ids)
        return n


class Renderer:
    """Halo's Glimmer template rendered the way transformers' apply_chat_template does (sandboxed jinja2,
    trim_blocks/lstrip_blocks, tojson without HTML escaping, raise_exception)."""

    def __init__(self, template_path: str):
        from jinja2.ext import loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(msg):
            raise ValueError(msg)

        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.t = env.from_string(Path(template_path).read_text())

    def render(self, req: dict) -> str:
        msgs = []
        for m in req["messages"]:
            m = dict(m)
            if isinstance(m.get("content"), list):
                m["content"] = [{"type": "image"} if p.get("type") == "image_url" else p for p in m["content"]]
            for tc in m.get("tool_calls") or []:
                if isinstance(tc["function"].get("arguments"), str):
                    tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
            msgs.append(m)
        kw = dict(req.get("chat_template_kwargs") or {})
        if req.get("reasoning_effort"):
            kw["reasoning_effort"] = req["reasoning_effort"]
        return self.t.render(messages=msgs, tools=req.get("tools"), add_generation_prompt=True,
                             bos_token="<|begin_of_text|>", **kw)


class GenevalStub(stub_server.Stub):
    def __init__(self, args):
        super().__init__(args)
        self.tok = FastTok(args.tokenizer)
        self.renderer = Renderer(args.template) if args.template else None
        self.oracle = {}
        with open(args.oracle) as f:
            for line in f:
                r = json.loads(line)
                self.oracle[r["key"]] = r
        self.shift = json.loads(args.lora_shift or "{}")  # {effort: {category: logit shift}} for LoRA names
        self._filler_cache: dict[int, str] = {}
        self.unknown = 0

    # -- exact prompt tokens --
    def prompt_tokens(self, req, images) -> int:
        if not (self.renderer and self.tok.hf):
            return None
        text = self.renderer.render(req)
        n_patch_placeholders = text.count("<|patch|>")
        return self.tok.count(text) - n_patch_placeholders + sum(stub_server._image_tokens(b) for b in images)

    def chat(self, req):
        images = []
        for m in req.get("messages", []):
            for p in (m["content"] if isinstance(m.get("content"), list) else []):
                if p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:"):
                    images.append(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))
        if not (req.get("max_tokens") or req.get("max_completion_tokens")) and self.renderer and self.tok.hf:
            # vLLM's cap for a request with no max_tokens is max_model_len - prompt; r2-serving's stub estimates the
            # prompt from the JSON length, which counts base64 image text and leaves nothing for multi-image rows.
            req = {**req, "max_tokens": max(1, self.max_model_len - self.prompt_tokens(req, images))}
        code, obj = super().chat(req)
        if code == 200:
            pt = self.prompt_tokens(req, images)
            if pt is not None:
                u = obj["usage"]
                u["prompt_tokens"], u["total_tokens"] = pt, pt + u["completion_tokens"]
        return code, obj

    def _filler(self, n: int) -> str:
        n = max(50, int(round(n / 50.0)) * 50)  # quantised so the tokenisation is cached
        if n not in self._filler_cache:
            self._filler_cache[n] = stub_server._filler(n)
        return self._filler_cache[n]

    def generate(self, req, model, images, effort, temperature, rng):
        key = hashlib.sha256(json.dumps(req["messages"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        o = self.oracle.get(key)
        if o is None:  # ECG or unknown request: r2-serving's behaviour
            self.unknown += 1
            return super().generate(req, model, images, effort, temperature, rng)
        bench, cat, kind, spec = o["bench"], o["category"], o["kind"], o["spec"]
        seed = req.get("seed")
        # correctness: item difficulty (same for every model) + model/effort shift + per-request draw
        item_eff = 2.0 * (_u("item", key) - 0.5) * 3.0  # uniform in [-3, 3] logits: mostly-easy / mostly-hard items
        shift = self.shift.get(effort, {}).get(cat, 0.0) if model in self.loras else 0.0
        if effort == "low":
            shift -= 0.3  # both models a bit weaker at low (invented)
        p = 1 / (1 + math.exp(-(_logit(BASE_ACC[cat]) + item_eff + shift)))
        right = _u("draw", model, key, seed, effort) < p
        n_reason = int(REASONING_HIGH.get(bench, 1000) * EFFORT_SCALE.get(effort, 1.0)
                       * (0.5 + _u("len", model, key, seed, effort)))
        head = f" to=self<|message|>{self._filler(n_reason)}<|eom|><|start|>assistant"
        if kind == "bfcl":
            if spec["relevant"] and right:
                segs = []
                for c in spec["calls"]:
                    params = "".join(f'<atem:parameter name="{k}">{_atem_value(v)}</atem:parameter>\n'
                                     for k, v in c["arguments"].items())
                    segs.append(f' to={c["name"]}<|message|><atem:function_calls>\n<atem:invoke name="{c["name"]}">\n'
                                f'{params}</atem:invoke>\n</atem:function_calls>')
                return head + "<|eom|><|start|>assistant".join(segs), []
            if not spec["relevant"] and not right and spec.get("decoy"):
                d = spec["decoy"]
                return (head + f' to={d}<|message|><atem:function_calls>\n<atem:invoke name="{d}">\n'
                        '</atem:invoke>\n</atem:function_calls>'), []
            return head + " to=user<|message|>None of the available functions fits this request.", []
        if kind == "mcq":
            letters = "ABCDEFGHIJ"[: spec["n"]]
            ans = spec["gold"] if right else letters[(letters.index(spec["gold"]) + 1) % len(letters)]
            body = f"Weighing the options, the best one is {ans}.\n{spec['word']}: {ans}"
        elif kind == "boxed":
            body = f"So the answer is \\boxed{{{spec['gold'] if right else '-9999'}}}."
        elif kind == "short":
            body = f"Answer: {spec['gold'] if right else 'zzz-wrong'}"
        else:  # ifeval: a canned text the official checkers pass (oracle), else a generic one; wrong = empty answer
            body = (spec.get("pass") or "Here is my response.") if right else ""
        return head + f" to=user<|message|>{body}", []


def _atem_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


class _Args(argparse.Namespace):
    """Options r2-serving's stub may add later read as None here instead of failing."""

    def __getattr__(self, name):
        return None


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024  # read in server_activate(); geneval keeps up to 256 connections open


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--served-model-name", default=gs.BASE_NAME)
    ap.add_argument("--lora-name", action="append")
    ap.add_argument("--tokenizer")
    ap.add_argument("--halo", help="Halo repo root (for the Glimmer template)")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--lora-shift", default="{}", help='{"low": {"math": -0.5}} logit shifts for LoRA names')
    ap.add_argument("--default-chat-template-kwargs")
    ap.add_argument("--reasoning-low", type=int, default=255)
    ap.add_argument("--reasoning-high", type=int, default=1265)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--decoy-word", default="maybe")  # r2-serving stub option (v3)
    args = _Args(**vars(ap.parse_args(argv)))
    args.template = str(Path(args.halo) / gs.HALO_TEMPLATE) if args.halo else None
    stub = GenevalStub(args)
    srv = _Server((args.host, args.port), stub_server.make_handler(stub))
    print(f"geneval stub on http://{args.host}:{args.port}/v1 ({len(stub.oracle)} oracle items)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
