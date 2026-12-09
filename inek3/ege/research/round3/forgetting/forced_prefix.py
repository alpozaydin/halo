"""Forced-channel and routing probes for the general check (r3-forgetting, design only: NOT run on a GPU yet).

The chat endpoint lets the model pick its own channel after the generation prompt "<|start|>assistant". To separate
"the adapter skips reasoning" from "the adapter lost the skill", this script renders each benchmark prompt offline
with Halo's Glimmer template, appends a channel header as token ids, and sends the ids to vLLM's /v1/completions
(same server, same sampling, same per-item seed as geneval.run). Rows are written in geneval.run's format, so
geneval.compare reads them.

Modes (token ids measured on the offline tokenizer, inek3/ege/research/round3/forgetting/render_out.txt):
  self         append " to=self<|message|>"  [328, 19669, 200023]  -> the model must reason first
  user         append " to=user<|message|>"  [328, 76976, 200023]  -> answer with no reasoning turn (may still
               write working in the answer body)
  user_direct  "user" plus an answer stub: "\\boxed{" (math) or "Answer: " (MCQ) -> no working at all; "base
               without chain of thought"
  route        append " to" [328], max_tokens 1, top-20 logprobs -> P(=self 19669), P(=user 76976), P(= 41: a
               tool name follows). No text is generated; rows carry the three probabilities.

    # in the Modal container, under harness_env() (NO -I: it would drop PYTHONPATH=/opt/geneval-site:/opt/geneval)
    PYTHONPATH=/opt/geneval-site:/opt/geneval python3 /opt/geneval/forced_prefix.py --server http://127.0.0.1:8000/v1 \
        --model ecg-lora --mode self --effort default --bench gsm8k,math500,bfcl --limit 20 --seeds 3 \
        --out results/run --tag lora_forceself_default
    python -I forced_prefix.py --selftest ROOT/.../tokenizer.json ROOT/.../muse-glimmer-reasoning-effort.jinja

Needs geneval (research/deep/r2-geneval) and its HARNESS_SITE packages for --bench runs; rendering always uses
tokenizers + jinja2 (vLLM's site-packages in the image) on the cached tokenizer.json, unless --use-transformers.
--selftest needs only tokenizers + jinja2 (run it locally with -I; never use -I in the container).
Unverified until the first GPU smoke: that vLLM 0.32 /v1/completions takes token-id prompts with a LoRA model name
and honours skip_special_tokens=false (both are standard vLLM features; check on 3 items before the full run).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

HEADERS = {
    "self": [328, 19669, 200023],
    "user": [328, 76976, 200023],
    "user_direct": [328, 76976, 200023],
    "route": [328],
}
ROUTE_IDS = {"self": 19669, "user": 76976, "tool": 41}
STOP_IDS = [200001, 200008]  # <|end_of_text|>, <|eot|>; <|eom|> (200007) is NOT a stop (glimmer_serving.py)
DIRECT_STUB = {"math_numeric": "\\boxed{", "math_symbolic": "\\boxed{", "mcq": "Answer: "}
SEG = re.compile(r"<\|start\|>assistant to=([^<\s]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)", re.S)


# ---------------------------------------------------------------------------------------------------------------
# Rendering: transformers when present (Modal image), else tokenizers + jinja2 (local self-test)
# ---------------------------------------------------------------------------------------------------------------
class Renderer:
    def __init__(self, jinja_path: str, tokenizer_json: str | None = None, model_id: str | None = None,
                 revision: str | None = None):
        self.template = Path(jinja_path).read_text()
        if tokenizer_json:
            import jinja2, jinja2.ext, jinja2.sandbox
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(tokenizer_json)
            env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                               extensions=[jinja2.ext.loopcontrols])
            env.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, indent=indent)
            env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
            self.tpl = env.from_string(self.template)
            self.hf = None
        else:
            from transformers import AutoTokenizer

            self.hf = AutoTokenizer.from_pretrained(model_id, revision=revision)

    def ids(self, messages: list[dict], tools: list[dict] | None, effort: str | None) -> list[int]:
        kw = {"reasoning_effort": effort} if effort else {}
        if self.hf is not None:
            text = self.hf.apply_chat_template(messages, tools=tools, chat_template=self.template, tokenize=False,
                                               add_generation_prompt=True, **kw)
            return self.hf.encode(text, add_special_tokens=False)
        text = self.tpl.render(messages=messages, tools=tools, bos_token="<|begin_of_text|>",
                               add_generation_prompt=True, **kw)
        return self.tok.encode(text, add_special_tokens=False).ids

    def stub_ids(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False) if self.hf is not None else \
            self.tok.encode(text, add_special_tokens=False).ids


# ---------------------------------------------------------------------------------------------------------------
# Parsing the raw continuation (special tokens kept)
# ---------------------------------------------------------------------------------------------------------------
def parse_continuation(mode: str, text: str, stub: str = "") -> dict:
    """Split a raw continuation into reasoning, answer and tool calls, as geneval's scorers expect them."""
    from_atem = None
    try:
        from geneval.scorers.bfcl import parse_atem as from_atem  # same ATEM reader the BFCL scorer falls back to
    except Exception:
        pass
    reasoning, rest = "", text
    if mode == "self":
        cut = text.find("<|eom|>")
        reasoning, rest = (text, "") if cut < 0 else (text[:cut], text[cut + len("<|eom|>"):])
        segments = SEG.findall(rest)
    else:  # user, user_direct: the first segment is the to=user body we opened
        body = re.split(r"<\|eom\|>|<\|eot\|>|<\|end_of_text\|>", text, maxsplit=1)[0]
        segments = [("user", stub + body)] + SEG.findall(text[len(body):])
    content = next((b for r, b in reversed(segments) if r == "user"), "")
    calls = []
    for recipient, body in segments:
        if recipient not in ("user", "self") and "<atem:function_calls>" in body:
            parsed = from_atem(body) if from_atem else [
                {"name": n, "arguments": dict(re.findall(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', b, re.S))}
                for n, b in re.findall(r'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', body, re.S)]
            calls.extend(parsed)
    return {"content": content.strip(), "reasoning": reasoning, "tool_calls": calls,
            "n_segments": len(segments), "recipients": [r for r, _ in segments]}


# ---------------------------------------------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------------------------------------------
async def complete(http, server: str, body: dict) -> dict:
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            r = await http.post(f"{server}/completions", json=body)
            if r.status_code == 200:
                out = r.json()
                out["_latency_s"] = round(time.monotonic() - t0, 3)
                return out
            if 400 <= r.status_code < 500:
                return {"error": f"HTTP {r.status_code}: {r.text[:300]}"}
        except Exception as e:  # network: retry
            last = repr(e)
        await asyncio.sleep(min(2 ** attempt, 30))
    return {"error": "retries exhausted"}


def route_probs(choice: dict) -> dict:
    """P(=self), P(=user), P(tool) from the top-20 logprobs of the one generated token after " to".
    Any piece starting with "=" other than "=self"/"=user" is a tool route: function names BPE-merge with "="
    ("=get" 61320, "=find" 112202, "=list" 104084, "=default" 183168; review 14 B2). The raw top 5 are kept."""
    import math

    lp = (choice.get("logprobs") or {})
    top = (lp.get("top_logprobs") or [{}])[0] or {}  # vLLM completions: {decoded piece: logprob}
    out = {k: 0.0 for k in ("self", "user", "tool")}
    for piece, logprob in top.items():
        p = math.exp(logprob)
        if piece == "=self":
            out["self"] += p
        elif piece == "=user":
            out["user"] += p
        elif piece.startswith("="):
            out["tool"] += p
    out["other"] = max(0.0, 1.0 - sum(out.values()))
    out["top5"] = [[piece, round(math.exp(lp_), 6)] for piece, lp_ in sorted(top.items(), key=lambda kv: -kv[1])[:5]]
    return out


def find_tokenizer_json(model_id: str, revision: str) -> str:
    """tokenizer.json of the pinned revision in the HF cache the vLLM server filled ($HF_HOME/hub)."""
    hub = Path(os.environ.get("HF_HOME", "/mnt/halo/hf")) / "hub"
    path = hub / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision / "tokenizer.json"
    if not path.exists():
        raise SystemExit(f"no {path}; pass --tokenizer-json (the server must have downloaded the model first)")
    return str(path)


async def run(args) -> None:
    # Run WITHOUT -I under modal_geneval.harness_env() (PYTHONPATH=/opt/geneval-site:/opt/geneval): the harness's
    # packages (httpx, datasets, math_verify, ...) live only in HARNESS_SITE (review 14 B1). These inserts make a
    # bare `python3 forced_prefix.py` work in the container too.
    for d in (args.geneval_dir, os.environ.get("HARNESS_SITE", "/opt/geneval-site")):
        if d and Path(d).is_dir() and d not in sys.path:
            sys.path.insert(0, d)
    import httpx
    from geneval.client import request_seed
    from geneval.config import BENCHES
    from geneval.data import load_items
    from geneval.scorers import score
    from geneval.serving import SAMPLING, effort_or_none

    if args.use_transformers:
        rend = Renderer(args.jinja, model_id=args.model_id, revision=args.revision)
    else:  # default: tokenizers + jinja2 (the --selftest path); no transformers import next to HARNESS_SITE's hub
        rend = Renderer(args.jinja, tokenizer_json=args.tokenizer_json or find_tokenizer_json(args.model_id, args.revision))
    effort = effort_or_none(args.effort)
    sampling = SAMPLING[args.sampling]
    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=3600) as http:
        for name in args.bench.split(","):
            bench = BENCHES[name]
            items = load_items(bench, args.tier)[: args.limit] if args.limit else load_items(bench, args.tier)
            path = out_dir / f"{name}.jsonl"
            done = set()
            if path.exists():
                done = {(json.loads(l)["id"], json.loads(l)["seed"]) for l in path.open()}

            async def one(it, s):
                stub = DIRECT_STUB.get(bench.scorer, "") if args.mode == "user_direct" else ""
                ids = rend.ids(it.messages, it.tools, effort) + HEADERS[args.mode] + (rend.stub_ids(stub) if stub else [])
                body = {"model": args.model, "prompt": ids, "seed": request_seed(bench.name, it.id, s),
                        "skip_special_tokens": False, "stop_token_ids": STOP_IDS, **sampling}
                if args.mode == "route":  # greedy and unfiltered: the logprobs, not a sample, are the measurement
                    body.update(max_tokens=1, logprobs=20, temperature=0.0, top_p=1.0, top_k=-1)
                else:
                    body["max_tokens"] = min(args.max_tokens, bench.max_tokens)
                async with sem:
                    rep = await complete(http, args.server, body)
                if "error" in rep:
                    return {"bench": name, "id": it.id, "seed": s, "model": args.model, "mode": args.mode,
                            "finish_reason": "error", "error": rep["error"], "score": 0.0}
                ch = rep["choices"][0]
                usage = rep.get("usage") or {}
                row = {"bench": name, "category": bench.category, "id": it.id, "seed": s, "model": args.model,
                       "mode": args.mode, "effort": args.effort, "finish_reason": ch.get("finish_reason"),
                       "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                       "latency_s": rep["_latency_s"], "meta": it.meta}
                if args.mode == "route":
                    row.update(route_probs(ch), score=None)
                    return row
                parsed = parse_continuation(args.mode, ch.get("text") or "", stub)
                resp = {**parsed, "finish_reason": ch.get("finish_reason")}
                sc = score(bench, it, resp)
                row.update(score=sc["score"], reasoning_chars=len(parsed["reasoning"]),
                           content_chars=len(parsed["content"]), n_tool_calls=len(parsed["tool_calls"]),
                           recipients=parsed["recipients"], content=parsed["content"][:4000],
                           raw_tail=(ch.get("text") or "")[-2000:] if ch.get("finish_reason") == "length" else None,
                           **{k: v for k, v in sc.items() if k != "score" and isinstance(v, (str, int, float, bool, type(None)))})
                return row

            jobs = [one(it, s) for it in items for s in range(args.seeds) if (it.id, s) not in done]
            with path.open("a") as f:
                for coro in asyncio.as_completed(jobs):
                    f.write(json.dumps(await coro, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"[forced_prefix] {name}: {len(jobs)} requests -> {path}", flush=True)


def selftest(tokenizer_json: str, jinja: str) -> None:
    """Offline: render a prompt in each mode and parse synthetic continuations. No server, no geneval."""
    r = Renderer(jinja, tokenizer_json=tokenizer_json)
    msgs = [{"role": "user", "content": "What is 2+3?\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    for mode in HEADERS:
        ids = r.ids(msgs, None, None) + HEADERS[mode]
        tail = [r.tok.decode([i], skip_special_tokens=False) for i in ids[-6:]]
        print(f"{mode:12s} prompt tokens={len(ids)} tail={tail}")
    cases = [
        ("self", "2+3 is 5.<|eom|><|start|>assistant to=user<|message|>The sum is \\boxed{5}.<|eot|>"),
        ("self", "Need the tool.<|eom|><|start|>assistant to=calc_density<|message|><atem:function_calls>\n"
                 "<atem:invoke name=\"calc_density\">\n<atem:parameter name=\"m\">6</atem:parameter>\n</atem:invoke>\n"
                 "</atem:function_calls><|eot|>"),
        ("user", "\\boxed{5}<|eot|>"),
        ("user_direct", "5}<|eot|>"),
    ]
    for mode, text in cases:
        stub = "\\boxed{" if mode == "user_direct" else ""
        print(f"{mode:12s} -> {parse_continuation(mode, text, stub)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", nargs=2, metavar=("TOKENIZER_JSON", "JINJA"))
    ap.add_argument("--server", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="ecg-lora")
    ap.add_argument("--mode", choices=sorted(HEADERS), default="self")
    ap.add_argument("--effort", default="default", help='"default" sends none (template writes high), or low/high')
    ap.add_argument("--sampling", default="recommended")
    ap.add_argument("--bench", default="gsm8k,math500,mmlu,mmlu_pro,ifeval,bfcl")
    ap.add_argument("--tier", default="quick")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", required=False)
    ap.add_argument("--jinja", default=os.environ.get("HALO_DIR", "/opt/halo-fork") +
                    "/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--tokenizer-json", default=None, help="default: the HF-cache copy of the pinned revision")
    ap.add_argument("--use-transformers", action="store_true",
                    help="render with transformers.AutoTokenizer instead (vLLM's site-packages; not the default)")
    ap.add_argument("--model-id", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    ap.add_argument("--geneval-dir", default=os.environ.get("GENEVAL_DIR", "/opt/geneval"))
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(*a.selftest)
    if not a.tag:
        a.tag = f"{a.model}_{a.mode}_{a.effort}"
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
