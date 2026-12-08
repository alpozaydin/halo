"""Run the general-capability benchmarks against a vLLM server and write per-(item, seed) results.

    python -m geneval.run --model base --seeds 3                      # quick tier, base model
    python -m geneval.run --model base,lora --seeds 3 --tier full     # both, interleaved on one server
    python -m geneval.run --model base --seeds 3 --seed-offset 3 --tag base_s3   # noise-floor run
    python -m geneval.run --model lora --mock degrade --bench gsm8k --limit 20   # no server: pipeline test

Output: <out>/<tag>/<bench>.jsonl, one row per (item, seed), and <out>/<tag>/meta.json. Rows already present are
skipped, so an interrupted run resumes. Compare two tags with `python -m geneval.compare`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import time
from pathlib import Path

from .client import VLLMClient, build_request
from .config import (BENCHES, DEFAULT_REASONING_EFFORT, DEFAULT_SAMPLING, EFFORTS, SAMPLING, SERVED_NAMES,
                     benches_for)
from .data import load_items
from .scorers import score

KEEP_CONTENT_CHARS = 4000  # enough to audit a failure; full reasoning is not kept unless --keep-reasoning


def _existing(path: Path) -> set[tuple[str, int]]:
    done = set()
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("finish_reason") != "error":
                        done.add((r["id"], r["seed"]))
                except json.JSONDecodeError:
                    continue
    return done


def _row(bench, item, seed, model_name, resp, sc, keep_reasoning):
    row = {
        "bench": bench.name, "category": bench.category, "id": item.id, "seed": seed, "model": model_name,
        "score": sc["score"],
        "finish_reason": resp.get("finish_reason"),
        "prompt_tokens": resp.get("prompt_tokens"), "completion_tokens": resp.get("completion_tokens"),
        "reasoning_chars": len(resp.get("reasoning") or ""), "content_chars": len(resp.get("content") or ""),
        "n_tool_calls": len(resp.get("tool_calls") or []),
        "latency_s": resp.get("latency_s"),
        "content": (resp.get("content") or "")[:KEEP_CONTENT_CHARS],
        "meta": item.meta,
    }
    for k, v in sc.items():
        if k != "score" and k not in row:
            row[k] = v if k != "parsed" else (v if isinstance(v, (str, int, float, type(None))) else json.dumps(v))
    if resp.get("error"):
        row["error"] = resp["error"]
    if keep_reasoning:
        row["reasoning"] = resp.get("reasoning")
    return row


class MockClient:
    """Answers from the gold label, for testing the pipeline without a server. `perfect` answers everything right;
    `degrade` answers right except for a fixed ~10% of items; `empty` returns nothing."""

    def __init__(self, mode: str):
        self.mode = mode

    async def complete(self, body):
        from .mock import mock_response

        return mock_response(body["_item"], self.mode, body["seed"])

    async def models(self):
        return ["mock"]


async def _run(args) -> None:
    benches = benches_for(args.tier, args.bench)
    models = [m.strip() for m in args.model.split(",")]
    tags = [args.tag] if args.tag and len(models) == 1 else [m + (f"_s{args.seed_offset}" if args.seed_offset else "")
                                                              + args.tag_suffix for m in models]
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    client = MockClient(args.mock) if args.mock else VLLMClient(args.server, os.environ.get("VLLM_API_KEY", "EMPTY"),
                                                                 args.concurrency)
    served = await client.models()
    names = {m: (m if args.mock else SERVED_NAMES.get(m, m)) for m in models}
    if not args.mock:
        missing = [n for n in names.values() if n not in served]
        if missing:
            raise SystemExit(f"server {args.server} does not serve {missing}; it serves {served}")
    out_root = Path(args.out)
    t_start = time.time()
    totals = {t: {"completion_tokens": 0, "prompt_tokens": 0, "requests": 0} for t in tags}
    timing = {}
    for bench in benches:
        t0 = time.time()
        items = load_items(bench, args.tier)
        t_loaded = time.time()
        if args.limit:
            items = items[: args.limit]
        jobs = []
        for model, tag in zip(models, tags):
            path = out_root / tag / f"{bench.name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            done = _existing(path)
            for it in items:
                for s in seeds:
                    if (it.id, s) not in done:
                        jobs.append((model, tag, path, it, s))
        random.Random(f"{bench.name}|{args.tier}").shuffle(jobs)  # interleave models and items on the server

        score_s = [0.0]

        async def one(model, tag, path, it, s):
            cap = None if args.max_tokens == -1 else (args.max_tokens or bench.max_tokens)
            body = build_request(names[model], it, s, cap, args.sampling, args.effort)
            if args.mock:
                body["_item"] = it
            resp = await client.complete(body)
            ts = time.perf_counter()
            sc = score(bench, it, resp)
            score_s[0] += time.perf_counter() - ts
            return tag, path, _row(bench, it, s, names[model], resp, sc, args.keep_reasoning), resp

        handles = {}
        for coro in asyncio.as_completed([one(*j) for j in jobs]):
            tag, path, row, resp = await coro
            if path not in handles:
                handles[path] = path.open("a")
            handles[path].write(json.dumps(row, ensure_ascii=False) + "\n")
            handles[path].flush()
            totals[tag]["requests"] += 1
            totals[tag]["completion_tokens"] += resp.get("completion_tokens") or 0
            totals[tag]["prompt_tokens"] += resp.get("prompt_tokens") or 0
        for h in handles.values():
            h.close()
        timing[bench.name] = {"load_s": round(t_loaded - t0, 2), "requests_s": round(time.time() - t_loaded, 2),
                              "scoring_cpu_s": round(score_s[0], 2), "requests": len(jobs)}
        print(f"[geneval] {bench.name}: {len(items)} items x {len(seeds)} seeds x {len(models)} models, "
              f"{len(jobs)} requests, load {t_loaded - t0:.1f}s, requests+scoring {time.time() - t_loaded:.1f}s "
              f"(scoring CPU {score_s[0]:.1f}s)", flush=True)
    for tag in tags:
        meta = {
            "tag": tag, "model_arg": models[tags.index(tag)], "served_name": names[models[tags.index(tag)]],
            "server": None if args.mock else args.server, "served_models": served, "tier": args.tier,
            "benches": [b.name for b in benches], "revisions": {b.name: b.revision for b in benches},
            "seeds": seeds, "sampling": SAMPLING[args.sampling], "reasoning_effort": args.effort,
            "max_tokens_override": args.max_tokens, "mock": args.mock, "limit": args.limit, "timing": timing,
            "wall_s": round(time.time() - t_start, 1), "totals_this_invocation": totals[tag],
            "python": platform.python_version(), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (out_root / tag).mkdir(parents=True, exist_ok=True)
        (out_root / tag / "meta.json").write_text(json.dumps(meta, indent=2))
    if hasattr(client, "aclose"):
        await client.aclose()
    print(f"[geneval] done in {time.time() - t_start:.0f}s; totals {json.dumps(totals)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="base | lora | a served name; comma-separate to run several")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=0, help="first seed index (3 gives seeds 3,4,5)")
    ap.add_argument("--tag", default=None, help="results folder name (default: the model arg)")
    ap.add_argument("--tier", default="quick", choices=["quick", "full", "anchor"])
    ap.add_argument("--bench", action="append", help="run only these benches (repeatable); optional ones too")
    ap.add_argument("--server", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000/v1"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--sampling", default=DEFAULT_SAMPLING, choices=sorted(SAMPLING))
    ap.add_argument("--effort", default=DEFAULT_REASONING_EFFORT, choices=list(EFFORTS),
                    help='"default" sends no reasoning_effort (the template then writes high)')
    ap.add_argument("--tag-suffix", default="", help="appended to each results folder name, e.g. _high")
    ap.add_argument("--max-tokens", type=int, default=None, help="override every bench's max_tokens; -1 sends none")
    ap.add_argument("--jury-default", action="store_true",
                    help="send what a Glimmer-unaware client sends: no reasoning_effort, no sampling fields, no "
                         "max_tokens (CONTRACT v3 item 5: = T 1.0, top_p 0.95, top_k 64, effort high, unbounded)")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="first N items of each subset (debugging)")
    ap.add_argument("--keep-reasoning", action="store_true")
    ap.add_argument("--mock", choices=["perfect", "degrade", "empty"], default=None,
                    help="no server: synthesize answers from gold (pipeline test)")
    args = ap.parse_args(argv)
    if args.bench:
        args.bench = [b for x in args.bench for b in x.split(",")]
    if args.jury_default:
        args.effort, args.sampling, args.max_tokens = "default", "jury", -1
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
