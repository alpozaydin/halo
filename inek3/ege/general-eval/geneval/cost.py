"""Project time and cost of a tier from a short probe run.

1. Probe: python -m geneval.run --model base,lora --seeds 1 --tier quick --limit 20 --out results_probe
2. Project: python -m geneval.cost --probe results_probe --tier full --seeds 3 --models 2

The probe gives tokens per request per benchmark (measured) and, from meta.json, the aggregate output tokens per
second the server reached (measured, but on a small, under-filled batch, so it understates the full run's rate).
Pass --tok-s to override it. Price default: Modal B200, $7.49/h.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .config import BENCHES, benches_for, subset_size


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--tier", default="full")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", type=int, default=2, help="models compared (base + LoRA = 2; + noise floor = 3)")
    ap.add_argument("--tok-s", type=float, default=None, help="aggregate output tokens/s (default: probe's)")
    ap.add_argument("--usd-h", type=float, default=7.49)
    a = ap.parse_args(argv)
    per = defaultdict(lambda: {"n": 0, "out": 0, "inp": 0})
    wall = toks = 0.0
    for tagdir in a.probe.iterdir():
        if not tagdir.is_dir():
            continue
        for f in tagdir.glob("*.jsonl"):
            for line in f.open():
                r = json.loads(line)
                p = per[r["bench"]]
                p["n"] += 1
                p["out"] += r.get("completion_tokens") or 0
                p["inp"] += r.get("prompt_tokens") or 0
        meta = tagdir / "meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            wall = max(wall, m.get("wall_s", 0))
            toks += m.get("totals_this_invocation", {}).get("completion_tokens", 0)
    tok_s = a.tok_s or (toks / wall if wall else None)
    if not tok_s:
        raise SystemExit("no throughput: pass --tok-s")
    print(f"throughput used: {tok_s:,.0f} output tok/s ({'given' if a.tok_s else 'probe, measured'})\n")
    print("| Bench | out tok/request (probe) | requests | output tokens | hours | USD |")
    print("|---|---:|---:|---:|---:|---:|")
    tot_tok = tot_h = 0.0
    for b in benches_for(a.tier):
        if b.name not in per:
            continue
        p = per[b.name]
        mean_out = p["out"] / p["n"]
        req = subset_size(b, a.tier) * a.seeds * a.models
        t = mean_out * req
        h = t / tok_s / 3600
        tot_tok += t
        tot_h += h
        print(f"| {b.name} | {mean_out:,.0f} | {req:,} | {t / 1e6:.1f}M | {h:.2f} | {h * a.usd_h:.2f} |")
    print(f"| total | | | {tot_tok / 1e6:.1f}M | {tot_h:.2f} | {tot_h * a.usd_h:.2f} |")
    print("\nAdd ~10 min of server start-up (weights load, CUDA graphs) per job.")


if __name__ == "__main__":
    main()
