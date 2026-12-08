"""Compare two result tags (default base vs lora): paired deltas per benchmark and per category, verdicts, and
behaviour diagnostics (answer length, truncation, empty answers, parse failures, tool-call path).

    python -m geneval.compare --a base --b lora                 # markdown to stdout, .md and .json beside results
    python -m geneval.compare --a base --b base_s3              # noise floor: two base runs with other seeds
    python -m geneval.compare --a base --b lora --margin 2.5    # one margin for every category (overrides)

The per-category margins are pre-registered in geneval.stats.CATEGORY_MARGIN_PT.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import BENCHES, CATEGORIES, JURY_CATEGORIES
from .power import n_required
from .stats import CATEGORY_MARGIN_PT, DEFAULT_MARGIN_PT, pair_rows, summarize, summarize_category


def load_tag(root: Path, tag: str) -> list[dict]:
    """All rows of a results folder, with the r3 runaway rule applied (scorers.apply_runaway_rule): a row that hit
    the length cap or timed out scores 0 even if an r2 run wrote it with the scorer's value."""
    from .scorers import apply_runaway_rule

    rows = []
    for p in sorted((root / tag).glob("*.jsonl")):
        with p.open() as f:
            rows.extend(apply_runaway_rule(json.loads(line)) for line in f if line.strip())
    return rows


def split_errors(rows: list[dict]) -> tuple[list[dict], dict]:
    """Error rows (request failed after retries) are not scores. They are removed, counted per bench and reported,
    and the item then misses a seed, so pair_rows drops it from BOTH sides: a model that times out on hard items must
    show up in the 'dropped' column, not as a cleaner score."""
    errs: dict = defaultdict(int)
    ok = []
    for r in rows:
        if r.get("finish_reason") == "error":
            errs[r["bench"]] += 1
        else:
            ok.append(r)
    return ok, errs


def diagnostics(rows: list[dict], bench: str) -> dict:
    rs = [r for r in rows if r["bench"] == bench]
    if not rs:
        return {}

    def rate(key):
        return float(np.mean([bool(r.get(key)) for r in rs]))

    ct = [r["completion_tokens"] for r in rs if r.get("completion_tokens") is not None]
    out = {
        "mean_completion_tokens": float(np.mean(ct)) if ct else float("nan"),
        "p90_completion_tokens": float(np.percentile(ct, 90)) if ct else float("nan"),
        "mean_reasoning_chars": float(np.mean([r.get("reasoning_chars", 0) for r in rs])),
        "mean_answer_chars": float(np.mean([r.get("content_chars", 0) for r in rs])),
        "truncated": rate("truncated"),
        "runaway": rate("runaway"),
        "empty": rate("empty_content"),
        "parse_fail": rate("parse_fail"),
        "channel_leak": rate("leak"),
    }
    if bench == "bfcl":
        out["atem_fallback"] = rate("atem_fallback")
        out["calls_per_item"] = float(np.mean([r.get("n_tool_calls", 0) for r in rs]))
        out["coerced_args"] = float(np.mean([r.get("coerced", 0) for r in rs]))
    return out


def fmt_pt(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="base")
    ap.add_argument("--b", default="lora")
    ap.add_argument("--results", default="results")
    ap.add_argument("--margin", type=float, default=None, help="one margin (points) for every category")
    ap.add_argument("--out", default=None, help="path prefix for .md and .json (default results/compare_A_B)")
    args = ap.parse_args(argv)
    root = Path(args.results)
    (A, err_a), (B, err_b) = split_errors(load_tag(root, args.a)), split_errors(load_tag(root, args.b))
    benches = [b for b in BENCHES if any(r["bench"] == b for r in A) and any(r["bench"] == b for r in B)]
    if not benches:
        raise SystemExit(f"no benchmark has results under both {root / args.a} and {root / args.b}")
    margins = {c: (args.margin if args.margin is not None else CATEGORY_MARGIN_PT.get(c, DEFAULT_MARGIN_PT))
               for c in CATEGORIES}

    per_bench, pairs_by_cat = {}, defaultdict(list)
    for b in benches:
        cat = BENCHES[b].category
        p = pair_rows(A, B, b)
        s = summarize(p, margins[cat])
        if s.get("n", 0) > 1:
            sd = float(np.std(p.b - p.a, ddof=1))
            s["sd_item_diff"] = sd
            s["n_for_80pct_at_2pt"] = n_required(sd, 0.02) if sd > 0 else 0
            s["n_for_80pct_at_3pt"] = n_required(sd, 0.03) if sd > 0 else 0
        s["errors_a"], s["errors_b"] = err_a.get(b, 0), err_b.get(b, 0)
        s["diag_a"], s["diag_b"] = diagnostics(A, b), diagnostics(B, b)
        per_bench[b] = s
        pairs_by_cat[cat].append(p)
    per_cat = {c: {**summarize_category(pairs_by_cat[c], margins[c]), "margin": margins[c]}
               for c in CATEGORIES if pairs_by_cat.get(c)}

    lines = [f"## General check: `{args.a}` (A) vs `{args.b}` (B)", "",
             "NO DROP = the one-sided 95% lower bound of B - A clears -margin (margins pre-registered per category). "
             "Scores are % (IFEval: prompt-level strict; DocVQA: ANLS x100). Each item is the mean of its seeds; "
             "CIs are paired bootstrap over items (10,000 resamples).", "",
             "### By category (* = a category the jury's private check covers)", "",
             "| Category | Benchmarks | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Verdict |",
             "|---|---|---:|---:|---|---:|---:|---|"]
    for c, s in per_cat.items():
        star = "*" if c in JURY_CATEGORIES else ""
        if s["n"] == 0:
            lines.append(f"| {c}{star} | (only {', '.join(s['left_out'])}: too small to pool) | 0 | | | | | NO DATA |")
            continue
        names = ", ".join(s["benches"]) + (f" (not pooled: {', '.join(s['left_out'])})" if s["left_out"] else "")
        lines.append(f"| {c}{star} | {names} | {s['n']} | {fmt_pt(s['delta'])} | "
                     f"[{fmt_pt(s['ci95'][0])}, {fmt_pt(s['ci95'][1])}] | {fmt_pt(s['lower95_1s'])} | "
                     f"-{s['margin']:.1f} | **{s['verdict']}** |")
    lines += ["", "### By benchmark", "",
              "| Benchmark | Items x seeds | Dropped items (error rows A / B) | A | B | Delta (pt) | 95% CI | p (sign-flip) |"
              " Items for 80% power at 2 / 3 pt | Verdict |",
              "|---|---|---|---:|---:|---:|---|---:|---|---|"]
    for b, s in per_bench.items():
        if s.get("n", 0) == 0:
            lines.append(f"| {b} | 0 | {s['dropped']} ({s['errors_a']} / {s['errors_b']}) | | | | | | | NO DATA |")
            continue
        lines.append(f"| {b} | {s['n']} x {s['seeds']} | {s['dropped']} ({s['errors_a']} / {s['errors_b']}) | "
                     f"{s['base']:.1f} | {s['lora']:.1f} | {fmt_pt(s['delta'])} | "
                     f"[{fmt_pt(s['ci95'][0])}, {fmt_pt(s['ci95'][1])}] | {s['p_signflip']:.3f} | "
                     f"{s.get('n_for_80pct_at_2pt', '-')} / {s.get('n_for_80pct_at_3pt', '-')} | {s['verdict']} |")
    lines += ["", "### Behaviour (A -> B)", "",
              "| Benchmark | Completion tokens | Truncated | Empty answer | Parse fail | Channel leak | Tool path |",
              "|---|---|---|---|---|---|---|"]
    for b, s in per_bench.items():
        da, db = s["diag_a"], s["diag_b"]
        if not da or not db:
            continue
        tool = "" if b != "bfcl" else (f"calls/item {da['calls_per_item']:.2f} -> {db['calls_per_item']:.2f}; "
                                       f"ATEM fallback {da['atem_fallback']:.1%} -> {db['atem_fallback']:.1%}")
        lines.append(
            f"| {b} | {da['mean_completion_tokens']:.0f} -> {db['mean_completion_tokens']:.0f} | "
            f"{da['truncated']:.1%} -> {db['truncated']:.1%} | {da['empty']:.1%} -> {db['empty']:.1%} | "
            f"{da['parse_fail']:.1%} -> {db['parse_fail']:.1%} | {da['channel_leak']:.1%} -> {db['channel_leak']:.1%} |"
            f" {tool} |")
    md = "\n".join(lines) + "\n"
    print(md)
    prefix = Path(args.out) if args.out else root / f"compare_{args.a}_{args.b}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".md").write_text(md)
    prefix.with_suffix(".json").write_text(json.dumps({"per_bench": per_bench, "per_category": per_cat,
                                                       "margins_pt": margins}, indent=2, default=float))


if __name__ == "__main__":
    main()
