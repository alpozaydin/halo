"""Pre-registered decision rule for the general-ability check, base vs LoRA (fixed 2026-12-08, before any LoRA number).
FROZEN after supervisor review 06 (2026-12-08): no verdict, margin or ship-call changes from here on.

    python -m geneval.decision --results DIR --efforts default,low          # verdicts + ship call
    python -m geneval.decision --power --tier full [--sd 0.15,0.2,0.25,0.3]  # power from the real item counts

Inputs are geneval.run result folders named <model>_<effort>: base_<e>, lora_<e>, and for the noise floor
base_s3_<e> (the base model again with seeds 3-5). Effort legs:
    default  no reasoning_effort, no sampling fields, no max_tokens (run --jury-default): what a Glimmer-unaware
             client sends; the template then writes "Reasoning strength: high." (CONTRACT v3 items 4-5). PRIMARY,
             because the jury's settings are unknown (r2-rules Q3) and this is the template default.
    low      reasoning_effort "low", card sampling: the level our ECG rows train at (inek3/ecg/report.py:27). If the
             LoRA learned "low means answer without reasoning" for everything, it shows here first.

THE RULE (per jury category: instruction, knowledge, math, tool; vision is reported, never blocks):
  Per category and leg, items are pooled across the category's benchmarks (AIME, n=30, is left out of math), each
  item's score is its seed mean, d_i = LoRA_i - base_i, and a paired bootstrap over items (10,000) gives the mean
  delta, the 95% CI and the one-sided 95% lower bound (geneval.stats.summarize_category).
    NO DROP       lower bound >= -m, with m = 3.0 pt for instruction (IFEval, 541 prompts), 2.0 pt otherwise
    SMALL DROP    CI wholly below 0 and delta <= -1.0 pt, but lower bound >= -m (significant, within the margin)
    CLEAR DROP    CI wholly below 0 and delta <= -1.0 pt and lower bound < -m
    LARGE DROP    CLEAR DROP and delta <= -5.0 pt (our reading of "a large drop disqualifies"; the jury's scale is
                  not published)
    INCONCLUSIVE  anything else
  Noise floor gate: base_s3 vs base on the same leg must itself come out NO DROP with |delta| < m/2 in that
  category; otherwise that category's LoRA verdict is UNCALIBRATED (add seeds or items before trusting it).
  Behaviour flags (any leg): truncation rate +2 pt or more, empty-answer rate +1 pt or more, channel leak > 0.5%,
  BFCL calls per item changed by more than 10% relative. Flags never pass or fail alone; they go in the writeup.
  r3 additions (reporting only; no verdict, margin, threshold or ship-call change): any LoRA runaway row (length cap,
  client timeout, or > scorers.RUNAWAY_TOKENS tokens) is flagged and listed by bench/id/seed, and any item dropped
  from a pairing (a seed missing on either side, e.g. LoRA BFCL 57 of 60 rows in the 2026-12-08 probe) is flagged.
  The r3 scorer bugfix (length/timeout rows score 0, geneval/scorers/__init__.py) feeds the verdicts through the
  scores themselves, identically for base and LoRA.

BENCH TRIGGERS (amendment of 2026-12-09, fixed before any full-run number was seen): MATH-500 and BFCL are also
  judged alone, with their category's margin and the same verdict scale (benches with fewer than 100 paired items are
  skipped). A pooled category can hide a drop on one of them: on 2026-12-09 MATH-500 at default effort fell 3.5 pt
  [-7.0, -0.9] in both Gate 1 arms while the math category stayed INCONCLUSIVE.

SHIP CALL
  BLOCK     any LARGE DROP on any leg, or a CLEAR DROP on the primary leg, of a category or a trigger bench.
  MITIGATE  a CLEAR DROP on a secondary leg only, or any SMALL DROP/INCONCLUSIVE/UNCALIBRATED jury category on
            the primary leg: try adapter scaling (geneval.scale_adapter), more replay, or more items/seeds, then rerun.
  OK        every jury category NO DROP on the primary leg and no CLEAR/LARGE DROP on any leg.
  Multiplicity: "no drop in every category" is an intersection-union claim, so each category is tested at 5%
  without correction (Berger 1982, Technometrics 24(4):295-300). The CLEAR DROP side is a two-sided 95% CI per
  category and leg (8 jury tests): about 0.4 false alarms per 8 tests if nothing changed; the noise floor run shows
  how often that happens in practice.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .compare import diagnostics, load_tag, split_errors
from .config import BENCHES, CATEGORIES, JURY_CATEGORIES, benches_for, subset_size
from .stats import CATEGORY_MARGIN_PT, DEFAULT_MARGIN_PT, pair_rows, summarize_category  # noqa: F401

RULE_FIXED_ON = "2026-12-08, bench triggers 2026-12-09"
BENCH_TRIGGERS = ("math500", "bfcl")
FLAG_TRUNC_PT, FLAG_EMPTY_PT, FLAG_LEAK, FLAG_CALLS_REL = 2.0, 1.0, 0.005, 0.10


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def margin(cat: str) -> float:
    return CATEGORY_MARGIN_PT.get(cat, DEFAULT_MARGIN_PT)


def category_results(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Per category: summarize_category over every bench both sides ran, plus per-item sd of d_i (pooled)."""
    (A, _), (B, _) = split_errors(rows_a), split_errors(rows_b)
    benches = [b for b in BENCHES if any(r["bench"] == b for r in A) and any(r["bench"] == b for r in B)]
    out = {}
    for cat in CATEGORIES:
        pairs = [pair_rows(A, B, b) for b in benches if BENCHES[b].category == cat]
        if not pairs:
            continue
        s = summarize_category(pairs, margin(cat))
        used = [p for p in pairs if p.bench in s.get("benches", [])]
        d = np.concatenate([p.b - p.a for p in used]) if used else np.array([])
        s["sd_item_diff"] = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
        s["margin"] = margin(cat)
        out[cat] = s
    return out


def bench_results(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """The trigger benches judged alone: summarize_category over one bench, with its category's margin."""
    (A, _), (B, _) = split_errors(rows_a), split_errors(rows_b)
    out = {}
    for b in BENCH_TRIGGERS:
        p = pair_rows(A, B, b)
        if len(p.ids) >= 100:
            s = summarize_category([p], margin(BENCHES[b].category))
            s["margin"] = margin(BENCHES[b].category)
            out[b] = s
    return out


def behaviour_flags(rows_a: list[dict], rows_b: list[dict]) -> list[str]:
    (A, _), (B, _) = split_errors(rows_a), split_errors(rows_b)
    flags = []
    for b in BENCHES:
        da, db = diagnostics(A, b), diagnostics(B, b)
        if not da or not db:
            continue
        if (db["truncated"] - da["truncated"]) * 100 >= FLAG_TRUNC_PT:
            flags.append(f"{b}: truncation {da['truncated']:.1%} -> {db['truncated']:.1%}")
        if (db["empty"] - da["empty"]) * 100 >= FLAG_EMPTY_PT:
            flags.append(f"{b}: empty answers {da['empty']:.1%} -> {db['empty']:.1%}")
        if db["channel_leak"] > FLAG_LEAK:
            flags.append(f"{b}: channel leak in LoRA answers {db['channel_leak']:.1%}")
        if b == "bfcl" and da.get("calls_per_item"):
            rel = abs(db["calls_per_item"] - da["calls_per_item"]) / da["calls_per_item"]
            if rel > FLAG_CALLS_REL:
                flags.append(f"bfcl: calls per item {da['calls_per_item']:.2f} -> {db['calls_per_item']:.2f}")
        # r3 (reporting only): runaways and items lost from the pairing
        ra = sum(1 for r in A if r["bench"] == b and r.get("runaway"))
        rb = sum(1 for r in B if r["bench"] == b and r.get("runaway"))
        if rb:
            flags.append(f"{b}: runaway rows base {ra}, LoRA {rb} (scored 0 if cut; see runaways)")
        dropped = pair_rows(A, B, b).dropped
        if dropped:
            flags.append(f"{b}: {dropped} item(s) dropped from the pairing (a seed missing on one side)")
    return flags


def runaway_rows(rows: list[dict]) -> list[dict]:
    """r3: the rows to audit by hand (bench, id, seed, finish, tokens, latency, raw score)."""
    return [{"bench": r["bench"], "id": r["id"], "seed": r["seed"], "model": r.get("model"),
             "finish_reason": r.get("finish_reason"), "completion_tokens": r.get("completion_tokens"),
             "latency_s": r.get("latency_s"), "score": r.get("score"), "score_raw": r.get("score_raw")}
            for r in rows if r.get("runaway")]


def decide(results: Path, efforts: list[str], primary: str, require_noise: bool = False) -> dict:
    legs = {}
    for e in efforts:
        a, b, nf = load_tag(results, f"base_{e}"), load_tag(results, f"lora_{e}"), load_tag(results, f"base_s3_{e}")
        need = ((f"base_{e}", a), (f"lora_{e}", b)) + (((f"base_s3_{e}", nf),) if require_noise else ())
        if not all(r for _, r in need):
            legs[e] = {"missing": [t for t, r in need if not r]}
            continue
        cats = category_results(a, b)
        noise = category_results(a, nf) if nf else {}
        for cat, s in cats.items():
            s["verdict_raw"] = s["verdict"]
            n = noise.get(cat)
            if n is None:
                s["noise_floor"] = "not run"
            else:
                ok = n.get("verdict") == "NO DROP" and abs(n.get("delta", 99)) < margin(cat) / 2
                s["noise_floor"] = {"delta": n.get("delta"), "verdict": n.get("verdict"), "ok": ok,
                                    "sd_item_diff": n.get("sd_item_diff")}
                if not ok and s["verdict"] in ("NO DROP", "SMALL DROP", "INCONCLUSIVE"):
                    s["verdict"] = "UNCALIBRATED"
        legs[e] = {"categories": cats, "benches": bench_results(a, b), "flags": behaviour_flags(a, b),
                   "runaways": {"base": runaway_rows(a), "lora": runaway_rows(b)}}
    reasons, call = [], "OK"
    for e, leg in legs.items():
        if "missing" in leg:
            reasons.append(f"{e}: missing results {leg['missing']}")
            call = "INCOMPLETE" if call == "OK" else call
            continue
        for cat in JURY_CATEGORIES:
            v = leg["categories"].get(cat, {}).get("verdict", "NO DATA")
            if v == "LARGE DROP" or (v == "CLEAR DROP" and e == primary):
                call = "BLOCK"
                reasons.append(f"{e}/{cat}: {v}")
            elif v == "CLEAR DROP":
                call = call if call == "BLOCK" else "MITIGATE"
                reasons.append(f"{e}/{cat}: {v} (secondary leg)")
            elif e == primary and v != "NO DROP":
                call = call if call in ("BLOCK",) else ("MITIGATE" if call != "INCOMPLETE" else call)
                reasons.append(f"{e}/{cat}: {v}")
        for bench, s in leg.get("benches", {}).items():
            v = s.get("verdict")
            if v == "LARGE DROP" or (v == "CLEAR DROP" and e == primary):
                call = "BLOCK"
                reasons.append(f"{e}/{bench} (trigger bench): {v}")
            elif v == "CLEAR DROP":
                call = call if call == "BLOCK" else ("MITIGATE" if call != "INCOMPLETE" else call)
                reasons.append(f"{e}/{bench} (trigger bench): {v} (secondary leg)")
    return {"rule_fixed_on": RULE_FIXED_ON, "primary": primary, "call": call, "reasons": reasons, "legs": legs}


def to_markdown(d: dict) -> str:
    L = [f"## General check decision: **{d['call']}**", "",
         f"Rule fixed {d['rule_fixed_on']} (geneval/decision.py docstring). Primary leg: `{d['primary']}`.", ""]
    if d["reasons"]:
        L += ["Reasons: " + "; ".join(d["reasons"]), ""]
    for e, leg in d["legs"].items():
        L += [f"### Leg `{e}`", ""]
        if "missing" in leg:
            L += [f"missing: {leg['missing']}", ""]
            continue
        L += ["| Category | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Noise floor (base vs base) | Verdict |",
              "|---|---:|---:|---|---:|---:|---|---|"]
        for cat, s in leg["categories"].items():
            star = "*" if cat in JURY_CATEGORIES else ""
            if s.get("n", 0) == 0:
                L.append(f"| {cat}{star} | 0 | | | | | | NO DATA |")
                continue
            nf = s["noise_floor"]
            nf_txt = nf if isinstance(nf, str) else f"{nf['delta']:+.1f} ({nf['verdict']})"
            L.append(f"| {cat}{star} | {s['n']} | {s['delta']:+.1f} | [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}] | "
                     f"{s['lower95_1s']:+.1f} | -{s['margin']:.1f} | {nf_txt} | **{s['verdict']}** |")
        for bench, s in (leg.get("benches") or {}).items():
            ci = f"[{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}]"
            L.append(f"| {bench} (trigger) | {s['n']} | {s['delta']:+.1f} | {ci} | "
                     f"{s['lower95_1s']:+.1f} | -{s['margin']:.1f} | | **{s['verdict']}** |")
        L += ["", "Behaviour flags: " + ("; ".join(leg["flags"]) if leg["flags"] else "none"), ""]
        rw = leg.get("runaways") or {}
        for side in ("base", "lora"):
            for r in rw.get(side, []):
                L.append(f"- runaway ({side}) {r['bench']} {r['id']} seed {r['seed']}: {r['finish_reason']}, "
                         f"{r['completion_tokens']} tokens, {r['latency_s']} s, score {r['score']} "
                         f"(raw {r['score_raw']})")
        if any(rw.get(s) for s in ("base", "lora")):
            L.append("")
    return "\n".join(L) + "\n"


# ---- power from the real item counts -------------------------------------------------------------------------
def category_sizes(tier: str) -> dict[str, int]:
    n = {}
    for b in benches_for(tier):
        if b.name == "aime2026":  # left out of the pooled math category (n < 100)
            continue
        n[b.category] = n.get(b.category, 0) + subset_size(b, tier)
    return n


def power_row(n: int, sd: float, m_pt: float, drop_pt: float = 3.0) -> dict:
    se = sd / math.sqrt(n) * 100  # points
    return {"se_pt": se,
            "p_no_drop_if_equal": _norm_cdf(m_pt / se - 1.645),          # true delta 0: lower bound clears -m
            "p_detect_drop": _norm_cdf(drop_pt / se - 1.96),               # true drop: CI wholly below 0
            "mdd80_pt": (1.96 + 0.8416) * se,                              # drop detected with 80% power
            "n_for_80_no_drop": math.ceil(((1.645 + 0.8416) * sd * 100 / m_pt) ** 2)}


def power_table(tier: str, sds: list[float], drop_pt: float = 3.0) -> str:
    sizes = category_sizes(tier)
    L = [f"Power with the real {tier}-tier item counts (3 seeds per item; sd(d_i) = sd of per-item seed-mean "
         f"differences; true drop for detection {drop_pt:g} pt)", "",
         "| Category | Items | Margin | sd(d_i) | SE (pt) | P(NO DROP if equal) | P(detect true drop) | "
         "Drop detected at 80% (pt) | Items for 80% NO DROP |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cat, n in sizes.items():
        for sd in sds:
            r = power_row(n, sd, margin(cat), drop_pt)
            L.append(f"| {cat} | {n} | {margin(cat):.0f} | {sd:.2f} | {r['se_pt']:.2f} | "
                     f"{r['p_no_drop_if_equal']:.2f} | {r['p_detect_drop']:.2f} | {r['mdd80_pt']:.1f} | "
                     f"{r['n_for_80_no_drop']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--efforts", default="default,low")
    ap.add_argument("--primary", default=None, help="primary leg (default: the first of --efforts)")
    ap.add_argument("--out", type=Path, default=None, help="path prefix for .md/.json (default <results>/decision)")
    ap.add_argument("--noise", action="store_true", help="require the base_s3_<e> noise-floor runs")
    ap.add_argument("--power", action="store_true", help="print the power table and exit")
    ap.add_argument("--tier", default="full")
    ap.add_argument("--sd", default="0.15,0.20,0.25,0.30")
    ap.add_argument("--drop", type=float, default=3.0)
    a = ap.parse_args(argv)
    if a.power:
        print(power_table(a.tier, [float(x) for x in a.sd.split(",")], a.drop))
        return
    if not a.results:
        ap.error("--results is required unless --power")
    efforts = [e.strip() for e in a.efforts.split(",") if e.strip()]
    d = decide(a.results, efforts, a.primary or efforts[0], require_noise=a.noise)
    md = to_markdown(d)
    print(md)
    prefix = a.out or a.results / "decision"
    prefix.with_suffix(".md").write_text(md)
    prefix.with_suffix(".json").write_text(json.dumps(d, indent=2, default=float))


if __name__ == "__main__":
    main()
