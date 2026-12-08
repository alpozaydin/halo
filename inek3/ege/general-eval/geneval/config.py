"""Benchmark registry and serving defaults.

Every dataset is loaded by Hub id at a pinned commit (revision), never vendored: several licences (GPL-3.0,
CC-BY-NC-SA, gated CC-BY) do not fit an Apache-2.0 fork. Subsets are chosen deterministically from the item id
(see data.select_subset), so the same items are scored for every model and every seed.

Tiers:
    quick  every candidate checkpoint (about a quarter of the tokens of full)
    full   the final base-vs-LoRA comparison that goes into the writeup
    anchor small sets whose numbers Glimmer's model card reports; they check that our serving reproduces the card
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# --- Model and serving -----------------------------------------------------------------------------------------
BASE_MODEL_ID = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"  # the revision Halo's Glimmer recipes pin

# Served names. `--model base` / `--model lora` map to these; any other value is sent as-is (e.g. a scaled adapter).
SERVED_NAMES = {
    "base": os.environ.get("GENEVAL_BASE_NAME", "glimmer-base"),
    "lora": os.environ.get("GENEVAL_LORA_NAME", "ecg-lora"),
}

# Sampling presets and efforts come from r2-serving's contract (geneval/serving.py wraps glimmer_serving.py):
# card sampling temperature 1.0, top_p 0.95, top_k 64, plus min_p 0 and repetition_penalty 1 stated explicitly.
from .serving import EFFORTS, SAMPLING  # noqa: E402

DEFAULT_SAMPLING = "recommended"
# "high" is what the template writes when nothing is sent (Halo jinja:79, hub chat_template.jinja:84), so "high" and
# "default" render the same prompt. The ECG rows train at "low" (inek3/ecg/report.py:27). The r2 runner checks both.
DEFAULT_REASONING_EFFORT = "high"

CATEGORIES = ("instruction", "knowledge", "math", "tool", "vision", "multilingual")
# The jury's private check covers these four (Post-training page, "What we do with your submission", step 4).
JURY_CATEGORIES = ("instruction", "knowledge", "math", "tool")


@dataclass(frozen=True)
class Bench:
    name: str
    category: str
    hf_id: str
    revision: str
    config: str | None
    split: str
    n_total: int  # rows in the split at the pinned revision; checked 2026-12-08 by loading (text sets, BFCL) or the
    #               datasets-server /size API (vision, Global-MMLU). GPQA-Diamond's 198 is not re-counted (gated).
    n_quick: int  # 0 = not in the quick tier
    n_full: int
    max_tokens: int
    scorer: str
    licence: str
    anchor: bool = False  # Glimmer's card reports this benchmark
    optional: bool = False  # needs a login or extra install; skipped unless named with --bench
    extra: dict = field(default_factory=dict)


BENCHES: dict[str, Bench] = {
    b.name: b
    for b in [
        # ---- instruction following -------------------------------------------------------------------------
        Bench("ifeval", "instruction", "google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", None, "train",
              541, 300, 541, 16384, "ifeval", "apache-2.0"),
        Bench("ifbench", "instruction", "allenai/IFBench_test", "ed7c12452594b7028b15807b86d3938150b663ae", None,
              "train", 300, 0, 300, 16384, "ifbench", "none on HF card; code Apache-2.0", anchor=True, optional=True,
              extra={"code": "https://github.com/allenai/IFBench", "env": "IFBENCH_DIR"}),
        # ---- knowledge -------------------------------------------------------------------------------------------
        Bench("mmlu_pro", "knowledge", "TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", None, "test",
              12032, 420, 1400, 16384, "mcq", "mit", extra={"stratify": "category"}),
        # MMLU (EVAL-PLAN.md §6 names it): 57 subjects; quick 5 / full 20 per subject.
        Bench("mmlu", "knowledge", "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all", "test",
              14042, 285, 1140, 16384, "mcq", "mit", extra={"stratify": "subject", "parquet": "all/test-"}),
        Bench("gpqa_diamond", "knowledge", "Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6",
              "gpqa_diamond", "train", 198, 0, 198, 32768, "mcq", "cc-by-4.0 (gated)", anchor=True, optional=True),
        # ---- math ------------------------------------------------------------------------------------------------
        Bench("gsm8k", "math", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", "test",
              1319, 400, 1319, 8192, "math_numeric", "mit"),
        Bench("math500", "math", "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", None, "test",
              500, 250, 500, 24576, "math_symbolic", "none on HF card (MATH: MIT)"),
        Bench("aime2026", "math", "MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", None, "train",
              30, 0, 30, 49152, "math_numeric", "cc-by-nc-sa-4.0", anchor=True),
        # ---- tool use --------------------------------------------------------------------------------------------
        Bench("bfcl", "tool", "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
              "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda", None, "-", 3430, 400, 2196, 8192, "bfcl", "apache-2.0",
              extra={"categories": {  # BFCL v3 single-turn AST categories: (quick, full)
                  "simple": (50, 400), "multiple": (50, 200), "parallel": (50, 200), "parallel_multiple": (50, 200),
                  "irrelevance": (50, 240), "live_simple": (50, 256), "live_multiple": (50, 400),
                  "live_irrelevance": (50, 300)}}),
        # ---- vision (not in the jury's check; our LoRA trains on images, so we watch it) --------------------------
        Bench("mmmu_pro", "vision", "MMMU/MMMU_Pro", "0d7426df4ccb3d8704a992fe6850abee7c262127",
              "standard (10 options)", "test", 1730, 300, 800, 16384, "mcq", "apache-2.0", anchor=True, optional=True,
              extra={"parquet": "standard (10 options)/test-"}),
        Bench("chartqa", "vision", "HuggingFaceM4/ChartQA", "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5", None, "test",
              2500, 300, 1000, 8192, "relaxed_acc", "gpl-3.0", extra={"parquet": "data/test-"}),
        # MMMU validation: the vision set Alp's EVAL-PLAN.md §6 names ("MMMU-val"). 900 rows over 30 subject configs;
        # the 847 multiple-choice rows are kept (open-ended rows have no fixed option list). 341 MB of parquet.
        Bench("mmmu_val", "vision", "MMMU/MMMU", "876ce5cb130f7f7e290ce4d9984357737d4db5cf", None, "validation",
              847, 300, 847, 16384, "mcq", "apache-2.0", extra={"parquet": "/validation-", "mc_only": True}),
        Bench("docvqa", "vision", "lmms-lab-encoder/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e", "DocVQA",
              "validation", 5349, 300, 1000, 8192, "anls", "apache-2.0 on HF card (DocVQA: research terms)",
              optional=True, extra={"parquet": "DocVQA/validation-"}),
        # ---- multilingual (optional; Turkish) ----------------------------------------------------------------------
        Bench("global_mmlu_tr", "multilingual", "CohereLabs/Global-MMLU", "0e619dbeb34206cd48705a1a0ea7fb21cae09993",
              "tr", "test", 14042, 0, 500, 16384, "mcq", "apache-2.0", optional=True),
    ]
}


def benches_for(tier: str, names: list[str] | None = None) -> list[Bench]:
    """The benchmarks a tier runs. Named benches run whatever their tier sizes say (optional ones included)."""
    if names:
        unknown = [n for n in names if n not in BENCHES]
        if unknown:
            raise SystemExit(f"unknown bench {unknown}; known: {sorted(BENCHES)}")
        return [BENCHES[n] for n in names]
    if tier == "quick":
        return [b for b in BENCHES.values() if b.n_quick > 0 and not b.optional]
    if tier == "full":
        return [b for b in BENCHES.values() if not b.optional]
    if tier == "anchor":
        return [b for b in BENCHES.values() if b.anchor and not b.optional]
    raise SystemExit(f"unknown tier {tier!r}")


def subset_size(bench: Bench, tier: str) -> int:
    if tier == "quick":
        return bench.n_quick or bench.n_full
    return bench.n_full
