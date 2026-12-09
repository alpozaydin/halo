"""Scorer registry. A scorer takes (Item, response dict) and returns a dict with at least "score" in [0, 1].

The response dict is what geneval.client records: content (the to=user answer only), reasoning (the to=self
channel), tool_calls ([{name, arguments}]), finish_reason, and token usage.
"""

from __future__ import annotations

from .basic import score_anls, score_math_numeric, score_math_symbolic, score_mcq, score_relaxed_acc
from .bfcl import score_bfcl
from .ifeval import score_ifbench, score_ifeval

SCORERS = {
    "ifeval": score_ifeval,
    "ifbench": score_ifbench,
    "mcq": score_mcq,
    "math_numeric": score_math_numeric,
    "math_symbolic": score_math_symbolic,
    "bfcl": score_bfcl,
    "relaxed_acc": score_relaxed_acc,
    "anls": score_anls,
}


# ---- r3 scorer bugfix (2026-12-08, after the pilot probe): runaway rows score 0 --------------------------------
# The 2026-12-08 probe scored LoRA IFEval row 3540 seed 1 at 1.0 although it looped for 65,413 tokens and hit the
# length cap (finish_reason "length", 1,141 s): the IFEval checks passed on the text that happened to be in the answer
# channel. A response that never finished is not an answer. From r3 on:
#   finish_reason "length" (cap reached) or "timeout" (client gave up, geneval.client) -> score 0, on EVERY bench and
#   for BOTH models; the scorer's own value is kept as score_raw.
# This is a scorer bugfix, not a rule change: geneval/decision.py's verdicts, margins (stats.CATEGORY_MARGIN_PT:
# 3 pt instruction, 2 pt otherwise) and ship call are untouched, and the same zero applies to base and LoRA.
# A finished answer longer than RUNAWAY_TOKENS is only FLAGGED (runaway=True), never zeroed: base legitimately used
# up to 15,765 tokens on MATH-500 in the probe. Rows written by r2 are re-scored the same way when read
# (apply_runaway_rule in geneval.compare.load_tag), so old results and new results agree.
RUNAWAY_TOKENS = 32768
ZERO_FINISH = ("length", "timeout")


def runaway_fields(finish_reason, completion_tokens, score_value) -> dict:
    zero = finish_reason in ZERO_FINISH
    runaway = zero or (completion_tokens or 0) > RUNAWAY_TOKENS
    out = {"runaway": bool(runaway)}
    if zero and score_value:
        out.update(score=0.0, score_raw=score_value, zeroed=finish_reason)
    return out


def apply_runaway_rule(row: dict) -> dict:
    """Re-score one stored row in place (idempotent): r2 rows lack the r3 fields."""
    if "score_raw" in row:  # already zeroed
        row.setdefault("runaway", True)
        return row
    row.update(runaway_fields(row.get("finish_reason"), row.get("completion_tokens"), row.get("score")))
    return row


def score(bench, item, response) -> dict:
    out = SCORERS[bench.scorer](item, response)
    # A response cut at max_tokens, or with an empty answer channel, is flagged: a LoRA that makes reasoning longer
    # or skips the answer shows up here before it shows up as a small accuracy delta. r3: a cut one also scores 0.
    out["truncated"] = response.get("finish_reason") in ZERO_FINISH
    out["empty_content"] = not (response.get("content") or "").strip() and not response.get("tool_calls")
    out["leak"] = any(tok in (response.get("content") or "") for tok in ("<|start|>", "to=self", "<|eom|>"))
    out.update(runaway_fields(response.get("finish_reason"), response.get("completion_tokens"), out["score"]))
    return out
