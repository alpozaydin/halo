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


def score(bench, item, response) -> dict:
    out = SCORERS[bench.scorer](item, response)
    # A response cut at max_tokens, or with an empty answer channel, scores as given but is flagged: a LoRA that
    # makes reasoning longer or skips the answer shows up here before it shows up as a small accuracy delta.
    out["truncated"] = response.get("finish_reason") == "length"
    out["empty_content"] = not (response.get("content") or "").strip() and not response.get("tool_calls")
    out["leak"] = any(tok in (response.get("content") or "") for tok in ("<|start|>", "to=self", "<|eom|>"))
    return out
