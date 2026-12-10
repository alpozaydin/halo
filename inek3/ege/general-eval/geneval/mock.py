"""Synthetic responses built from the gold answer, to test loaders, scorers, run and compare without a GPU.

Modes: perfect (right answer in the expected format), degrade (wrong on a fixed ~10% of items, plus seed noise on
another ~5%), empty (no content). IFEval/IFBench get a plain paragraph: their checkers decide.
"""

from __future__ import annotations

import hashlib
import json


def _frac(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _wrong(item, seed) -> bool:
    return _frac("wrong", item.bench, item.id) < 0.10 or _frac("noise", item.bench, item.id, seed) < 0.05


def _concrete(v):
    """A gold value with BFCL's per-key option lists resolved to their first non-empty option."""
    if isinstance(v, dict):
        out = {}
        for k, opts in v.items():
            vals = [o for o in (opts if isinstance(opts, list) else [opts]) if o != ""]
            if vals:
                out[k] = _concrete(vals[0])
        return out
    if isinstance(v, list):
        return [_concrete(x) for x in v]
    return v


def _first_options(gt_call: dict) -> dict:
    (name, params), = gt_call.items()
    args = {}
    for k, opts in params.items():
        vals = [o for o in opts if o != ""]
        if vals:
            args[k] = _concrete(vals[0])
    return {"name": name, "arguments": args}


def mock_response(item, mode: str, seed: int) -> dict:
    base = {"reasoning": "Let me think about this.", "tool_calls": [], "finish_reason": "stop",
            "prompt_tokens": 100, "completion_tokens": 50 + int(_frac(item.id, seed) * 400)}
    if mode == "empty":
        return {**base, "content": ""}
    wrong = mode == "degrade" and _wrong(item, seed)
    b = item.bench
    if b in ("ifeval", "ifbench"):
        content = "Here is a short answer to your request. It has two sentences."
    elif b in ("mmlu_pro", "gpqa_diamond", "mmmu_pro", "global_mmlu_tr"):
        letter = item.gold if not wrong else ("A" if item.gold != "A" else "B")
        word = "Cevap" if b == "global_mmlu_tr" else "Answer"
        content = f"Working through the options.\n{word}: {letter}"
    elif b in ("gsm8k", "aime2026"):
        val = item.gold if not wrong else str(int(float(item.gold)) + 1)
        content = f"So the result is \\boxed{{{val}}}."
    elif b == "math500":
        content = f"The answer is \\boxed{{{item.gold if not wrong else '0.12345'}}}."
    elif b in ("chartqa", "docvqa"):
        content = f"Answer: {item.gold[0] if not wrong else 'zzz-wrong'}"
    elif b == "bfcl":
        g = item.gold
        if not g["relevant"]:
            if wrong and g["name_map"]:  # calls a tool it should not have
                name = next(iter(g["name_map"]))
                return {**base, "content": "", "tool_calls": [{"name": name, "arguments": "{}"}]}
            return {**base, "content": "None of the tools fit this request."}
        if wrong:
            return {**base, "content": "I cannot call a tool for this."}
        rev = {v: k for k, v in g["name_map"].items()}
        calls = []
        for gt in g["ground_truth"]:
            c = _first_options(gt)
            calls.append({"name": rev.get(c["name"], c["name"]), "arguments": json.dumps(c["arguments"])})
        return {**base, "content": "", "tool_calls": calls, "finish_reason": "tool_calls"}
    else:
        content = "Answer: ?"
    return {**base, "content": content}
