"""BFCL v3 single-turn scoring: a simplified AST match in the spirit of BFCL's ast_checker.

What it checks, per category:
    simple, live_simple, multiple, live_multiple   exactly one call, the right function, the right arguments
    parallel, parallel_multiple                    as many calls as the ground truth, matched in any order
    irrelevance, live_irrelevance                  no call at all

Arguments: every ground-truth parameter whose possible values do not include "" is required; no argument outside
the ground truth is allowed; each given value must equal one of the possible values. Strings compare after BFCL's
normalisation (lower case, spaces and ,./-_*^ removed); an int is accepted where a float is expected; lists compare
in order.

Checked against BFCL's own checker (gorilla @6ea57973, bfcl_eval/eval_checker/ast_eval/ast_checker.py): the
required / unexpected / optional rules, string standardisation and int-for-float match it; the OpenAI type mapping
matches bfcl_eval/constants/type_mappings.py (GORILLA_TO_OPENAPI).

Differences from the official checker (kept identical for base and LoRA, so they cancel in the delta):
- No strict type check: an int-valued float (5.0) is accepted for an integer parameter.
- A possible-values list of [] on an optional parameter is read as "omit or leave empty". Rows where a REQUIRED
  parameter has [] or only "" can be passed by no answer under BFCL's rules; data.bfcl_unpassable drops those 3 rows.
- Arguments are first coerced to the schema's types. Glimmer's ATEM format writes scalars as bare text, so "5" for
  an integer is read as 5. The number of coercions is logged.
- If vLLM's muse_glimmer tool parser returns no tool_calls but the content holds an <atem:function_calls> block, the
  block is parsed here (logged as atem_fallback). Halo's Glimmer doc says no rollout has yet made a tool call
  through that parser, so both paths are measured.
Self-check: answers built from the ground truth score 2196/2196 on the full subset (geneval.mock, measured); the 3
ground-truth rows no answer can pass are left out at load (data.bfcl_unpassable).
"""

from __future__ import annotations

import json
import re
from typing import Any

_INVOKE = re.compile(r'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', re.DOTALL)
_PARAM = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)


def parse_atem(text: str) -> list[dict]:
    calls = []
    for name, body in _INVOKE.findall(text or ""):
        args = {k: v for k, v in _PARAM.findall(body)}
        calls.append({"name": name, "arguments": args})
    return calls


def _coerce(value: Any, schema: dict | None) -> tuple[Any, int]:
    """Coerce a value to its schema type; returns (value, number of coercions made)."""
    if not isinstance(schema, dict):
        return value, 0
    t = schema.get("type")
    n = 0
    if isinstance(value, str) and t in ("integer", "float", "number", "boolean", "array", "tuple", "dict", "object"):
        raw = value.strip()
        try:
            if t == "integer":
                value, n = int(raw), 1
            elif t in ("float", "number"):
                value, n = float(raw), 1
            elif t == "boolean" and raw.lower() in ("true", "false"):
                value, n = raw.lower() == "true", 1
            elif t in ("array", "tuple", "dict", "object"):
                value, n = json.loads(raw), 1
        except (ValueError, json.JSONDecodeError):
            pass
    if isinstance(value, list) and t in ("array", "tuple"):
        out = []
        for v in value:
            cv, k = _coerce(v, schema.get("items"))
            out.append(cv)
            n += k
        value = out
    elif isinstance(value, dict) and t in ("dict", "object"):
        props = schema.get("properties", {})
        out = {}
        for k2, v in value.items():
            cv, k = _coerce(v, props.get(k2))
            out[k2] = cv
            n += k
        value = out
    return value, n


def _norm_str(s: str) -> str:
    # BFCL's standardize_string: drop spaces and ,./-_*^, lower-case, ' -> "
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def _value_ok(given: Any, possible: list[Any]) -> bool:
    return any(_eq(given, p) for p in possible if p != "")


def _eq(given: Any, want: Any) -> bool:
    if isinstance(want, bool) or isinstance(given, bool):
        return isinstance(given, bool) and isinstance(want, bool) and given == want
    if isinstance(want, (int, float)):
        if isinstance(want, int) and isinstance(given, float) and not float(given).is_integer():
            return False
        return isinstance(given, (int, float)) and float(given) == float(want)
    if isinstance(want, str):
        return isinstance(given, str) and _norm_str(given) == _norm_str(want)
    if isinstance(want, list):
        return isinstance(given, list) and len(given) == len(want) and all(_eq(g, w) for g, w in zip(given, want))
    if isinstance(want, dict):
        # BFCL writes a dict's possible values per key as a list of options, "" marking an optional key.
        if not isinstance(given, dict):
            return False
        for k, opts in want.items():
            opts = opts if isinstance(opts, list) else [opts]
            if k not in given:
                if "" not in opts:
                    return False
                continue
            if not _value_ok(given[k], opts):
                return False
        return all(k in want for k in given)
    return given == want


def _call_ok(call: dict, gt: dict, name_map: dict, schemas: dict) -> bool:
    (gt_name, gt_params), = gt.items()
    if name_map.get(call["name"], call["name"]) != gt_name:
        return False
    args = call["arguments"]
    required = (schemas.get(call["name"]) or {}).get("required", [])
    if any(r not in args for r in required):  # BFCL: missing_required
        return False
    if any(k not in gt_params for k in args):  # BFCL: unexpected_param
        return False
    for p, possible in gt_params.items():
        if possible == []:  # BFCL writes [] for a list parameter that should stay empty or be left out
            if p in args and args[p] not in ([], None, ""):
                return False
            continue
        if p not in args:
            if "" not in possible:
                return False
            continue
        if not _value_ok(args[p], possible):
            return False
    return True


def _match_all(calls: list[dict], gts: list[dict], name_map: dict, schemas: dict) -> bool:
    if len(calls) != len(gts):
        return False
    used = [False] * len(calls)

    def assign(i: int) -> bool:  # backtracking: parallel sets are small
        if i == len(gts):
            return True
        for j, c in enumerate(calls):
            if not used[j] and _call_ok(c, gts[i], name_map, schemas):
                used[j] = True
                if assign(i + 1):
                    return True
                used[j] = False
        return False

    return assign(0)


def extract_calls(item, response) -> tuple[list[dict], dict]:
    info = {"atem_fallback": False, "bad_json_args": 0, "coerced": 0}
    raw = response.get("tool_calls") or []
    calls = []
    for tc in raw:
        args = tc.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                info["bad_json_args"] += 1
                args = {}
        calls.append({"name": tc.get("name", ""), "arguments": args or {}})
    if not calls and "<atem:invoke" in (response.get("content") or ""):
        calls = parse_atem(response["content"])
        info["atem_fallback"] = bool(calls)
    schemas = item.gold["schemas"]
    for c in calls:
        props = (schemas.get(c["name"]) or {}).get("properties", {})
        new = {}
        for k, v in c["arguments"].items():
            cv, n = _coerce(v, props.get(k))
            new[k] = cv
            info["coerced"] += n
        c["arguments"] = new
    return calls, info


def score_bfcl(item, response) -> dict:
    calls, info = extract_calls(item, response)
    gold = item.gold
    if not gold["relevant"]:
        ok = len(calls) == 0
    else:
        ok = _match_all(calls, gold["ground_truth"], gold["name_map"], gold["schemas"])
    return {"score": float(ok), "n_calls": len(calls), "parsed": calls,
            "parse_fail": bool(gold["relevant"]) and not calls, **info}
