"""IFEval and IFBench scoring with the official instruction checkers.

IFEval: the Google checkers vendored in geneval/vendor/ifeval (unchanged apart from imports).
IFBench: AllenAI's own checkers, imported from a clone of https://github.com/allenai/IFBench pinned to
IFBENCH_COMMIT, whose path is in $IFBENCH_DIR (it needs spacy + en_core_web_sm, emoji, syllapy; see run_modal.py).

The strict/loose logic follows evaluation_lib.py of both projects: strict checks the response as is; loose also
accepts it with the first and/or last line removed and/or '*' stripped. The headline is prompt-level strict
accuracy (every instruction of the prompt followed), as IFEval's paper and Glimmer's card (IFBench) report.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

IFBENCH_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"


@lru_cache(maxsize=None)
def _registry(kind: str):
    if kind == "ifeval":
        from ..vendor.ifeval import instructions_registry, instructions_util

        instructions_util.download_nltk_resources()
        return instructions_registry.INSTRUCTION_DICT
    if kind == "ifbench":
        path = os.environ.get("IFBENCH_DIR")
        if not path:
            raise RuntimeError(f"IFBench scoring needs $IFBENCH_DIR: a clone of allenai/IFBench at {IFBENCH_COMMIT}")
        if path not in sys.path:
            sys.path.insert(0, path)
        from ifbench import instructions_registry  # type: ignore

        return instructions_registry.INSTRUCTION_DICT
    raise ValueError(kind)


def _loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    first = "\n".join(r[1:]).strip()
    last = "\n".join(r[:-1]).strip()
    both = "\n".join(r[1:-1]).strip()
    return [response, response.replace("*", ""), first, last, both,
            first.replace("*", ""), last.replace("*", ""), both.replace("*", "")]


def check(kind: str, gold: dict, response: str) -> dict:
    registry = _registry(kind)
    strict, loose = [], []
    for idx, inst_id in enumerate(gold["instruction_id_list"]):
        raw_kwargs = gold["kwargs"][idx] or {}
        # IFEval's harness drops falsy kwargs; IFBench's drops only None. Keep each project's rule.
        kwargs = ({k: v for k, v in raw_kwargs.items() if v} if kind == "ifeval"
                  else {k: v for k, v in raw_kwargs.items() if v is not None})
        # HF rows store integer kwargs as float64 (IFBench "N": 3.0); the checkers compare with ints.
        kwargs = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in kwargs.items()}
        inst = registry[inst_id](inst_id)
        inst.build_description(**kwargs)
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=gold["prompt"])
        strict.append(bool(response.strip()) and bool(inst.check_following(response)))
        loose.append(any(v.strip() and inst.check_following(v) for v in _loose_variants(response)))
    return {
        "score": float(all(strict)),
        "prompt_strict": float(all(strict)),
        "prompt_loose": float(all(loose)),
        "inst_strict": strict,
        "inst_loose": loose,
    }


def score_ifeval(item, response) -> dict:
    return check("ifeval", item.gold, response.get("content") or "")


def score_ifbench(item, response) -> dict:
    return check("ifbench", item.gold, response.get("content") or "")
