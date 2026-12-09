"""Answer oracle for the benchmark-aware stub server (stub_geneval.py). Test-only: it lets a CPU stub answer the real
benchmark requests right or wrong on purpose, so the whole pipeline (requests -> parsers -> scorers -> stats ->
decision) runs at real sizes without a GPU, and an injected drop must come out of the far end.

    python -m geneval.oracle --tier full --out /tmp/oracle.jsonl [--bench gsm8k ...]

Each line: {"key": sha256 of the request's messages (canonical JSON), "bench", "category", "kind", "spec"}.
The stub computes the same key from the request it receives (the messages survive the JSON round trip unchanged).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .config import BENCHES, benches_for
from .data import load_items
from .mock import _first_options


def messages_key(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


_BASE = ("Here is my response to the request, written with care. It covers the main points in a clear order and "
         "keeps the language simple. Each part follows from the one before it, and the ending sums it up.")


def _ifeval_candidates() -> list[str]:
    """Canned answers with different surface properties; the oracle keeps the first one the official checkers pass."""
    words = " ".join(["word"] * 420)
    return [_BASE, _BASE.lower(), _BASE.upper(), _BASE + "\n\nP.S. Thank you for reading.",
            '```json\n{"response": "' + _BASE + '"}\n```', "<<A short title>>\n\n" + _BASE,
            _BASE.replace(",", ""), "* point one\n* point two\n* point three",
            "Section 1\n" + _BASE + "\n\nSection 2\n" + _BASE, _BASE + " " + words,
            "\n\n***\n\n".join([_BASE] * 3), '"' + _BASE + '"']


def spec_for(bench, item) -> tuple[str, dict]:
    sc = bench.scorer
    if sc == "mcq":
        return "mcq", {"gold": item.gold, "n": int(item.meta.get("n_options") or 4),
                       "word": "Cevap" if bench.name == "global_mmlu_tr" else "Answer"}
    if sc in ("math_numeric", "math_symbolic"):
        return "boxed", {"gold": str(item.gold)}
    if sc in ("relaxed_acc", "anls"):
        return "short", {"gold": str(item.gold[0])}
    if sc in ("ifeval", "ifbench"):
        from .scorers.ifeval import check

        for text in _ifeval_candidates():
            try:
                if check(sc, item.gold, text)["score"] == 1.0:
                    return "ifeval", {"pass": text}
            except Exception:
                continue
        return "ifeval", {"pass": None}
    if sc == "bfcl":
        g = item.gold
        if not g["relevant"]:
            return "bfcl", {"relevant": False, "decoy": next(iter(g["name_map"]), None)}
        rev = {v: k for k, v in g["name_map"].items()}
        calls = []
        for gt in g["ground_truth"]:
            c = _first_options(gt)
            calls.append({"name": rev.get(c["name"], c["name"]), "arguments": c["arguments"]})
        return "bfcl", {"relevant": True, "calls": calls}
    raise ValueError(sc)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="full")
    ap.add_argument("--bench", action="append")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    names = [b for x in a.bench for b in x.split(",")] if a.bench else None
    n = 0
    with a.out.open("w") as f:
        for bench in benches_for(a.tier, names):
            for it in load_items(bench, a.tier):
                kind, spec = spec_for(bench, it)
                f.write(json.dumps({"key": messages_key(it.messages), "bench": bench.name, "category": bench.category,
                                    "kind": kind, "spec": spec}, ensure_ascii=False) + "\n")
                n += 1
    print(f"[oracle] {n} items -> {a.out}")


if __name__ == "__main__":
    main()
