"""The 2026-12-09 amendment: MATH-500 and BFCL are judged alone as well as inside their categories."""
import json

import numpy as np

from geneval import decision


def _write(root, tag, bench_scores):
    (root / tag).mkdir(parents=True)
    with open(root / tag / "rows.jsonl", "w") as f:
        for bench, scores in bench_scores.items():
            for i, s in enumerate(scores):
                f.write(json.dumps({"bench": bench, "id": f"{bench}-{i}", "seed": 0, "score": float(s),
                                    "finish_reason": "stop", "completion_tokens": 200, "content": "x"}) + "\n")


def _scores(n, p, rng):
    return (rng.random(n) < p).astype(float)


def test_math500_drop_blocks_although_math_is_pooled(tmp_path):
    rng = np.random.default_rng(0)
    gsm_base = _scores(1319, 0.93, rng)
    math_base = _scores(500, 0.93, rng)
    math_lora = math_base.copy()
    math_lora[np.flatnonzero(math_lora)[:22]] = 0.0  # -4.4 points on MATH-500, about -1.2 on the pooled category
    _write(tmp_path, "base_default", {"gsm8k": gsm_base, "math500": math_base})
    _write(tmp_path, "lora_default", {"gsm8k": gsm_base, "math500": math_lora})
    d = decision.decide(tmp_path, ["default"], "default")
    leg = d["legs"]["default"]
    assert leg["benches"]["math500"]["verdict"] in ("CLEAR DROP", "LARGE DROP")
    assert leg["categories"]["math"]["verdict"] not in ("CLEAR DROP", "LARGE DROP")  # the pooled category hides it
    assert d["call"] == "BLOCK", d["reasons"]
    assert any("math500 (trigger bench)" in r for r in d["reasons"])
    assert "math500 (trigger)" in decision.to_markdown(d)


def test_no_trigger_when_the_bench_holds(tmp_path):
    rng = np.random.default_rng(1)
    math_base = _scores(500, 0.93, rng)
    _write(tmp_path, "base_default", {"math500": math_base})
    _write(tmp_path, "lora_default", {"math500": math_base})
    d = decision.decide(tmp_path, ["default"], "default")
    assert d["legs"]["default"]["benches"]["math500"]["verdict"] == "NO DROP"
    assert not any("trigger bench" in r for r in d["reasons"])
