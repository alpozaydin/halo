"""Statistics on synthetic rows (offline) and the run -> compare pipeline on mock answers (network for the data)."""

import json
import os

import numpy as np
import pytest

from geneval.stats import mcnemar_exact, pair_rows, summarize, summarize_category, verdict


def rows(tag, bench, scores):  # scores: {item_id: [seed scores]}
    return [{"bench": bench, "id": i, "seed": s, "score": v, "model": tag}
            for i, vs in scores.items() for s, v in enumerate(vs)]


def test_pairing_averages_seeds_and_drops_incomplete():
    a = rows("a", "x", {"1": [1, 1, 0], "2": [0, 0, 0], "3": [1, 1, 1]})
    b = rows("b", "x", {"1": [1, 0, 0], "2": [0, 0, 1], "3": [1, 1]})  # item 3 lacks a seed on B
    p = pair_rows(a, b, "x")
    assert p.ids == ["1", "2"] and p.dropped == 1
    assert np.allclose(p.a, [2 / 3, 0]) and np.allclose(p.b, [1 / 3, 1 / 3])


def test_verdicts():
    assert verdict(-0.2, -1.5, 1.0, 2.0) == "NO DROP"
    assert verdict(-0.5, -2.5, 1.5, 2.0) == "INCONCLUSIVE"
    assert verdict(-3.0, -4.5, -1.2, 2.0) == "CLEAR DROP"
    assert verdict(-8.0, -10.0, -6.0, 2.0) == "LARGE DROP"
    assert verdict(-1.4, -2.6, -0.01, 3.0) == "SMALL DROP"  # r2: significant but within the margin


def test_bootstrap_detects_a_real_drop_and_clears_a_null():
    rng = np.random.default_rng(0)
    n = 1500
    q = rng.beta(0.8, 0.2, n)
    base = {str(i): list(rng.binomial(1, q[i], 3).astype(float)) for i in range(n)}
    same = {str(i): list(rng.binomial(1, q[i], 3).astype(float)) for i in range(n)}
    worse = {str(i): list(rng.binomial(1, max(q[i] - 0.06, 0), 3).astype(float)) for i in range(n)}
    null = summarize(pair_rows(rows("a", "x", base), rows("b", "x", same), "x"), 2.0)
    drop = summarize(pair_rows(rows("a", "x", base), rows("b", "x", worse), "x"), 2.0)
    assert null["verdict"] == "NO DROP" and abs(null["delta"]) < 1.5
    assert drop["verdict"] in ("CLEAR DROP", "LARGE DROP") and drop["ci95"][1] < 0


def test_category_pooling_leaves_out_tiny_sets():
    big = {str(i): [1.0, 1.0, 1.0] for i in range(200)}
    tiny = {str(i): [1.0, 1.0, 1.0] for i in range(30)}
    tiny_b = {str(i): [0.0, 0.0, 0.0] for i in range(30)}
    p1 = pair_rows(rows("a", "big", big), rows("b", "big", big), "big")
    p2 = pair_rows(rows("a", "tiny", tiny), rows("b", "tiny", tiny_b), "tiny")
    s = summarize_category([p1, p2], 2.0)
    assert s["benches"] == ["big"] and s["left_out"] == ["tiny"] and s["delta"] == 0.0


def test_mcnemar():
    a = np.array([1] * 20 + [0] * 5)
    b = np.array([0] * 15 + [1] * 5 + [0] * 5)
    r = mcnemar_exact(a, b)
    assert r["base_only"] == 15 and r["lora_only"] == 0 and r["p"] < 0.001


@pytest.mark.skipif(os.environ.get("GENEVAL_NET") != "1", reason="needs the datasets (GENEVAL_NET=1)")
def test_run_and_compare_on_mock(tmp_path):
    from geneval import compare, run

    out = tmp_path / "res"
    common = ["--tier", "quick", "--bench", "gsm8k,bfcl", "--limit", "60", "--seeds", "3", "--out", str(out)]
    run.main(["--model", "base", "--mock", "perfect", "--tag", "base", *common])
    run.main(["--model", "lora", "--mock", "degrade", "--tag", "lora", *common])
    run.main(["--model", "lora", "--seeds", "3", "--mock", "degrade", "--tag", "lora", *common[:-4], "--out",
              str(out)])  # resume: nothing left to do, no duplicate rows
    lines = (out / "lora" / "gsm8k.jsonl").read_text().splitlines()
    assert len(lines) == 60 * 3
    compare.main(["--a", "base", "--b", "lora", "--results", str(out)])
    res = json.loads((out / "compare_base_lora.json").read_text())
    assert res["per_bench"]["gsm8k"]["base"] == 100.0 and res["per_bench"]["gsm8k"]["delta"] < 0
    assert res["per_bench"]["bfcl"]["base"] == 100.0
