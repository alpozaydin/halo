"""r3 (agent R) checks, CPU only, no Modal, no GPU:

  paths          the harness finds glimmer_serving and the Halo template from any copy (research or pushed layout)
  limit          stratified, deterministic --limit (synthetic strata + the real cached MMLU / MMLU-Pro / MATH / BFCL)
  runaway        length/timeout rows score 0 (scorer bugfix), long finished rows are only flagged, the 2026-12-08
                 probe's IFEval row 3540 is caught, the decision lists runaways and dropped items, margins unchanged
  client         a timeout is recorded once (not retried, not an error row); raw ids kept for runaway rows
  forced         agent F's forced-prefix / routing probe: request bodies, header ids against the real tokenizer, parsing
  runner         Alp's launch fixes, the image pin, several adapters, forced legs, heartbeat, the Modal app objects

    cd research/deep/r3/rerun/geneval-v3
    HF_HOME=<scratchpad>/dl-r2-geneval-hf HF_HUB_OFFLINE=1 GENEVAL_NET=1 python -I -m pytest -q tests/test_r3.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from geneval import _paths, decision, forced, run  # noqa: E402
from geneval.compare import load_tag  # noqa: E402
from geneval.config import BENCHES  # noqa: E402
from geneval.data import Item, LIMIT_STRATA, limit_items  # noqa: E402
from geneval.scorers import RUNAWAY_TOKENS, apply_runaway_rule, score  # noqa: E402
from geneval.stats import CATEGORY_MARGIN_PT  # noqa: E402

ROOT = _paths.project_root(HERE)
PROBE = ROOT / "research/deep/r3/data/geneval-probe" if ROOT else None
TOK_JSON = Path.home() / "Developer/halo-competition-backup/r2-data/dl-r2-glimmer-tok/tokenizer.json"
NET = os.environ.get("GENEVAL_NET") == "1"


# ---- paths -----------------------------------------------------------------------------------------------------
def test_paths_find_serving_and_halo_from_this_copy():
    assert _paths.serving_dir(HERE) is not None
    assert (_paths.serving_dir(HERE) / "glimmer_serving.py").exists()
    h = _paths.halo_dir(HERE, environ={})
    assert h is not None and (h / _paths.TEMPLATE_REL).exists()


def test_paths_pushed_layout_and_env_override(tmp_path):
    # halo-private ege/research layout: <repo>/jinja-templates/..., <repo>/inek3/ege/general-eval/geneval/,
    # <repo>/inek3/ege/research/serving-code/glimmer_serving.py
    repo = tmp_path / "halo-private"
    (repo / "jinja-templates/muse-glimmer").mkdir(parents=True)
    (repo / _paths.TEMPLATE_REL).write_text("{{ x }}")
    pkg = repo / "inek3/ege/general-eval/geneval"
    pkg.mkdir(parents=True)
    sc = repo / "inek3/ege/research/serving-code"
    sc.mkdir(parents=True)
    (sc / "glimmer_serving.py").write_text("")
    assert _paths.halo_dir(pkg, environ={}) == repo
    assert _paths.serving_dir(pkg, environ={}) == sc
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "glimmer_serving.py").write_text("")
    assert _paths.serving_dir(pkg, environ={"GLIMMER_SERVING_DIR": str(other)}) == other
    assert _paths.serving_dir(pkg, environ={"GLIMMER_SERVING_DIR": str(tmp_path / "missing")}) is None
    assert _paths.halo_dir(tmp_path / "nowhere", environ={}) is None


# ---- stratified --limit ------------------------------------------------------------------------------------------
def _items(bench, strata: dict[str, int], key="subject", extra=None):
    out = []
    for s, n in strata.items():
        for i in range(n):
            meta = {key: s, **(extra(i) if extra else {})}
            out.append(Item(bench, f"{s}-{i}", [], None, meta=meta))
    return out


def test_limit_spreads_over_strata_not_the_first_one():
    # the probe's failure: items grouped by stratum in sorted order, items[:20] = one stratum
    mmlu = _items("mmlu", {f"subj{k:02d}": 5 for k in range(57)})
    got = limit_items(mmlu, 20, "mmlu")
    assert len(got) == 20 and len({it.meta["subject"] for it in got}) == 20
    # with fewer slots than strata the strata are hash-ordered, not alphabetical
    assert sorted(it.meta["subject"] for it in got) != [f"subj{k:02d}" for k in range(20)]
    pro = _items("mmlu_pro", {f"cat{k}": 30 for k in range(14)}, key="category")
    got = limit_items(pro, 20, "mmlu_pro")
    counts = {}
    for it in got:
        counts[it.meta["category"]] = counts.get(it.meta["category"], 0) + 1
    assert len(counts) == 14 and max(counts.values()) - min(counts.values()) <= 1
    bfcl = _items("bfcl", {c: 50 for c in BENCHES["bfcl"].extra["categories"]}, key="category")
    got = limit_items(bfcl, 20, "bfcl")
    counts = {}
    for it in got:
        counts[it.meta["category"]] = counts.get(it.meta["category"], 0) + 1
    assert len(counts) == 8 and sorted(counts.values()) == [2, 2, 2, 2, 3, 3, 3, 3]


def test_limit_math_cycles_levels_inside_subjects():
    math = _items("math500", {f"s{k}": 25 for k in range(7)}, extra=lambda i: {"level": i % 5 + 1})
    got = limit_items(math, 35, "math500")
    assert LIMIT_STRATA["math500"] == ("subject", "level")
    by_subject: dict[str, set] = {}
    for it in got:
        by_subject.setdefault(it.meta["subject"], set()).add(it.meta["level"])
    assert len(by_subject) == 7 and all(len(v) == 5 for v in by_subject.values())  # 5 per subject, 5 levels


def test_limit_is_deterministic_and_seed_selects_a_slice():
    pro = _items("mmlu_pro", {f"cat{k}": 30 for k in range(14)}, key="category")
    a = [it.id for it in limit_items(pro, 20, "mmlu_pro")]
    b = [it.id for it in limit_items(list(reversed(pro)), 20, "mmlu_pro")]
    assert a == b  # the input order does not matter
    c = [it.id for it in limit_items(pro, 20, "mmlu_pro", limit_seed=1)]
    assert set(a) != set(c)
    assert limit_items(pro, 0, "mmlu_pro") == pro and len(limit_items(pro, 10_000, "mmlu_pro")) == len(pro)
    gsm = _items("gsm8k", {"all": 40})
    assert len(limit_items(gsm, 7, "gsm8k")) == 7  # unstratified bench: hash order


def test_run_limit_same_items_for_base_lora_and_noise_floor(tmp_path):
    common = ["--bench", "gsm8k", "--limit", "5", "--limit-seed", "3", "--out", str(tmp_path), "--mock", "perfect"]
    fake = _items("gsm8k", {"all": 40})
    for it in fake:
        it.gold = "1"
    orig = run.load_items
    run.load_items = lambda bench, tier: fake
    try:
        run.main(["--model", "base,lora", "--seeds", "2", "--tag-suffix", "_default", *common])
        run.main(["--model", "base", "--seeds", "2", "--seed-offset", "2", "--tag", "base_s3_default", *common])
    finally:
        run.load_items = orig
    ids = {}
    for tag in ("base_default", "lora_default", "base_s3_default"):
        rows = [json.loads(x) for x in (tmp_path / tag / "gsm8k.jsonl").open()]
        ids[tag] = {r["id"] for r in rows}
        assert all("t_done" in r for r in rows)
    assert ids["base_default"] == ids["lora_default"] == ids["base_s3_default"] and len(ids["base_default"]) == 5
    meta = json.loads((tmp_path / "base_default/meta.json").read_text())
    assert meta["limit_seed"] == 3 and sum(meta["limit_selection"]["gsm8k"].values()) == 5


@pytest.mark.skipif(not NET, reason="needs the cached datasets (GENEVAL_NET=1, HF_HOME)")
@pytest.mark.parametrize("name,key,min_strata,r2_strata", [("mmlu", "subject", 20, 4), ("mmlu_pro", "category", 14, 1),
                                                           ("math500", "subject", 7, None), ("bfcl", "category", 8, 1)])
def test_limit_on_real_quick_subsets(name, key, min_strata, r2_strata):
    from geneval.data import load_items

    items = load_items(BENCHES[name], "quick")
    got = limit_items(items, 20, name)
    strata = {it.meta[key] for it in got}
    assert len(got) == 20 and len(strata) == min(min_strata, 20)
    if r2_strata is not None:  # what r2's --limit took (items[:20]): the probe's defect, reproduced on real data
        assert len({it.meta[key] for it in items[:20]}) == r2_strata


# ---- runaway rule (scorer bugfix) ---------------------------------------------------------------------------------
def _ifeval_item():
    return Item("ifeval", "x", [], {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}],
                                    "prompt": "Write without commas."})


def test_length_scores_zero_and_keeps_raw():
    it = _ifeval_item()
    sc = score(BENCHES["ifeval"], it, {"content": "no commas here", "finish_reason": "length",
                                       "completion_tokens": 65413})
    assert sc["score"] == 0.0 and sc["score_raw"] == 1.0 and sc["zeroed"] == "length" and sc["runaway"]
    sc = score(BENCHES["ifeval"], it, {"content": "", "finish_reason": "timeout", "completion_tokens": None})
    assert sc["score"] == 0.0 and sc["runaway"] and sc["truncated"]
    sc = score(BENCHES["ifeval"], it, {"content": "no commas here", "finish_reason": "stop",
                                       "completion_tokens": RUNAWAY_TOKENS + 1})
    assert sc["score"] == 1.0 and sc["runaway"] and "score_raw" not in sc  # flagged, not zeroed
    sc = score(BENCHES["ifeval"], it, {"content": "no commas here", "finish_reason": "stop", "completion_tokens": 900})
    assert sc["score"] == 1.0 and not sc["runaway"]


def test_rule_is_idempotent_and_margins_frozen():
    r = {"bench": "ifeval", "finish_reason": "length", "completion_tokens": 10, "score": 1.0}
    apply_runaway_rule(r)
    apply_runaway_rule(r)
    assert r["score"] == 0.0 and r["score_raw"] == 1.0
    assert CATEGORY_MARGIN_PT == {"instruction": 3.0, "knowledge": 2.0, "math": 2.0, "tool": 2.0, "vision": 2.0,
                                  "multilingual": 3.0}
    assert (decision.FLAG_TRUNC_PT, decision.FLAG_EMPTY_PT, decision.FLAG_LEAK, decision.FLAG_CALLS_REL) == \
        (2.0, 1.0, 0.005, 0.10)


@pytest.mark.skipif(PROBE is None or not (PROBE / "lora_default/ifeval.jsonl").exists(), reason="probe rows absent")
def test_probe_row_3540_is_caught_and_decision_reports_it(tmp_path):
    lora = load_tag(PROBE, "lora_default")
    row = next(r for r in lora if r["bench"] == "ifeval" and r["id"] == "3540" and r["seed"] == 1)
    assert row["completion_tokens"] == 65413 and row["score"] == 0.0 and row["score_raw"] == 1.0
    ife = [r["score"] for r in lora if r["bench"] == "ifeval"]
    assert len(ife) == 60 and abs(sum(ife) / 60 - (0.8667 - 1 / 60)) < 0.01  # 0.867 -> 0.850
    d = decision.decide(PROBE, ["default"], "default")
    flags = d["legs"]["default"]["flags"]
    assert any(f.startswith("ifeval: runaway rows base 0, LoRA 1") for f in flags)
    assert any(f.startswith("bfcl: 2 item(s) dropped") for f in flags)  # simple_53 (2 seeds), simple_54 (1 seed)
    assert [(r["id"], r["seed"]) for r in d["legs"]["default"]["runaways"]["lora"]] == [("3540", 1)]
    # 20 items per bench < summarize_category's 100-item floor: a --limit 20 probe gives NO DATA, by design
    assert all(c["verdict"] == "NO DATA" for c in d["legs"]["default"]["categories"].values())
    assert "runaway (lora) ifeval 3540 seed 1" in decision.to_markdown(d)


# ---- client: timeouts and raw ids --------------------------------------------------------------------------------
def _client(handler, **kw):
    import httpx

    from geneval.client import VLLMClient

    c = VLLMClient("http://srv/v1", retries=3, **kw)
    c.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return c


def test_timeout_is_recorded_once_not_retried():
    import httpx

    calls = []

    def handler(req):
        calls.append(req.url.path)
        raise httpx.ReadTimeout("slow", request=req)

    out = asyncio.run(_client(handler).complete({"model": "m", "messages": []}))
    assert out["finish_reason"] == "timeout" and len(calls) == 1


def test_raw_ids_kept_for_runaway_rows_only():
    import httpx

    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        n = 40000 if body["model"] == "loop" else 50
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}, "finish_reason":
                                                     "length" if n > 1000 else "stop", "token_ids": list(range(n))}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": n}})

    c = _client(handler, raw_on_runaway=True)
    long = asyncio.run(c.complete({"model": "loop", "messages": []}))
    short = asyncio.run(c.complete({"model": "ok", "messages": []}))
    assert all(b["return_token_ids"] is True for b in seen)
    assert long["raw_ids"]["n"] == 40000 and len(long["raw_ids"]["tail"]) == 2000 and long["raw_ids"]["tail"][-1] == 39999
    assert "raw_ids" not in short


# ---- forced prefix / routing probe (agent F) ----------------------------------------------------------------------
def test_forced_bodies_and_parse():
    import httpx

    sent = {}

    def handler(req):
        body = json.loads(req.content)
        sent.setdefault(req.url.path, []).append(body)
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3] if "messages" in body else [9], "count": 3,
                                             "max_model_len": 65536})
        text = "2+3 is 5.<|eom|><|start|>assistant to=user<|message|>The sum is \\boxed{5}.<|eot|>"
        return httpx.Response(200, json={"choices": [{"text": text, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 6, "completion_tokens": 20}})

    item = Item("gsm8k", "7", [{"role": "user", "content": "2+3?"}], "5")
    c = _client(handler)
    out = asyncio.run(c.forced("ecg-lora", item, "self", effort="default", seed=11, sampling="jury",
                               max_tokens=None, max_model_len=65536))
    tok = sent["/tokenize"][0]
    assert "chat_template_kwargs" not in tok and tok["add_generation_prompt"] is True  # default leg: no effort sent
    comp = sent["/v1/completions"][0]
    assert comp["prompt"] == [1, 2, 3, 328, 19669, 200023] and comp["skip_special_tokens"] is False
    assert comp["max_tokens"] == 65536 - 6  # never vLLM's completions default of 16
    assert comp["temperature"] == 1.0 and comp["top_p"] == 0.95 and comp["top_k"] == 64 and comp["seed"] == 11
    assert comp["stop_token_ids"] == [200001, 200008]
    assert out["content"] == "The sum is \\boxed{5}." and out["reasoning"] == "2+3 is 5." and out["recipients"] == ["user"]
    assert score(BENCHES["gsm8k"], item, out)["score"] == 1.0
    # low leg: the effort reaches the template through chat_template_kwargs; tokenize is cached per (item, effort)
    asyncio.run(c.forced("ecg-lora", item, "user_direct", effort="low", seed=11, sampling="recommended",
                         max_tokens=16384, max_model_len=65536))
    assert sent["/tokenize"][1]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert sent["/tokenize"][2] == {"model": "ecg-lora", "prompt": "\\boxed{", "add_special_tokens": False}
    assert sent["/v1/completions"][1]["prompt"][-4:] == [328, 76976, 200023, 9]
    assert sent["/v1/completions"][1]["max_tokens"] == 16384


def test_route_probs_count_bpe_merged_tool_pieces():
    """Review 17 B1: tool names BPE-merge with "=" ("=get" 61320, "=find" 112202, "=list" 104084, "=default"
    183168). Every "=..." piece other than =self/=user is a tool route; nothing tool-like may fall into p_other."""
    import math

    top = {"=self": math.log(0.40), "=user": math.log(0.20), "=get": math.log(0.15), "=find": math.log(0.10),
           "=list": math.log(0.05), "=default": math.log(0.04), "=": math.log(0.01), " hello": math.log(0.03)}
    p = forced.route_probs({"logprobs": {"top_logprobs": [top]}})
    assert abs(p["p_self"] - 0.40) < 1e-9 and abs(p["p_user"] - 0.20) < 1e-9
    assert abs(p["p_tool"] - 0.35) < 1e-9 and abs(p["p_other"] - 0.05) < 1e-9
    assert p["top5"] == [["=self", 0.4], ["=user", 0.2], ["=get", 0.15], ["=find", 0.1], ["=list", 0.05]]
    assert [forced.route_class(x) for x in ("=self", "=user", "=get_weather", "self", "to")] == \
        ["self", "user", "tool", None, None]
    body = forced.completion_body("m", [1], "route", seed=1, sampling="jury", max_tokens=None, max_model_len=10)
    assert body["max_tokens"] == 1 and body["logprobs"] == 20 and "return_tokens_as_token_ids" not in body
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.0, 1.0, -1)  # greedy, unfiltered
    body = forced.completion_body("m", [1], "route", seed=1, sampling="recommended", max_tokens=None,
                                  max_model_len=10)
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.0, 1.0, -1)


def test_forced_refuses_images_and_parses_tool_calls():
    img = Item("chartqa", "1", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}},
                                                             {"type": "text", "text": "?"}]}], ["1"])
    with pytest.raises(ValueError):
        forced.tokenize_body("m", img, "default")
    text = ("Need the tool.<|eom|><|start|>assistant to=calc_density<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"calc_density\">\n<atem:parameter name=\"m\">6</atem:parameter>\n</atem:invoke>\n"
            "</atem:function_calls><|eot|>")
    out = forced.parse_continuation("self", text)
    assert out["tool_calls"] and out["tool_calls"][0]["name"] == "calc_density" and out["content"] == ""


@pytest.mark.skipif(not TOK_JSON.exists(), reason="offline Glimmer tokenizer absent")
def test_header_ids_match_the_real_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer.from_file(str(TOK_JSON))
    for mode, text in forced.HEADER_TEXT.items():
        assert tok.encode(text, add_special_tokens=False).ids == forced.HEADER_IDS[mode], mode
    for name, i in forced.ROUTE_IDS.items():
        assert tok.decode([i], skip_special_tokens=False) == {"self": "=self", "user": "=user", "tool": "="}[name]


def test_run_forced_mode_with_mock(tmp_path):
    fake = [Item("gsm8k", f"g{i}", [{"role": "user", "content": "q"}], "1") for i in range(4)]
    orig = run.load_items
    run.load_items = lambda bench, tier: fake
    try:
        run.main(["--model", "base,lora", "--seeds", "1", "--bench", "gsm8k", "--out", str(tmp_path), "--mock",
                  "perfect", "--force-prefix", "route", "--tag-suffix", "_default_froute"])
    finally:
        run.load_items = orig
    rows = [json.loads(x) for x in (tmp_path / "lora_default_froute/gsm8k.jsonl").open()]
    assert all(r["score"] is None and r["p_self"] == 0.9 for r in rows)
    assert load_tag(tmp_path, "lora_default_froute")  # loads; pair_rows skips score None


# ---- runner -------------------------------------------------------------------------------------------------------
import modal_geneval as mg  # noqa: E402


def test_image_pin_and_alp_fixes():
    assert mg.HALO_VLLM_IMAGE.endswith(":vllm-0.32.0-1.3.0")  # the release pin, not Alp's floating tag
    assert mg.image_ref() == mg.HALO_VLLM_IMAGE
    assert mg.image_ref("1") == mg.HALO_VLLM_IMAGE + "@" + mg.HALO_VLLM_DIGEST
    with pytest.raises(ValueError):
        mg.image_ref("sha256:short")
    assert mg.PIP_FLAGS == "--break-system-packages"
    assert mg.PYTHON_SYMLINK_CMD.startswith("command -v python >/dev/null 2>&1 ||")


def test_symlink_command_only_acts_when_python_is_missing(tmp_path):
    import shutil
    import subprocess

    bindir = tmp_path / "bin"
    bindir.mkdir()
    os.symlink(shutil.which("python3") or sys.executable, bindir / "python3")
    cmd = mg.PYTHON_SYMLINK_CMD.replace("/usr/local/bin/python", str(bindir / "python"))
    env = {"PATH": f"{bindir}:/bin:/usr/bin".replace(":/usr/bin", "")}  # no system python on PATH
    env["PATH"] = str(bindir) + ":/bin"
    subprocess.run(["/bin/bash", "-c", cmd], env=env, check=True)
    assert (bindir / "python").is_symlink()
    subprocess.run(["/bin/bash", "-c", cmd], env=env, check=True)  # second run: no-op, no error


def test_extra_loras_and_scales():
    argv = ["vllm", "serve", "m", "--enable-lora", "--max-lora-rank", "64", "--max-loras", "1", "--lora-modules",
            "ecg-lora=/a", "--host", "127.0.0.1"]
    names = mg.scaled_names([0.5, 0.75])
    assert names == [("ecg-lora-s050", "s050"), ("ecg-lora-s075", "s075")]
    out = mg.with_extra_loras(argv, [(n, f"/r/{t}") for n, t in names])
    i = out.index("--lora-modules")
    assert out[i + 1:i + 4] == ["ecg-lora=/a", "ecg-lora-s050=/r/s050", "ecg-lora-s075=/r/s075"]
    assert out[out.index("--max-loras") + 1] == "3" and out[-2:] == ["--host", "127.0.0.1"]
    assert mg.with_extra_loras(argv, []) == argv
    with pytest.raises(ValueError):
        mg.scaled_names([2.0])


def test_commands_extra_models_limit_seed_and_forced_legs():
    cmds = mg.harness_commands("u", "/r", ["default"], "quick", limit=20, limit_seed=4, noise_floor=True,
                               extra_models=["ecg-lora-s050"], runaway_cap=16384, raw_on_runaway=True, python="py")
    names = [n for n, _ in cmds]
    assert names == ["run base,lora,ecg-lora-s050 default", "run noise floor default", "compare default",
                     "compare ecg-lora-s050 default", "compare noise floor default", "decision"]
    for _, argv in cmds[:2]:  # every run gets the same selection
        assert argv[argv.index("--limit-seed") + 1] == "4" and argv[argv.index("--runaway-cap") + 1] == "16384"
        assert "--raw-on-runaway" in argv
    cmp = cmds[3][1]
    assert cmp[cmp.index("--b") + 1] == "ecg-lora-s050_default"
    fself = mg.harness_commands("u", "/r", ["default", "low"], "quick", force_prefix="self", python="py")
    assert [n for n, _ in fself] == ["run base,lora default", "run base,lora low", "compare default", "compare low"]
    run0 = fself[0][1]
    assert run0[run0.index("--tag-suffix") + 1] == "_default_fself" and "--force-prefix" in run0
    assert fself[2][1][fself[2][1].index("--a") + 1] == "base_default_fself"
    route = mg.harness_commands("u", "/r", ["default"], "quick", force_prefix="route", python="py")
    assert [n for n, _ in route] == ["run base,lora default"]
    with pytest.raises(ValueError):
        mg.harness_commands("u", "/r", ["default"], "quick", force_prefix="bogus")


def test_progress_snapshot(tmp_path):
    (tmp_path / "lora_default").mkdir()
    (tmp_path / "lora_default/bfcl.jsonl").write_text(json.dumps({"t_done": 100.5}) + "\n" +
                                                      json.dumps({"t_done": 200.0}) + "\n")
    snap = mg.progress_snapshot(str(tmp_path), "run base,lora default", now=lambda: 0)
    assert snap["rows"] == {"lora_default/bfcl.jsonl": 2} and snap["newest_row_t_done"] == 200.0
    assert snap["stage"] == "run base,lora default" and snap["time_utc"] == "1970-01-01T00:00:00Z"


def test_modal_objects_build_without_contacting_modal():
    modal = pytest.importorskip("modal")
    import importlib

    m = importlib.reload(mg)
    assert m.modal is not None
    for fn in ("geneval_job", "replay_job", "smoke", "main", "replay"):
        assert hasattr(m, fn), fn
    assert m._GS_LOCAL.exists() and (m._HALO_LOCAL / m.TEMPLATE_REL).exists()


# ---- replay (agent F's request 6) ---------------------------------------------------------------------------------
from geneval import replay as R  # noqa: E402


def test_mcq_replay_prompt_matches_the_eval_format():
    from geneval.data import mmlu_item

    p = R.mcq_prompt("mcq_arc", "Mercury_1", "Which gas do plants take in?",
                     {"text": ["Oxygen", "Carbon dioxide", "Helium", "Neon"], "label": ["A", "B", "C", "D"]})
    ev = mmlu_item({"question": "Which gas do plants take in?", "choices": ["Oxygen", "Carbon dioxide", "Helium",
                                                                          "Neon"], "answer": 1, "subject": "x"}, 0)
    assert p.messages[0]["content"] == ev.messages[0]["content"]  # same header, letters and "Answer: X" line
    assert R.mcq_stem(ev.messages[0]["content"]) == "Which gas do plants take in?"
    assert R.mcq_prompt("mcq_obqa", "1", "", {"text": ["a", "b"]}) is None


def test_stem_guard_drops_exact_eval_questions(monkeypatch):
    from geneval.data import mmlu_item

    ev = mmlu_item({"question": "Which gas do plants take in?", "choices": ["a", "b", "c", "d"], "answer": 1,
                    "subject": "x"}, 0)
    stems = R.eval_stem_index(("mmlu",), items_by_bench={"mmlu": [ev]})
    assert stems == {"which gas do plants take in"}
    rows = [R.mcq_prompt("mcq_arc", "dup", "Which gas do plants  take in?", {"text": ["x", "y"]}),
            R.mcq_prompt("mcq_arc", "ok", "Why is the sky blue?", {"text": ["x", "y"]})]
    monkeypatch.setitem(R.LOADERS, "mcq_arc", lambda src, offline, limit=None: iter(rows))
    st = {}
    got = R.select_prompts("mcq_arc", 2, 0, index=None, offline=True, stats=st, stems=stems)
    assert [p.id for p in got] == ["ok"] and st["stem_matches"] == 1


def test_keep_nocall_share():
    tool = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    ps = [R.Prompt("tool", str(i), [{"role": "user", "content": "q"}], tools=tool) for i in range(2000)]
    resp = {"finish_reason": "stop", "content": "No tool needed: it is 4.", "tool_calls": [], "prompt_tokens": 10,
            "completion_tokens": 10}
    assert all(R.reject_reason(p, resp, 4608) == "tool_no_call" for p in ps[:50])  # r2 default unchanged
    kept = [p for p in ps if R.reject_reason(p, resp, 4608, keep_nocall_share=0.2) is None]
    assert 0.17 < len(kept) / len(ps) < 0.23
    assert kept == [p for p in ps if R.reject_reason(p, resp, 4608, keep_nocall_share=0.2) is None]  # deterministic
    row = R.build_row(kept[0], "high", {**resp, "reasoning": "think"}, "glimmer-base")
    conv = json.loads(row["prompt"])
    assert conv[-1]["content"] == resp["content"] and "tool_calls" not in conv[-1] and json.loads(row["tools"]) == tool
    empty = {**resp, "content": ""}
    assert R.reject_reason(ps[0], empty, 4608, keep_nocall_share=1.0) == "tool_no_call"


def test_chat_route_probe_for_image_requests():
    import math

    body = forced.chat_route_body({"model": "ecg-lora", "messages": [], "max_tokens": 600, "seed": 1,
                                   "temperature": 1.0, "top_p": 0.95, "top_k": 64})
    assert body["max_tokens"] == 2 and body["top_logprobs"] == 20 and body["logprobs"] is True and body["seed"] == 1
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.0, 1.0, -1)
    assert "return_tokens_as_token_ids" not in body
    rep = {"choices": [{"logprobs": {"content": [
        {"token": " to", "logprob": -0.01, "top_logprobs": []},
        {"token": "=user", "logprob": math.log(0.7),
         "top_logprobs": [{"token": "=user", "logprob": math.log(0.7)},
                          {"token": "=self", "logprob": math.log(0.15)},
                          {"token": "=get", "logprob": math.log(0.1)}]}]}}]}
    p = forced.chat_route_probs(rep)
    assert p["route_ok"] and abs(p["p_user"] - 0.7) < 1e-9 and abs(p["p_self"] - 0.15) < 1e-9
    assert abs(p["p_tool"] - 0.1) < 1e-9 and p["top5"][0] == ["=user", 0.7]
    bad = {"choices": [{"logprobs": {"content": [{"token": "Hello"}, {"token": "x"}]}}]}
    assert forced.chat_route_probs(bad) == {"route_ok": False, "first_token": "Hello"}


def test_reuse_base_refuses_a_different_selection(tmp_path):
    old = tmp_path / "pilot123-quick"  # an r2 run: no run_config.json, r2's --limit selection
    (old / "base_default").mkdir(parents=True)
    cfg = mg.selection_config("quick", 20, 0)
    with pytest.raises(RuntimeError, match="selection differs"):
        mg.guard_run_dir(str(tmp_path / "new"), "/a", str(old), config=cfg)
    ok = tmp_path / "v3a"
    mg.guard_run_dir(str(ok), "/a", config=cfg)
    (ok / "base_default").mkdir()
    assert mg.guard_run_dir(str(tmp_path / "v3b"), "/b", str(ok), config=cfg) == ["base_default"]
    with pytest.raises(RuntimeError, match="selection differs"):  # another cap changes base scores
        mg.guard_run_dir(str(tmp_path / "v3c"), "/b", str(ok), config=mg.selection_config("quick", 20, 0, 16384))
    with pytest.raises(RuntimeError, match="was run with"):  # relaunch of a run-id with other options
        mg.guard_run_dir(str(ok), "/a", config=mg.selection_config("quick", 20, 1))


def _bfcl_density_item():
    from geneval.data import bfcl_item

    row = {"id": "simple_x", "question": [[{"role": "user", "content": "Density of 6 kg in 2 cubic metres?"}]],
           "function": [{"name": "calculate_density", "description": "Density of a substance.",
                         "parameters": {"type": "dict", "properties": {"mass": {"type": "integer"},
                                                                       "volume": {"type": "integer"},
                                                                       "unit": {"type": "string"}},
                                        "required": ["mass", "volume"]}}]}
    ans = {"id": "simple_x", "ground_truth": [{"calculate_density": {"mass": [6], "volume": [2],
                                                                     "unit": ["kg/m³", ""]}}]}
    return bfcl_item(row, ans, "simple")


def test_forced_bfcl_call_is_scored_like_the_chat_path():
    """A forced continuation's ATEM call (string-valued parameters) goes through score_bfcl's normal branch:
    extract_calls coerces "6" to 6 by the schema, so a right call scores 1 and a prose answer 0."""
    item = _bfcl_density_item()
    text = ("The user wants density.<|eom|><|start|>assistant to=calculate_density<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"calculate_density\">\n<atem:parameter name=\"mass\">6</atem:parameter>\n"
            "<atem:parameter name=\"volume\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>")
    resp = forced.completion_to_response("self", {"choices": [{"text": text, "finish_reason": "stop"}],
                                                  "usage": {"prompt_tokens": 9, "completion_tokens": 40}})
    assert resp["tool_calls"] == [{"name": "calculate_density", "arguments": {"mass": "6", "volume": "2"}}]
    sc = score(BENCHES["bfcl"], item, resp)
    assert sc["score"] == 1.0 and sc["coerced"] >= 2 and not sc["atem_fallback"]
    prose = forced.completion_to_response("user", {"choices": [{"text": "The density is 3 kg/m³.<|eot|>",
                                                                "finish_reason": "stop"}], "usage": {}})
    assert score(BENCHES["bfcl"], item, prose)["score"] == 0.0
    wrong = forced.completion_to_response("self", {"choices": [{"text": text.replace(">6<", ">7<"),
                                                                "finish_reason": "stop"}], "usage": {}})
    assert score(BENCHES["bfcl"], item, wrong)["score"] == 0.0


def test_ids_from_pairs_new_rows_with_an_old_folder(tmp_path):
    old = tmp_path / "old/base_default"
    old.mkdir(parents=True)
    (old / "gsm8k.jsonl").write_text("".join(json.dumps({"id": i, "seed": 0}) + "\n" for i in ("g3", "g7", "gone")))
    fake = [Item("gsm8k", f"g{i}", [{"role": "user", "content": "q"}], "1") for i in range(10)]
    orig = run.load_items
    run.load_items = lambda bench, tier: fake
    try:
        run.main(["--model", "lora", "--seeds", "1", "--bench", "gsm8k", "--out", str(tmp_path / "new"), "--mock",
                  "perfect", "--ids-from", str(old), "--limit", "5"])
    finally:
        run.load_items = orig
    rows = [json.loads(x) for x in (tmp_path / "new/lora/gsm8k.jsonl").open()]
    assert sorted(r["id"] for r in rows) == ["g3", "g7"]  # --ids-from wins over --limit; unknown ids are ignored
    meta = json.loads((tmp_path / "new/lora/meta.json").read_text())
    assert meta["limit_selection"]["gsm8k"] == {"ids_from": 2, "wanted": 3}
    cmds = mg.harness_commands("u", "/r", ["default"], "quick", limit=20, ids_from="/p/base_default", python="py",
                               force_prefix="self")
    assert "--ids-from" in cmds[0][1] and "--limit" not in cmds[0][1]
    assert mg.selection_config("quick", 20, 3, ids_from="/p")["limit"] is None


def test_connect_timeout_is_retried_not_scored():
    import httpx

    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("busy", request=req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    import geneval.client as C

    orig = C.asyncio.sleep

    async def nosleep(_):
        return None

    C.asyncio.sleep = nosleep
    try:
        out = asyncio.run(_client(handler).complete({"model": "m", "messages": []}))
    finally:
        C.asyncio.sleep = orig
    assert out["finish_reason"] == "stop" and len(calls) == 2


def test_route_through_the_client_keeps_top5_and_sends_greedy():
    import math

    import httpx

    sent = []

    def handler(req):
        body = json.loads(req.content)
        sent.append((req.url.path, body))
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2]})
        top = {"=find": math.log(0.6), "=self": math.log(0.3), "=user": math.log(0.1)}
        return httpx.Response(200, json={"choices": [{"text": "=find", "finish_reason": "length",
                                                      "logprobs": {"top_logprobs": [top]}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    item = Item("bfcl", "b1", [{"role": "user", "content": "find it"}], None)
    out = asyncio.run(_client(handler).forced("glimmer-base", item, "route", effort="default", seed=3,
                                              sampling="jury", max_tokens=None, max_model_len=65536))
    comp = sent[-1][1]
    assert comp["prompt"] == [1, 2, 328] and comp["temperature"] == 0.0 and comp["top_k"] == -1
    assert abs(out["p_tool"] - 0.6) < 1e-9 and out["top5"][0] == ["=find", 0.6] and abs(out["p_other"]) < 1e-9
    row = run._row(BENCHES["bfcl"], item, 0, "glimmer-base", out, {"score": None}, False)
    assert row["top5"][0] == ["=find", 0.6] and row["p_tool"] == out["p_tool"]
