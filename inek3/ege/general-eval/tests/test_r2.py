"""r2 checks: request bodies (CONTRACT v3), templates (hub vs Halo), the pre-registered decision rule, power."""

import json
from pathlib import Path

import pytest

from geneval import decision, run
from geneval.serving import general_request, gs

from geneval._paths import TEMPLATE_REL, halo_dir  # noqa: E402

_H = halo_dir(Path(__file__).parent)  # r3: was parents[4]/team-repos/halo-private; None -> the test skips
HALO_TEMPLATE = (_H if _H is not None else Path("/nonexistent-halo")) / TEMPLATE_REL
HUB_TEMPLATE = Path("/private/tmp/claude-501/s/393081859589/scratchpad/dl-glimmer-cfg/chat_template.jinja")
MSG = [{"role": "user", "content": "What is 2+2?"}]


def test_jury_default_sends_nothing():
    b = general_request("glimmer-base", MSG, max_tokens=None, seed=7, effort="default", sampling="jury")
    assert b == {"model": "glimmer-base", "messages": MSG, "seed": 7}


def test_explicit_low_has_card_sampling_and_effort():
    b = general_request("ecg-lora", MSG, max_tokens=8192, seed=1, effort="low")
    assert b["reasoning_effort"] == "low" and b["max_tokens"] == 8192
    assert (b["temperature"], b["top_p"], b["top_k"]) == (1.0, 0.95, 64) and b["min_p"] == 0.0
    assert "tools" not in b and "tool_choice" not in b


def test_tool_request_goes_through_contract_builder():
    tools = [{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object"}}}]
    b = general_request("glimmer-base", MSG, tools=tools, max_tokens=100, seed=1, effort="high")
    ref = gs.tool_request("glimmer-base", MSG, tools, reasoning_effort="high", max_tokens=100, seed=1,
                          sampling={**gs.CARD_SAMPLING, "min_p": 0.0, "repetition_penalty": 1.0})
    assert b == ref


def test_bad_effort_refused():
    with pytest.raises(ValueError):
        general_request("m", MSG, max_tokens=1, seed=1, effort="none")


def _render(path, **kw):
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    return env.from_string(path.read_text()).render(messages=MSG, add_generation_prompt=True,
                                                    bos_token="<|begin_of_text|>", **kw)


@pytest.mark.skipif(not (HALO_TEMPLATE.exists() and HUB_TEMPLATE.exists()), reason="templates not present")
def test_default_is_high_on_both_templates_and_hub_ignores_reasoning_effort():
    assert "Reasoning strength: high." in _render(HALO_TEMPLATE)
    assert "Reasoning strength: high." in _render(HUB_TEMPLATE)
    assert "Reasoning strength: low." in _render(HALO_TEMPLATE, reasoning_effort="low")
    # The hub template reads only reasoning_strength: a jury serving it without --chat-template gets "high" even if
    # it sends reasoning_effort, and its system block carries today's date (strftime_now) where training had none.
    assert "Reasoning strength: high." in _render(HUB_TEMPLATE, reasoning_effort="low")
    hub = _render(HUB_TEMPLATE, strftime_now=lambda f: "2026-12-14")
    assert "Current date: 2026-12-14." in hub and "Current date" not in _render(HALO_TEMPLATE)


def _mock(tmp, model, mode, seeds, offset, tag):
    run.main(["--model", model, "--mock", mode, "--bench", "gsm8k,bfcl,mmlu_pro,ifeval", "--tier", "quick",
              "--seeds", str(seeds), "--seed-offset", str(offset), "--tag", tag, "--out", str(tmp)])


@pytest.mark.skipif(not Path("/private/tmp/claude-501/s/393081859589/scratchpad/dl-r2-geneval-hf").exists(),
                    reason="needs the cached datasets")
def test_decision_blocks_a_real_drop_and_passes_noise(tmp_path):
    _mock(tmp_path, "base", "perfect", 2, 0, "base_default")
    _mock(tmp_path, "base", "perfect", 2, 2, "base_s3_default")
    _mock(tmp_path, "lora", "degrade", 2, 0, "lora_default")
    d = decision.decide(tmp_path, ["default"], "default")
    cats = d["legs"]["default"]["categories"]
    assert d["call"] == "BLOCK", d["reasons"]
    assert cats["math"]["verdict"] in ("CLEAR DROP", "LARGE DROP") and cats["math"]["noise_floor"]["ok"]
    md = decision.to_markdown(d)
    assert "BLOCK" in md and "| math" in md


def test_decision_missing_leg_is_incomplete(tmp_path):
    d = decision.decide(tmp_path, ["default"], "default")
    assert d["call"] == "INCOMPLETE"


def test_power_uses_real_counts():
    sizes = decision.category_sizes("full")
    assert sizes["instruction"] == 541 and sizes["tool"] == 2196 and sizes["math"] == 1319 + 500
    assert sizes["knowledge"] == 1400 + 1140 and sizes["vision"] == 847 + 1000
    r = decision.power_row(541, 0.25, 3.0)
    assert 0.8 < r["p_no_drop_if_equal"] < 0.95 and r["n_for_80_no_drop"] == 430
