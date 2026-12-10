"""Self-replay generator (geneval.replay): selection, filters, row format, rendering with Halo's template, the
concatenation with ECG rows, and an end-to-end run against r2-serving's stub. Offline: the source files must already
be in the HF cache (HF_HOME); tests that need a missing file are skipped.

    HF_HOME=<cache> python -I -m pytest -q -p no:cacheprovider tests/test_replay.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.abc
import importlib.machinery
import json
import socket
import sys
import threading
import time
import types
from argparse import Namespace
from pathlib import Path

import pytest

from geneval import replay as R

from geneval._paths import serving_dir  # noqa: E402

# r3: was parents[4] (skipped silently in any other copy). Resolved from any layout; None -> the tests skip.
from geneval._paths import halo_dir  # noqa: E402

_H = halo_dir(Path(__file__).parent)
_S = serving_dir(Path(__file__).parent)
HALO = _H if _H is not None else Path("/nonexistent-halo")
TEMPLATE = HALO / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
STUB_DIR = _S if _S is not None else Path("/nonexistent-r2-serving")
need_halo = pytest.mark.skipif(not TEMPLATE.exists(), reason="Halo fork (template) not found")


def _cached(source: str) -> bool:
    if source == "chat":
        return False  # streamed from the Hub: not an offline test
    try:
        for f in R.SOURCES[source].files:
            R._hf(R.SOURCES[source], f, offline=True)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------
def test_quotas_and_effort_spread():
    assert R.quotas(200, R.parse_shares("a=0.15,b=0.2,c=0.2,d=0.3,e=0.15")) == {"a": 30, "b": 40, "c": 40, "d": 60,
                                                                              "e": 30}
    assert sum(R.quotas(7, {"x": 1 / 3, "y": 1 / 3, "z": 1 / 3}).values()) == 7
    ps = [R.Prompt("s", str(i), []) for i in range(100)]
    lv = R.assign_efforts(ps, {"high": 0.7, "low": 0.3})
    for k in (10, 33, 100):  # every prefix holds each level within one row of its share
        highs = sum(lv[p.id] == "high" for p in ps[:k])
        assert abs(highs - 0.7 * k) <= 1


def test_strip_constraint_and_tools_parse():
    user = ("The response must contain at least 8 placeholders represented by square brackets, such as [address]. "
            "Write a poem about rain.")
    c = "The response must contain at least {N} placeholders represented by square brackets, such as [address]."
    assert R._strip_constraint(user, c).strip() == "Write a poem about rain."
    sysmsg = ('You are given functions within <tools> </tools> XML tags.\n<tools>\n[{"type": "function", "function": '
              '{"name": "get_x", "description": "d", "parameters": {"type": "object", "properties": {"a": '
              '{"type": "string"}}, "required": ["a"]}}}]\n</tools>\nUse <tool_call> tags.')
    tools = R.parse_hermes_tools(sysmsg)
    assert tools and tools[0]["function"]["name"] == "get_x" and tools[0]["type"] == "function"
    assert R.parse_hermes_tools(sysmsg.replace("get_x", "ns.get_x")) is None  # '.' would split into a namespace


@pytest.mark.skipif(not _cached("tool"), reason="hermes func-calling-singleturn.json not cached")
def test_hermes_rows_drop_the_system_turn():
    ps = list(R.load_tool(R.SOURCES["tool"], True))
    assert len(ps) > 1500
    assert all(p.messages[0]["role"] == "user" and len(p.messages) == 1 and p.tools for p in ps)


def test_contamination_guard_on_synthetic_index():
    idx = R.ngrams("a farmer has seventeen sheep and all but nine run away how many sheep are left now")
    st: dict = {}
    pool = [R.Prompt("gsm8k", "x", [], check_text="Question: a farmer has seventeen sheep and all but nine run away "
                                                 "how many sheep are left now?"),
            R.Prompt("gsm8k", "y", [], check_text="something entirely different about trains and apples today ok")]
    R.LOADERS["_t"] = lambda src, off, lim: iter(pool)
    R.SOURCES["_t"] = R.Source("_t", "-", "-", (), "-", "-")
    try:
        out = R.select_prompts("_t", 2, 0, idx, True, st, 1.0)
    finally:
        R.LOADERS.pop("_t"), R.SOURCES.pop("_t")
    assert [p.id for p in out] == ["y"] and st["contaminated_skipped"] == 1


# ---------------------------------------------------------------------------------------------------------------
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                           "days": {"type": "integer"}},
                                                          "required": ["city"]}}}]


def _resp(**kw):
    base = {"content": "The answer is \\boxed{4}.", "reasoning": "2 + 2 = 4", "tool_calls": [], "finish_reason": "stop",
            "prompt_tokens": 120, "completion_tokens": 30, "reasoning_tokens": 8}
    return {**base, **kw}


def _ecg_row():
    """As inek3/ecg/build_dataset.py:73-97 builds it (fake image path, no rendering of the image itself)."""
    conv = [{"role": "user", "content": [{"type": "image", "image": "/mnt/halo/ecg/pilot/images/train/clean/1.jpg"},
                                         {"type": "text", "text": "Read this 12-lead ECG. ..."}]},
            {"role": "assistant", "content": "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\n"
                                             "CD: no\nHYP: no\n\\boxed{NORM}"}]
    return {"prompt": json.dumps(conv), "reasoning_effort": "low", "ecg_id": 1, "patient_id": 7, "fold": 1,
            "variant": "clean", "superclasses": ["NORM"], "rhythms": ["SR"], "heart_rate": None, "age": 50.0,
            "sex": 0, "device": "x", "noisy": False, "pacemaker": False}


def test_reject_reasons():
    p = R.Prompt("gsm8k", "1", [{"role": "user", "content": "q"}])
    t = R.Prompt("tool", "2", [{"role": "user", "content": "q"}], tools=TOOLS)
    assert R.reject_reason(p, _resp(), 4608) is None
    assert R.reject_reason(p, _resp(finish_reason="length"), 4608) == "length_capped"
    assert R.reject_reason(p, _resp(completion_tokens=4500), 4608) == "over_max_length"
    assert R.reject_reason(p, _resp(content=" "), 4608) == "empty_content"
    assert R.reject_reason(p, _resp(content="x<|start|>assistant to=self"), 4608) == "channel_leak"
    assert R.reject_reason(t, _resp(content="prose"), 4608) == "tool_no_call"
    assert R.reject_reason(t, _resp(tool_calls=[{"name": "get_weather", "arguments": "{bad"}]), 4608) == \
        "tool_args_not_json"
    assert R.reject_reason(t, _resp(tool_calls=[{"name": "nope", "arguments": {}}]), 4608) == "tool_unknown_name"
    assert R.reject_reason(t, _resp(tool_calls=[{"name": "get_weather", "arguments": {"city": "Ankara"}}]), 4608) is None


@need_halo
def test_rows_render_with_halos_template():
    p = R.Prompt("gsm8k", "1", [{"role": "user", "content": "What is 2+2?"}])
    row = R.build_row(p, "high", _resp(), "glimmer-base")
    conv = json.loads(row["prompt"])
    assert [m["role"] for m in conv] == ["user", "assistant"] and conv[1]["reasoning_content"] == "2 + 2 = 4"
    assert row["tools"] is None and isinstance(row["prompt"], str)
    text = R.render_row(row, str(TEMPLATE))
    assert text.startswith("<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.")
    assert "Reasoning strength: high." in text
    assert text.endswith("<|start|>user<|message|>What is 2+2?<|eot|><|start|>assistant to=self<|message|>2 + 2 = 4"
                         "<|eom|><|start|>assistant to=user<|message|>The answer is \\boxed{4}.<|eot|>")
    low = R.render_row(R.build_row(p, "low", _resp(), "glimmer-base"), str(TEMPLATE))
    assert "Reasoning strength: low." in low

    t = R.Prompt("tool", "2", [{"role": "user", "content": "Weather in Ankara for 3 days?"}], tools=TOOLS)
    trow = R.build_row(t, "high", _resp(content=None, tool_calls=[{"name": "get_weather",
                                                                 "arguments": {"city": "Ankara", "days": 3}}]),
                       "glimmer-base")
    assert json.loads(trow["tools"]) == TOOLS
    ttext = R.render_row(trow, str(TEMPLATE))
    assert '{"name": "get_weather", "description": "Weather for a city"' in ttext  # tool schema in the system block
    assert '# Valid recipients: "self", "get_weather.*", "user".' in ttext
    assert ttext.endswith('<|start|>assistant to=self<|message|>2 + 2 = 4<|eom|><|start|>assistant to=get_weather'
                          '<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter '
                          'name="city">Ankara</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n'
                          '</atem:invoke>\n</atem:function_calls><|eot|>')

    etext = R.render_row(_ecg_row(), str(TEMPLATE))
    assert "Reasoning strength: low." in etext and "to=self" not in etext and "<|patch|>" in etext
    assert etext.endswith("<|start|>assistant to=user<|message|>SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\n"
                          "MI: no\nSTTC: no\nCD: no\nHYP: no\n\\boxed{NORM}<|eot|>")
    # The ECG row and a replay row share the system block apart from the level line (no system turn in either).
    assert etext.split("Reasoning strength")[0] == text.split("Reasoning strength")[0]


# ---------------------------------------------------------------------------------------------------------------
def _write_jsonl(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _two_files(tmp_path):
    p = R.Prompt("gsm8k", "1", [{"role": "user", "content": "What is 2+2?"}])
    t = R.Prompt("tool", "2", [{"role": "user", "content": "Weather?"}], tools=TOOLS)
    replay = [R.build_row(p, "high", _resp(), "glimmer-base"),
              R.build_row(t, "low", _resp(content=None, tool_calls=[{"name": "get_weather",
                                                                    "arguments": {"city": "X"}}]), "glimmer-base")]
    ecg = [_ecg_row(), {**_ecg_row(), "ecg_id": 2}]
    _write_jsonl(tmp_path / "ecg.jsonl", ecg)
    _write_jsonl(tmp_path / "replay.jsonl", replay)
    return tmp_path / "ecg.jsonl", tmp_path / "replay.jsonl"


def test_concat_with_ecg_rows_keeps_the_declared_columns(tmp_path):
    """Mirrors halo/data/sources/corpus.py:167-222: declared columns null-filled where missing, then the common
    columns kept. prompt and reasoning_effort must be one type (string) in both; tools string|null."""
    datasets = pytest.importorskip("datasets")
    e, r = _two_files(tmp_path)
    de = datasets.load_dataset("json", data_files=str(e), split="train")
    dr = datasets.load_dataset("json", data_files=str(r), split="train")
    assert str(de.features["prompt"]) == str(dr.features["prompt"]) == "Value('string')"
    assert str(de.features["reasoning_effort"]) == str(dr.features["reasoning_effort"]) == "Value('string')"
    assert str(dr.features["tools"]) == "Value('string')" and "tools" not in de.column_names
    de = de.add_column("tools", [None] * len(de)).cast_column("tools", dr.features["tools"])
    common = [c for c in de.column_names if c in dr.column_names and str(de.features[c]) == str(dr.features[c])]
    assert set(common) == {"prompt", "reasoning_effort", "tools"}
    both = datasets.concatenate_datasets([de.select_columns(common), dr.select_columns(common)])
    assert both["reasoning_effort"] == ["low", "low", "high", "low"] and both["tools"][:2] == [None, None]


STUBBED = ("torch", "trl", "transformers", "accelerate", "peft", "liger_kernel", "deepspeed", "safetensors", "wandb")


class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any(f"{self.__name__}.{name}")

    def __call__(self, *a, **k):
        return _Any(self.__name__ + "()")

    def __mro_entries__(self, bases):
        return (object,)

    def __or__(self, other):
        return object

    __ror__ = __or__

    def __getitem__(self, k):
        return object


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUBBED:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _Any(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def _halo_corpus():
    """Halo's real corpus module, read-only, with torch/trl/transformers stubbed out and halo/__init__ skipped
    (it imports torch). Only its pure-`datasets` schema functions are called."""
    import importlib.metadata as md

    saved_mods = {k: v for k, v in sys.modules.items() if k == "halo" or k.startswith("halo.")}
    finder, version = _Finder(), md.version
    md.version = lambda name: "0+stub" if name.split(".")[0] in STUBBED else version(name)
    sys.meta_path.insert(0, finder)
    pkg = types.ModuleType("halo")
    pkg.__path__ = [str(HALO / "halo")]
    sys.modules["halo"] = pkg
    try:
        return importlib.import_module("halo.data.sources.corpus")
    finally:
        sys.meta_path.remove(finder)
        md.version = version
        for k in [k for k in sys.modules if k.split(".")[0] in STUBBED]:
            sys.modules.pop(k)
        del saved_mods


@need_halo
def test_concat_through_halos_own_corpus_code(tmp_path):
    datasets = pytest.importorskip("datasets")
    try:
        corpus = _halo_corpus()
    except Exception as e:  # pragma: no cover - depends on the team repo's imports
        pytest.skip(f"Halo corpus did not import without torch: {e!r}")
    e, r = _two_files(tmp_path)
    subsets = [datasets.DatasetDict({"train": datasets.load_dataset("json", data_files=str(f), split="train")})
               for f in (e, r)]
    declared = {"conversation_field": "prompt", "reasoning_effort_field": "reasoning_effort", "tools_field": "tools"}
    ds = corpus._concatenate_entries([str(e), str(r)], subsets, declared)
    tr = ds["train"]
    assert set(tr.column_names) == {"prompt", "reasoning_effort", "tools"}
    assert tr["reasoning_effort"] == ["low", "low", "high", "low"]
    assert tr["tools"][:2] == [None, None] and json.loads(tr["tools"][3]) == TOOLS
    # Without tools_field declared, the tools column is not pinned and the intersection drops it: tool rows would
    # train with no tool definitions. The recipe must set `tools_field: tools`.
    ds2 = corpus._concatenate_entries([str(e), str(r)], subsets, {"conversation_field": "prompt",
                                                                  "reasoning_effort_field": "reasoning_effort"})
    assert "tools" not in ds2["train"].column_names


# ---------------------------------------------------------------------------------------------------------------
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def stub_url():
    if not (STUB_DIR / "stub_server.py").exists():
        pytest.skip("r2-serving stub not present")
    sys.path.insert(0, str(STUB_DIR))
    import stub_server

    port = _free_port()
    threading.Thread(target=stub_server.main, args=(["--port", str(port), "--max-model-len", "65536"],),
                     daemon=True).start()
    import urllib.request

    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return f"http://127.0.0.1:{port}/v1"
        except Exception:
            time.sleep(0.05)
    pytest.fail("stub did not start")


@need_halo
@pytest.mark.skipif(not all(_cached(s) for s in ("gsm8k", "math", "ifeval_like", "tool")),
                    reason="replay sources not cached")
def test_end_to_end_against_stub(stub_url, tmp_path):
    args = Namespace(server=stub_url, api_key="EMPTY", model="glimmer-base", out=str(tmp_path), n=60,
                     mix="gsm8k=0.25,math=0.25,ifeval_like=0.25,tool=0.25", efforts="high=0.7,low=0.3",
                     max_length=4608, margin=64, gen_max_tokens=None, oversample=1.3, concurrency=16, seed=0,
                     offline=True, no_contamination_check=True)
    m = asyncio.run(R.generate(args))
    rows = [json.loads(x) for x in (tmp_path / "replay.jsonl").read_text().splitlines()]
    assert len(rows) == 60 and m["kept_total"] == 60 and not m["shortfall"]
    want_high = sum(R.quotas(k, {"high": 0.7, "low": 0.3})["high"] for k in m["quotas"].values())
    assert sum(r["reasoning_effort"] == "high" for r in rows) == want_high  # exact per (source, level) cell
    for r in rows:
        conv = json.loads(r["prompt"])
        assert conv[0]["role"] == "user" and conv[-1]["role"] == "assistant" and len(conv) == 2  # no system turn
        text = R.render_row(r, str(TEMPLATE))
        assert f"Reasoning strength: {r['reasoning_effort']}." in text
        if r["source"] == "tool":
            assert r["tools"] and conv[-1]["tool_calls"] and isinstance(conv[-1]["tool_calls"][0]["function"]
                                                                          ["arguments"], dict)
            assert "<atem:function_calls>" in text
        else:
            assert r["tools"] is None and conv[-1]["content"] and "<|start|>assistant to=user<|message|>" in text
    # The same seed gives the same rows (selection and levels do not depend on arrival order).
    args2 = Namespace(**{**vars(args), "out": str(tmp_path / "again")})
    asyncio.run(R.generate(args2))
    again = [json.loads(x) for x in (tmp_path / "again" / "replay.jsonl").read_text().splitlines()]
    assert [(r["source"], r["source_id"], r["reasoning_effort"]) for r in rows] == \
        [(r["source"], r["source_id"], r["reasoning_effort"]) for r in again]


@need_halo
@pytest.mark.skipif(not _cached("gsm8k"), reason="gsm8k train not cached")
def test_length_filter_and_bias_record(stub_url, tmp_path):
    """A tight max_length drops the stub's long high-effort replies: counted, and the bias table shows it."""
    args = Namespace(server=stub_url, api_key="EMPTY", model="glimmer-base", out=str(tmp_path), n=20,
                     mix="gsm8k=1", efforts="high=0.5,low=0.5", max_length=1000, margin=64, gen_max_tokens=None,
                     oversample=1.5, concurrency=8, seed=1, offline=True, no_contamination_check=True)
    m = asyncio.run(R.generate(args))
    assert m["filters"]["gsm8k/high"].get("length_capped", 0) + m["filters"]["gsm8k/high"].get("over_max_length", 0) \
        == m["reasoning_tokens"]["gsm8k/high"]["dropped_length"]["n"] > 0
    assert m["length_selection_bias"]["gsm8k/high"]["share_dropped_for_length"] > 0.5
    assert m["cell_shortfall"].get("gsm8k/high", 0) > 0 and "gsm8k/low" not in m["cell_shortfall"]
