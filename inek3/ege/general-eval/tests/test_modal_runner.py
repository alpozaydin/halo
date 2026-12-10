"""The Modal runner without Modal: its pure helpers, and the whole in-container driver (run -> compare -> decision)
against r2-serving's stub vLLM server on localhost. Nothing here contacts Modal or a GPU.

    cd research/deep/r2-geneval
    HF_HOME=<scratchpad>/dl-r2-geneval-hf python -I -m pytest -q -p no:cacheprovider tests/test_modal_runner.py

The end-to-end test needs GSM8K test cached in HF_HOME (it skips otherwise).
"""

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import modal_geneval as mg  # noqa: E402

from geneval._paths import serving_dir  # noqa: E402

R2S = serving_dir(HERE)  # r3: was HERE.parent / "r2-serving" (breaks in any other copy)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def stub_url():
    sys.path.insert(0, str(R2S))
    import stub_server

    port = _free_port()
    argv = ["--port", str(port), "--lora-name", "ecg-lora", "--max-model-len", "65536"]
    threading.Thread(target=stub_server.main, args=(argv,), daemon=True).start()
    url = f"http://127.0.0.1:{port}/v1"
    mg.wait_for_server(url, timeout_s=10, poll_s=0.05)
    return url


def test_leg_args():
    assert mg.leg_args("default") == ["--jury-default"]
    assert mg.leg_args("low") == ["--effort", "low"]
    assert mg.leg_args("high") == ["--effort", "high"]
    with pytest.raises(ValueError):
        mg.leg_args("none")  # vLLM would write it verbatim into the system prompt (CONTRACT item 4)


def test_command_sequence():
    cmds = mg.harness_commands("http://127.0.0.1:8000/v1", "/r", ["default", "low"], "full", noise_floor=True,
                               benches=["gsm8k"], limit=5, python="py")
    names = [n for n, _ in cmds]
    assert names == ["run base,lora default", "run noise floor default", "run base,lora low", "run noise floor low",
                     "compare default", "compare noise floor default", "compare low", "compare noise floor low",
                     "decision"]
    run_default = cmds[0][1]
    assert run_default[:3] == ["py", "-m", "geneval.run"]
    assert "--jury-default" in run_default and "--effort" not in run_default
    assert run_default[run_default.index("--tag-suffix") + 1] == "_default"
    assert run_default[run_default.index("--seeds") + 1] == "3" and "--model" in run_default
    noise = cmds[1][1]
    assert noise[noise.index("--tag") + 1] == "base_s3_default" and noise[noise.index("--seed-offset") + 1] == "3"
    low = cmds[2][1]
    assert low[low.index("--effort") + 1] == "low" and low[low.index("--tag-suffix") + 1] == "_low"
    cmp_low = cmds[6][1]
    assert cmp_low[cmp_low.index("--a") + 1] == "base_low" and cmp_low[cmp_low.index("--b") + 1] == "lora_low"
    dec = cmds[-1][1]
    assert dec[2:] == ["geneval.decision", "--results", "/r", "--efforts", "default,low", "--noise"]
    for _, argv in cmds[:4]:
        assert argv[argv.index("--bench") + 1] == "gsm8k" and argv[argv.index("--limit") + 1] == "5"


def test_pins_match_lock():
    lock = [ln.strip() for ln in (HERE / "requirements-lock.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    expected = {p for p in lock if not p.startswith("pytest")}
    assert expected <= set(mg.HARNESS_PINS)
    assert set(mg.HARNESS_PINS) == expected


def test_serve_argv_in_container_layout():
    from geneval.serving import geneval_serve_argv

    argv = geneval_serve_argv(mg.HALO_DIR, "/mnt/halo/checkpoints/x", port=mg.PORT, max_num_seqs=256,
                              extra=["--host", "127.0.0.1"])
    j = " ".join(argv)
    assert argv[argv.index("--chat-template") + 1] == f"{mg.HALO_DIR}/{mg.TEMPLATE_REL}"
    for flag in ("--reasoning-parser muse_glimmer", "--tool-call-parser muse_glimmer", "--enable-auto-tool-choice",
                 "--enable-lora", "--max-lora-rank 64", "--lora-modules ecg-lora=/mnt/halo/checkpoints/x",
                 "--max-model-len 65536", "--max-num-seqs 256", "--host 127.0.0.1", "--port 8000",
                 "--revision 1297fd7dfeac4598948a5d15886968435c81c2b7"):
        assert flag in j, flag
    assert "--api-key" not in j  # nothing leaves the container


def test_harness_env_isolates_from_halo_pythonpath():
    env = mg.harness_env({"PYTHONPATH": "/workspace/halo-sitecustomize", "X": "1"})
    assert env["PYTHONPATH"] == f"{mg.HARNESS_SITE}:{mg.APP_DIR}" and env["X"] == "1"
    assert env["GLIMMER_SERVING_DIR"] == mg.APP_DIR


class _DeadProc:
    returncode = 1

    def poll(self):
        return 1


def test_wait_fails_fast_when_vllm_dies():
    with pytest.raises(RuntimeError, match="exited with code 1"):
        mg.wait_for_server(f"http://127.0.0.1:{_free_port()}/v1", proc=_DeadProc(), timeout_s=60, poll_s=0.01)


def test_wait_times_out():
    t = [0.0]

    def clock():
        t[0] += 10
        return t[0]

    with pytest.raises(TimeoutError):
        mg.wait_for_server(f"http://127.0.0.1:{_free_port()}/v1", timeout_s=30, poll_s=0, clock=clock,
                           sleep=lambda s: None)


def test_wait_and_models_against_stub(stub_url):
    assert mg.wait_for_server(stub_url, timeout_s=5, poll_s=0.05) >= 0
    assert set(mg.check_models(stub_url)) >= {"glimmer-base", "ecg-lora"}
    with pytest.raises(RuntimeError, match="does not serve"):
        mg.check_models(stub_url, required=("glimmer-base", "some-other-lora"))


def _gsm8k_cached() -> bool:
    hf = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return any((hf / "datasets").glob("openai___gsm8k*"))


@pytest.mark.skipif(not _gsm8k_cached(), reason="GSM8K not in HF_HOME")
def test_run_all_end_to_end_against_stub(stub_url, tmp_path):
    """The container body after vLLM is up, with the real geneval CLIs as subprocesses, on 4 GSM8K items."""
    out = tmp_path / "run"
    env = {**os.environ, "PYTHONPATH": str(HERE), "GLIMMER_SERVING_DIR": str(R2S), "HF_HUB_OFFLINE": "1",
           "HF_DATASETS_OFFLINE": "1"}
    has_decision = (HERE / "geneval" / "decision.py").exists()
    stages = []
    t0 = time.time()
    log = mg.run_all(stub_url, str(out), ["default", "low"], "quick", seeds=3, noise_floor=True,
                     benches=["gsm8k"], limit=4, concurrency=16, python=sys.executable, env=env, cwd=str(HERE),
                     on_stage=stages.append, require_decision=has_decision)
    wall = time.time() - t0
    for tag in ("base_default", "lora_default", "base_s3_default", "base_low", "lora_low", "base_s3_low"):
        rows = [json.loads(x) for x in (out / tag / "gsm8k.jsonl").read_text().splitlines()]
        assert len(rows) == 12, tag  # 4 items x 3 seeds
        assert all(r["finish_reason"] != "error" for r in rows), rows[0]
        meta = json.loads((out / tag / "meta.json").read_text())
        assert meta["seeds"] == ([3, 4, 5] if "_s3_" in tag else [0, 1, 2])
    assert json.loads((out / "lora_low" / "meta.json").read_text())["reasoning_effort"] == "low"
    for a, b in (("base_default", "lora_default"), ("base_low", "lora_low"), ("base_default", "base_s3_default")):
        assert (out / f"compare_{a}_{b}.md").exists()
    saved = json.loads((out / "runner.json").read_text())
    assert [s["stage"] for s in saved["stages"]][:8] == [s["stage"] for s in stages][:8]
    assert all(s["rc"] == 0 for s in saved["stages"] if s["stage"] != "decision")
    if not has_decision:
        assert saved["stages"][-1].get("skipped") == "geneval.decision not available"
    print(f"run_all wall {wall:.1f}s; stages: " + ", ".join(f"{s['stage']} {s['wall_s']}s" for s in saved["stages"]))

    # The cost model reads measured tokens from a results dir like this one.
    est = mg.estimate("quick", ["low"], probe_dir=out, benches=["gsm8k"])
    assert est["source_out_tokens"] == "probe (measured)" and est["out_tokens"] > 0


def test_estimate_priors():
    q = mg.estimate("quick", ["default", "low"])
    f = mg.estimate("full", ["default", "low"], noise_floor=True)
    assert 0 < q["out_tokens"] < f["out_tokens"] and f["sides"] == 3
    assert q["hours"]["low"] > q["hours"]["central"] > q["hours"]["high"]
    assert abs(q["usd"]["central"] - q["hours"]["central"] * 3600 * 0.002081) < 1e-6


def test_guard_run_dir_refuses_other_adapter_and_reuses_base(tmp_path):
    import pytest as _pt

    src = tmp_path / "old"
    (src / "base_default").mkdir(parents=True)
    (src / "base_default" / "gsm8k.jsonl").write_text("{}\n")
    (src / "lora_default").mkdir()
    new = tmp_path / "new"
    copied = mg.guard_run_dir(str(new), "user/adapter-b", str(src))
    assert copied == ["base_default"] and not (new / "lora_default").exists()
    with _pt.raises(RuntimeError):
        mg.guard_run_dir(str(new), "user/adapter-c")
    assert mg.guard_run_dir(str(new), "user/adapter-b") == []


def test_guard_run_dir_refuses_missing_or_empty_reuse_source(tmp_path):
    import pytest as _pt

    with _pt.raises(FileNotFoundError):
        mg.guard_run_dir(str(tmp_path / "new1"), "a", str(tmp_path / "typo"))
    (tmp_path / "empty").mkdir()
    with _pt.raises(FileNotFoundError):
        mg.guard_run_dir(str(tmp_path / "new2"), "a", str(tmp_path / "empty"))
    assert not (tmp_path / "new1").exists() and not (tmp_path / "new2").exists()  # nothing written before the check
