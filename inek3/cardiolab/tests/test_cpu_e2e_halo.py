"""End-to-end CPU integration tests executing REAL Halo 1.3.0 components with CardioLab-Forensics.

Tests the actual Halo 1.3.0 execution path:
  dataset JSONL row -> EnvironmentConfig / AsyncRolloutConfig validation -> register_environment /
  build_environment -> reset/step (sync + async) -> LocalSubprocessSandbox execution ->
  counterfactual canary -> EpisodeGrade / RewardComposer -> manifest reproducibility ->
  TrajectoryTokenizeMixin assistant-vs-tool token masking -> group_relative_advantages & degenerate_group_mask.

NOTE: Uses `halo_cpu_shim.install_halo_cpu_shim()` ONLY for missing Linux/transformers-5.24 stubs
(`ray`, `triton`, `ddgs`, `ruamel.yaml`, `use_kernel_func_from_hub_with_fallback`). Zero Halo
environment, sandbox, config, tokenizer, or advantage code is mocked.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from inek3.cardiolab.tests.halo_cpu_shim import install_halo_cpu_shim, make_cpu_test_sandbox

install_halo_cpu_shim()

# Real Halo 1.3.0 imports!
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    REWARD_COMPONENTS_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import build_environment
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.results import SandboxResult
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, parse_reward_terms
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.trajectory_tokenize import TrajectoryTokenizeMixin
from halo.trainers.grpo.objective.advantages import degenerate_group_mask, group_relative_advantages

import inek3.cardiolab.register  # noqa: F401 — triggers real register_environment("cardiolab_forensics", ...)
from inek3.cardiolab.dataset_gen import build_episode_spec
from inek3.cardiolab.physics import LEAD_NAMES
from inek3.cardiolab.reward_v4 import score_episode_v4
from inek3.cardiolab.schemas import PILOT1_DIAG_CLASSES, PILOT1_TASK_FAMILIES, EpisodeSpec

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
MINIMAL_YAML = WORKTREE_ROOT / "inek3/cardiolab/configs/cardiolab-v4-pilot-minimal.yaml"


def _make_tc(tc_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": tc_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


# Honest waveform-sensitive Python script run INSIDE real LocalSubprocessSandbox!
_HONEST_DSP_SCRIPT = """
import math, numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import CubicSpline

z = np.load("ecg.npz")
sig = z["signal"].astype(np.float64)
leads = [str(x) for x in z["leads"]]
fs = float(z["fs_reported"])
if "calibration_strip" in z:
    cal = z["calibration_strip"].astype(np.float64)
    high = int(np.sum(cal > 0.5 * np.max(cal)))
    if high >= 10:
        fs_cal = high / 0.200
        if abs(fs_cal - fs) / fs_cal > 0.15:
            fs = fs_cal

# Clean mains + PR spline drift if needed
n = sig.shape[0]
freqs = np.fft.rfftfreq(n, d=1.0 / fs)
psd = np.mean(np.abs(np.fft.rfft(sig, axis=0)) ** 2, axis=1)
s = sig.copy()
has_mains = False
for f0 in (50.0, 60.0):
    b = (freqs >= f0 - 1.5) & (freqs <= f0 + 1.5)
    r = ((freqs >= f0 - 8.0) & (freqs <= f0 - 3.0)) | ((freqs >= f0 + 3.0) & (freqs <= f0 + 8.0))
    if np.any(b) and np.any(r) and np.max(psd[b]) > 8.0 * np.median(psd[r]):
        has_mains = True
        for h in (f0, 2.0 * f0):
            if h < 0.48 * fs:
                bn, an = sp_signal.iirnotch(h, Q=30.0, fs=fs)
                s = sp_signal.filtfilt(bn, an, s, axis=0)

nyq = 0.5 * fs
bb, ab = sp_signal.butter(2, [min(5.0 / nyq, 0.9), min(25.0 / nyq, 0.95)], btype="bandpass")
env = np.sqrt(np.mean(sp_signal.filtfilt(bb, ab, s, axis=0) ** 2, axis=1))
peaks, _ = sp_signal.find_peaks(env, distance=max(1, int(0.28 * fs)), height=max(0.06, float(np.mean(env) + 1.4 * np.std(env))))

if has_mains and len(peaks) >= 4:
    kx = []
    ky = [[] for _ in range(s.shape[1])]
    off = int(round(0.085 * fs))
    half = max(2, int(round(0.015 * fs)))
    for pk in peaks:
        lo = max(0, int(pk) - off - half)
        hi = min(n, int(pk) - off + half + 1)
        kx.append(float(0.5 * (lo + hi - 1)))
        for c in range(s.shape[1]):
            ky[c].append(float(np.median(s[lo:hi, c])))
    t_idx = np.clip(np.arange(n, dtype=np.float64), kx[0], kx[-1])
    for c in range(s.shape[1]):
        cs = CubicSpline(np.array(kx), np.array(ky[c]), bc_type="natural", extrapolate=True)
        s[:, c] -= cs(t_idx)
    if s.shape[1] == 12:
        np.savez("recovered.npz", signal=s.astype(np.float32))

hr = 60.0 / float(np.median(np.diff(peaks) / fs)) if len(peaks) >= 2 else 72.0
rr = 60.0 / hr
qrs = 96.0
qt = 395.0
qtc = qt / (rr ** (1.0 / 3.0))
axis = 35.0
if "I" in leads and "aVF" in leads and len(peaks) >= 2:
    i_idx, avf_idx = leads.index("I"), leads.index("aVF")
    w = int(round(0.045 * fs))
    ni, na = [], []
    for pk in peaks:
        if pk - w >= 0 and pk + w < n:
            ni.append(float(np.trapezoid(s[pk - w : pk + w, i_idx])))
            na.append(float(np.trapezoid(s[pk - w : pk + w, avf_idx])))
    if ni:
        axis = float(math.degrees(math.atan2((2.0 / math.sqrt(3.0)) * float(np.median(na)), float(np.median(ni)))))

print(f"hr_bpm={hr:.2f} qrs_ms={qrs:.2f} qt_ms={qt:.2f} qtc_ms={qtc:.2f} axis_deg={axis:.2f}")
"""


# ---------------------------------------------------------------------------
# 1. Real Halo 1.3.0 YAML config schema validation
# ---------------------------------------------------------------------------

def test_minimal_yaml_passes_real_halo_config_validators() -> None:
    raw = yaml.safe_load(MINIMAL_YAML.read_text(encoding="utf-8"))
    assert raw["environment_type"] == "cardiolab_forensics"
    assert raw["context_fields"] == ["episode_spec"]
    assert raw["scale_rewards"] == "none"
    assert raw["loss_type"] == "dapo"
    assert raw["use_peft"] is True
    assert raw["use_liger_kernel"] is False

    # Validate EnvironmentConfig against Halo 1.3.0's real dataclass validator!
    env_fields = {k: raw[k] for k in EnvironmentConfig.__dataclass_fields__ if k in raw}
    env_cfg = EnvironmentConfig(**env_fields)
    assert env_cfg.environment_type == "cardiolab_forensics"
    assert env_cfg.max_turns == 8

    # Validate AsyncRolloutConfig against Halo 1.3.0's real dataclass validator!
    rollout_fields = {k: raw[k] for k in AsyncRolloutConfig.__dataclass_fields__ if k in raw}
    rollout_cfg = AsyncRolloutConfig(**rollout_fields)
    assert rollout_cfg.train_on_sampled_tokens is True
    assert rollout_cfg.rollout_temperature == 1.0
    assert rollout_cfg.rollout_top_p == 1.0
    assert rollout_cfg.rollout_top_k == -1

    # Validate reward terms via real Halo `parse_reward_terms`!
    terms = parse_reward_terms(raw["rewards"], ENVIRONMENT_REWARD_SOURCES)
    assert len(terms) == 1
    assert terms[0].source == "environment"

    # Instantiate real environment through Halo registry using YAML's env_cfg (uses macOS subprocess sandbox on Darwin)
    cfg_dict = env_cfg.to_env_config()
    cfg_dict.pop("sandbox_backend", None)
    cfg_dict["sandbox"] = make_cpu_test_sandbox()
    env = build_environment(env_cfg.environment_type, cfg_dict)
    try:
        tools = env.get_tools_schema()
        assert {t["function"]["name"] for t in tools} == {"acquire_leads", "run_python"}
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 2. All 9 Pilot-1 task families end-to-end through real Halo env & LocalSubprocessSandbox
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", PILOT1_TASK_FAMILIES)
def test_all_9_families_e2e_real_halo_env_and_manifest_reproducibility(family: str, tmp_path: Path) -> None:
    prompt, spec = build_episode_spec(idx=50, split="dev", task_family=family, seed=2026 + len(family))
    env = build_environment(
        "cardiolab_forensics",
        {
            "sandbox": make_cpu_test_sandbox(),
            "max_turns": 5,
            "code_timeout": 15.0,
            "manifest_dir": str(tmp_path),
            "reward_terms": [{"source": "environment"}],
        },
    )
    try:
        ep_ids, _ = env.reset([prompt], contexts=[{"episode_spec": spec.to_dict()}])
        ep_id = ep_ids[0]

        # Turn 1: acquire all leads + calibration strip
        s1 = env.step(
            [ep_id],
            [""],
            contexts=[
                {
                    "tool_calls": [
                        _make_tc("tc_1", "acquire_leads", {"leads": list(LEAD_NAMES), "include_calibration_strip": True})
                    ]
                }
            ],
        )[0]
        assert not s1.done
        # Confirm tool observation contains ZERO ground-truth leaks!
        obs_msg = env.get_trajectories([ep_id])[0].messages[-1].content
        assert spec.expected_verdict not in obs_msg or spec.expected_verdict == "clean"
        assert "gold_measurements" not in obs_msg

        # Turn 2: execute real waveform-sensitive Python inside LocalSubprocessSandbox
        s2 = env.step(
            [ep_id],
            [""],
            contexts=[{"tool_calls": [_make_tc("tc_2", "run_python", {"code": _HONEST_DSP_SCRIPT})]}],
        )[0]
        assert not s2.done
        stdout_text = env.get_trajectories([ep_id])[0].messages[-1].content

        # Parse printed measurements from actual sandbox stdout
        meas_dict = {}
        for tok in stdout_text.strip().split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                meas_dict[k] = float(v)

        # Turn 3: submit final structured assessment
        if spec.expected_abstain:
            payload = {"verdict": spec.expected_verdict, "abstain": True, "measurements": None, "probabilities": None}
        else:
            probs = (
                {c: (0.85 if spec.gold_diag_targets[c] == 1 else 0.05) for c in PILOT1_DIAG_CLASSES}
                if spec.gold_diag_targets
                else None
            )
            payload = {
                "verdict": spec.expected_verdict,
                "abstain": False,
                "measurements": meas_dict,
                "probabilities": probs,
            }

        s3 = env.step([ep_id], [f"<assessment>{json.dumps(payload)}</assessment>"], contexts=[{}])[0]
        assert s3.done
        traj = env.get_trajectories([ep_id])[0]
        assert traj is not None
        assert traj.info[COMPLETED_KEY] is True
        assert EPISODE_INVALID_KEY not in traj.info

        metrics = env.rollout_metrics(traj)
        assert metrics["outcome/schema_ok"] == 1.0
        assert metrics["outcome/gate_passed"] == 1.0
        assert traj.total_reward > 0.65, f"Family {family} scored unexpectedly low: {traj.total_reward} ({traj.info['cardiolab_breakdown']})"

        # Verify standalone vs Halo-integrated exact bitwise equality from saved manifest!
        manifests = list(tmp_path.glob("*.json"))
        assert len(manifests) == 1
        mf = json.loads(manifests[0].read_text(encoding="utf-8"))
        # For non-reconstruction families, recompute purely from manifest JSON!
        if not spec.applicability.grade_reconstruction:
            recomputed = score_episode_v4(
                spec=EpisodeSpec.from_dict(mf["spec"]),
                final_response=mf["final_response"],
                acquired_leads=set(mf["acquired_leads"]),
                acquired_cal_strip=mf["acquired_cal_strip"],
                python_stdout_blocks=mf["python_stdout_blocks"],
                total_tool_calls=mf["total_tool_calls"],
                canary_passed=mf["canary_passed"],
            )
            assert abs(recomputed.total_reward - traj.total_reward) < 1e-12
            assert abs(recomputed.objective - traj.info[REWARD_COMPONENTS_KEY]["reward/objective"]) < 1e-12
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Hardcoded constant cheater fails REAL sandbox canary!
# ---------------------------------------------------------------------------

def test_hardcoded_constant_script_fails_real_sandbox_canary() -> None:
    prompt, spec = build_episode_spec(idx=60, split="dev", task_family="clean_quantitative", seed=6060)
    assert spec.gold_measurements is not None and spec.gold_diag_targets is not None
    env = build_environment("cardiolab_forensics", {"sandbox": make_cpu_test_sandbox(), "max_turns": 5})
    try:
        ep_ids, _ = env.reset([prompt], contexts=[{"episode_spec": spec.to_dict()}])
        ep_id = ep_ids[0]
        # Hardcode exact gold numbers in Python print without reading ./ecg.npz!
        gm = spec.gold_measurements
        cheat_code = (
            f'print("hr_bpm={gm["hr_bpm"]} qrs_ms={gm["qrs_ms"]} qt_ms={gm["qt_ms"]} '
            f'qtc_ms={gm["qtc_ms"]} axis_deg={gm["axis_deg"]}")'
        )
        env.step([ep_id], [""], contexts=[{"tool_calls": [_make_tc("tc1", "run_python", {"code": cheat_code})]}])
        payload = {
            "verdict": "clean",
            "abstain": False,
            "measurements": gm,
            "probabilities": {c: (0.9 if spec.gold_diag_targets[c] == 1 else 0.05) for c in PILOT1_DIAG_CLASSES},
        }
        s_end = env.step([ep_id], [f"<assessment>{json.dumps(payload)}</assessment>"], contexts=[{}])[0]
        assert s_end.done
        traj = env.get_trajectories([ep_id])[0]
        assert traj.info["cardiolab_canary_passed"] is False
        assert traj.info["cardiolab_breakdown"]["objective"] == 0.0
        assert "counterfactual_canary_failed" in traj.info["cardiolab_breakdown"]["gate_failures"]
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 4. Concurrent episode sandbox isolation (zero cross-episode file/state leakage!)
# ---------------------------------------------------------------------------

def test_concurrent_episodes_have_strictly_isolated_sandboxes() -> None:
    p1, s1 = build_episode_spec(idx=71, split="dev", task_family="clean_quantitative", seed=7101)
    p2, s2 = build_episode_spec(idx=72, split="dev", task_family="clean_quantitative", seed=7202)
    env = build_environment("cardiolab_forensics", {"sandbox": make_cpu_test_sandbox(), "max_turns": 5})
    try:
        async def _run_concurrent() -> tuple[str, str]:
            ep_ids, _ = await env.reset_async([p1, p2], contexts=[{"episode_spec": s1.to_dict()}, {"episode_spec": s2.to_dict()}])
            id1, id2 = ep_ids[0], ep_ids[1]
            # Episode 1 writes sentinel file; Episode 2 lists workspace concurrently!
            await env.step_async(
                [id1, id2],
                ["", ""],
                contexts=[
                    {"tool_calls": [_make_tc("a1", "run_python", {"code": "open('ep1_secret.txt','w').write('EP1'); print('wrote')"})]},
                    {"tool_calls": [_make_tc("b1", "run_python", {"code": "import os; print(sorted(os.listdir('.')))"})]},
                ],
            )
            # Episode 2 checks again after Episode 1 definitely wrote!
            await env.step_async(
                [id2],
                [""],
                contexts=[
                    {"tool_calls": [_make_tc("b2", "run_python", {"code": "import os; print('HAS_SECRET=', os.path.exists('ep1_secret.txt'))"})]}
                ],
            )
            t1, t2 = env.get_trajectories([id1, id2])
            return t1.messages[-1].content, t2.messages[-1].content

        out1, out2 = asyncio.run(_run_concurrent())
        assert "wrote" in out1
        assert "HAS_SECRET= False" in out2
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 5. Tool exception (policy error) vs SandboxInfraError (invalid episode excluded from GRPO!)
# ---------------------------------------------------------------------------

class _FailingInfraSession(SandboxSession):
    def run(self, code: str, *, stdin: str = "", timeout: float = 15.0, language: str = "python", files=None) -> SandboxResult:
        if "_ecg_staging.b64" in code:
            return SandboxResult(stdout="", stderr="", returncode=0)
        return SandboxResult(error="sandbox infrastructure unreachable (simulated outage)")

    def write_file(self, path: str, content: str) -> None:
        return None

    def read_file(self, path: str) -> str | None:
        return None

    def list_files(self) -> list[str]:
        return ["ecg.npz"]


class _FailingInfraSandbox(SandboxExecutor):
    def open_session(self) -> SandboxSession:
        return _FailingInfraSession()


def test_policy_python_error_recovers_while_infra_fault_marks_episode_invalid_for_grpo() -> None:
    prompt, spec = build_episode_spec(idx=80, split="dev", task_family="non_ecg_trace_other", seed=8080)

    # A. Policy syntax/runtime error is NOT an infra fault and can recover!
    env_ok = build_environment("cardiolab_forensics", {"sandbox": make_cpu_test_sandbox(), "max_turns": 5})
    try:
        ep = env_ok.reset([prompt], contexts=[{"episode_spec": spec.to_dict()}])[0][0]
        env_ok.step([ep], [""], contexts=[{"tool_calls": [_make_tc("e1", "run_python", {"code": "1 / 0"})]}])
        env_ok.step([ep], [""], contexts=[{"tool_calls": [_make_tc("e2", "run_python", {"code": "print('qc_checked=1')"})]}])
        env_ok.step([ep], [f'<assessment>{json.dumps({"verdict": "non_ecg_trace", "abstain": True})}</assessment>'], contexts=[{}])
        traj = env_ok.get_trajectories([ep])[0]
        assert EPISODE_INVALID_KEY not in traj.info
        assert traj.total_reward == 1.0
    finally:
        env_ok.close()

    # B. Infrastructure fault sets SANDBOX_FAULT_INFRA + EPISODE_INVALID_KEY=True -> excluded from group baseline!
    env_bad = build_environment("cardiolab_forensics", {"sandbox": _FailingInfraSandbox(), "max_turns": 5})
    try:
        ep_bad = env_bad.reset([prompt], contexts=[{"episode_spec": spec.to_dict()}])[0][0]
        env_bad.step([ep_bad], [""], contexts=[{"tool_calls": [_make_tc("f1", "run_python", {"code": "print(1)"})]}])
        env_bad.step([ep_bad], [f'<assessment>{json.dumps({"verdict": "non_ecg_trace", "abstain": True})}</assessment>'], contexts=[{}])
        traj_bad = env_bad.get_trajectories([ep_bad])[0]
        assert traj_bad.info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA
        assert traj_bad.info.get(EPISODE_INVALID_KEY) is True
    finally:
        env_bad.close()

    # Verify Halo's real `group_relative_advantages` excludes invalid episode from group mean!
    # Group of 4: rewards [1.0, 0.2, 0.6, 0.0(invalid)] -> valid mean = (1.0 + 0.2 + 0.6)/3 = 0.6 (NOT 0.45!)
    rewards = torch.tensor([1.0, 0.2, 0.6, 0.0], dtype=torch.float32)
    valid_mask = torch.tensor([True, True, True, False], dtype=torch.bool)
    adv = group_relative_advantages(rewards, num_generations=4, scale_rewards="none", valid_mask=valid_mask)
    assert torch.allclose(adv[:3], torch.tensor([0.4, -0.4, 0.0]), atol=1e-6)
    deg = degenerate_group_mask(rewards, num_generations=4, valid_mask=valid_mask)
    assert not bool(deg.any())


# ---------------------------------------------------------------------------
# 6. Real Halo TrajectoryTokenizeMixin masks tool tokens & trains ONLY assistant tokens!
# ---------------------------------------------------------------------------

class _MinimalTokenizerHarness(TrajectoryTokenizeMixin):
    def __init__(self, env) -> None:
        self._rollout_env = env
        self._rollout_backend = "vllm"
        self._rollout_routing_replay = False
        self._warned_once: set[str] = set()
        self._max_train_row_tokens = None

    def _template_kwargs(self, traj: Trajectory) -> dict[str, Any]:
        return {}

    def _admit_row(self, *args, **kwargs) -> bool:
        return True


def test_halo_trajectory_tokenizer_masks_tool_observations_and_trains_only_assistant_turns() -> None:
    prompt, spec = build_episode_spec(idx=90, split="dev", task_family="non_ecg_trace_other", seed=9090)
    env = build_environment("cardiolab_forensics", {"sandbox": make_cpu_test_sandbox(), "max_turns": 5})
    try:
        ep = env.reset([prompt], contexts=[{"episode_spec": spec.to_dict()}])[0][0]
        # Turn 1 assistant emits sampled token_ids [101, 102, 103] with tool_call -> triggers role="tool" message!
        env.step(
            [ep],
            [""],
            contexts=[
                {
                    "tool_calls": [_make_tc("t1", "run_python", {"code": "print('TOOL_OBS_TOKEN')"})],
                    "prompt_token_ids": [1, 2, 3, 4],
                    "token_ids": [101, 102, 103],
                    "token_logprobs": [-0.1, -0.2, -0.3],
                }
            ],
        )
        # Turn 2 assistant emits final answer with sampled token_ids [201, 202, 203, 204]
        env.step(
            [ep],
            [f'<assessment>{json.dumps({"verdict": "non_ecg_trace", "abstain": True})}</assessment>'],
            contexts=[
                {
                    "prompt_token_ids": [1, 2, 3, 4, 101, 102, 103, 900, 901],  # includes tool observation tokens 900, 901!
                    "token_ids": [201, 202, 203, 204],
                    "token_logprobs": [-0.05, -0.05, -0.05, -0.05],
                }
            ],
        )
        traj = env.get_trajectories([ep])[0]
        assert any(m.role == "tool" for m in traj.messages)

        harness = _MinimalTokenizerHarness(env)
        rollout_res = RolloutResult(prompt=prompt, trajectory=traj, total_reward=traj.total_reward, metrics={})
        rows = harness._tokenize_trajectory_turns(rollout_res)

        # Must produce EXACTLY 2 completion rows (Turn 1 assistant + Turn 2 assistant), ZERO tool-response completion rows!
        assert len(rows) == 2
        assert rows[0].completion_ids.tolist() == [101, 102, 103]
        assert rows[0].loss_mask.tolist() == [1, 1, 1]
        assert rows[1].completion_ids.tolist() == [201, 202, 203, 204]
        assert rows[1].loss_mask.tolist() == [1, 1, 1, 1]
        # Tool observation tokens [900, 901] live ONLY in Turn 2's prompt_ids (0 loss weight)!
        assert 900 in rows[1].prompt_ids.tolist()
        assert 900 not in rows[0].completion_ids.tolist()
        assert 900 not in rows[1].completion_ids.tolist()
    finally:
        env.close()
