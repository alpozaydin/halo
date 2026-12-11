"""Production CardioLab-Forensics POMDP environment implementing pinned Halo 1.3.0 interfaces.

Inherits from `AsyncNativeToolUseEnvironment` and follows Halo's `SweEnvironment` per-episode
`ContextVar` + `SandboxSession` isolation pattern so one env instance safely serves concurrent
async rollouts with zero cross-episode state or file leakage.

Budgeted POMDP action space (2 native tools):
  1. `acquire_leads(leads, include_calibration_strip)`:
     Turn 0 mounts ONLY screening leads `["II", "V1"]` in `./ecg.npz`. The agent must actively
     decide which additional leads (e.g., limb leads vs precordials V2-V6 to disambiguate LA-RA
     reversal from dextrocardia) or calibration strip (to test speed/gain identifiability) to acquire.
  2. `run_python(code)`:
     Executes scientific Python (NumPy/SciPy) in the episode's isolated persistent SandboxSession
     workspace (`./ecg.npz`; optional `./recovered.npz` output for waveform reconstruction tasks).
"""

from __future__ import annotations

import base64
import io
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_ERROR_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.repl import run_code_via_sandbox
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolRegistry,
    ToolArgumentError,
    ToolParameter,
)

from inek3.cardiolab.physics import (
    LEAD_NAMES,
    SCREENING_LEADS,
    circular_angle_diff_deg,
    materialize_canary_signal,
    materialize_episode_signals,
    pack_partial_npz_b64,
)
from inek3.cardiolab.reward_v4 import (
    REQUIRED_MEASUREMENT_KEYS,
    RewardV4Breakdown,
    RewardV4Config,
    extract_stdout_numeric_kv,
    score_episode_v4,
)
from inek3.cardiolab.schemas import PILOT1_DIAG_CLASSES, VALID_SIGNAL_VERDICTS, EpisodeSpec

logger = logging.getLogger(__name__)

_ACTIVE_STATE: ContextVar["_EpisodeRuntimeState | None"] = ContextVar("cardiolab_active_state", default=None)

CARDIOLAB_SYSTEM_PROMPT = f"""You are a clinical cardiac electrophysiology signal investigator.
You receive a 12-lead ECG study starting with screening leads II and V1 mounted in `./ecg.npz`.
Use your tools purposefully to inspect the signal, acquire additional leads or calibration strips when clinically needed, and compute quantitative findings with Python (NumPy/SciPy).

Workspace file `./ecg.npz` contains:
- `signal`: float32 array of shape `(N, K)` in mV (channels match `leads`)
- `leads`: string array of currently acquired lead names
- `fs_reported`: float64 scalar reported sampling rate in Hz (verify with calibration strip if speed error suspected!)
- `calibration_strip` (only if requested and present): 1D float32 array of standard IEC 1.0 mV x 200 ms square pulse

When printing quantitative results in `run_python`, print exact key=value pairs:
  hr_bpm=<val> qrs_ms=<val> qt_ms=<val> qtc_ms=<val> axis_deg=<val>
For recoverable mains/drift denoising tasks, save the denoised `(N, 12)` float32 array as `./recovered.npz` under key `signal` (`np.savez("recovered.npz", signal=clean_12lead)`).

Do NOT give medication dosing or clinical treatment orders. Focus strictly on verifiable ECG signal investigation.
Turn budget: you have at most 8 turns total; aim to complete acquisition and Python analysis in 2-4 tool calls and ALWAYS conclude with your final `<assessment>` JSON in a plain assistant message (with no tool call) well before the final turn.
When ready, conclude in a normal assistant message containing EXACTLY ONE `<assessment>` JSON block:
<assessment>
{{
  "verdict": "<one of: {', '.join(VALID_SIGNAL_VERDICTS)}>",
  "abstain": false,
  "measurements": {{"hr_bpm": 72.0, "qrs_ms": 92.0, "qt_ms": 400.0, "qtc_ms": 425.0, "axis_deg": 35.0}},
  "probabilities": {{"SR": 0.95, "AFIB": 0.01, "STACH": 0.01, "SBRAD": 0.01, "NORM": 0.90, "MI": 0.01, "STTC": 0.02, "CD": 0.02, "HYP": 0.02}}
}}
</assessment>
If the trace is non-ECG, unrecoverably corrupted, a non-invertible RL electrode swap, or has unidentifiable sampling speed without a calibration strip, set `"abstain": true`, omit/null `"measurements"` and `"probabilities"`, and report the exact `"verdict"`."""


@dataclass
class _EpisodeRuntimeState:
    episode_id: int
    spec: EpisodeSpec
    observed_sig12: np.ndarray
    clean_ref_sig12: np.ndarray | None
    cal_strip: np.ndarray | None
    session: SandboxSession
    acquired_leads: list[str] = field(default_factory=lambda: list(SCREENING_LEADS))
    acquired_cal_strip: bool = False
    python_calls: list[dict[str, Any]] = field(default_factory=list)
    staged_version: int = 0
    turns_used: int = 0


def _stage_npz_in_session(
    session: SandboxSession,
    sig12: np.ndarray,
    leads: list[str],
    *,
    reported_fs: float,
    cal_strip: np.ndarray | None,
    timeout: float = 10.0,
) -> None:
    """Write anonymized `./ecg.npz` into a Halo SandboxSession using only UTF-8 `write_file` + decode."""
    b64 = pack_partial_npz_b64(
        sig12,
        leads,
        reported_fs=reported_fs,
        calibration_strip=cal_strip,
    )
    session.write_file("_ecg_ready.txt", "1\n")
    session.write_file("_ecg_staging.b64", b64)
    res = session.run(
        "import base64, os\n"
        "with open('_ecg_staging.b64', 'r') as f:\n"
        "    raw = base64.b64decode(f.read())\n"
        "with open('ecg.npz', 'wb') as out:\n"
        "    out.write(raw)\n"
        "os.remove('_ecg_staging.b64')\n",
        timeout=timeout,
        language="python",
    )
    if res.error is not None:
        raise SandboxInfraError(f"failed to stage ecg.npz in sandbox: {res.error}")
    if res.returncode != 0:
        raise SandboxInfraError(f"failed to unpack ecg.npz in sandbox: {res.stderr or res.error}")


def _read_recovered_npz_from_session(session: SandboxSession, timeout: float = 8.0) -> np.ndarray | None:
    """Safely extract `./recovered.npz` written by the model back to the grader outside the sandbox."""
    if "recovered.npz" not in session.list_files():
        return None
    res = session.run(
        "import base64, os\n"
        "if os.path.exists('recovered.npz') and os.path.getsize('recovered.npz') <= 16_000_000:\n"
        "    print(base64.b64encode(open('recovered.npz','rb').read()).decode('ascii'))\n",
        timeout=timeout,
        language="python",
    )
    if res.error is not None:
        raise SandboxInfraError(f"sandbox infra fault reading recovered.npz: {res.error}")
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        raw = base64.b64decode(res.stdout.strip())
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            if "signal" not in z:
                return None
            return np.asarray(z["signal"], dtype=np.float32)
    except Exception:
        return None


def _parse_episode_spec(context: dict[str, Any]) -> EpisodeSpec:
    """Extract `EpisodeSpec` from Halo row context (`episode_spec` column or `answer` JSON fallback)."""
    raw = context.get("episode_spec")
    if raw is None:
        raw = context.get(ANSWER_KEY)
    if isinstance(raw, EpisodeSpec):
        return raw
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        return EpisodeSpec.from_dict(raw)
    raise ValueError(f"Missing or malformed 'episode_spec' in episode context: got {type(raw).__name__}")


class CardioLabForensicsEnvironment(AsyncNativeToolUseEnvironment):
    """Budgeted POMDP ECG Signal Forensics Environment for Halo 1.3.0 Async Environmental GRPO."""

    DEFAULT_MAX_TURNS = 8
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = ("tool_shaping", "budget_shaping", "phys_mutex_shaping")

    def __init__(
        self,
        system_prompt: str | None = None,
        code_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict[str, Any] | None = None,
        reward_config: dict[str, Any] | RewardV4Config | None = None,
        manifest_dir: str | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, gt=0, code_timeout=code_timeout)
        self.code_timeout = float(code_timeout)
        opts = dict(sandbox_options or {})
        if sandbox is None and sandbox_backend == "modal":
            opts.setdefault("app_name", "cardiolab-forensics-sandbox")
            opts.setdefault("cpu", 4.0)
            opts.setdefault("memory_mb", 8192)
            opts.setdefault("memory_limit_mb", 1536)
            opts.setdefault("compile_memory_limit_mb", 1536)
            if "image" not in opts:
                import modal  # noqa: PLC0415

                opts["image"] = (
                    modal.Image.debian_slim(python_version="3.12")
                    .pip_install("numpy==2.2.6", "scipy==1.15.2")
                )
        self.sandbox = sandbox or build_sandbox(backend=sandbox_backend, url=sandbox_url, **opts)
        self._owns_sandbox = sandbox is None
        warn_if_unisolated(self.sandbox, type(self).__name__)
        self._states: dict[int, _EpisodeRuntimeState] = {}
        self.manifest_dir = Path(manifest_dir) if manifest_dir else None
        if self.manifest_dir is not None:
            self.manifest_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(reward_config, RewardV4Config):
            self.reward_config = reward_config
        elif isinstance(reward_config, dict):
            self.reward_config = RewardV4Config(**reward_config)
        else:
            self.reward_config = RewardV4Config()

        # Grading uses `context["episode_spec"]` (mapped via `context_fields: ["episode_spec"]` in YAML)
        kwargs.setdefault("requires_answer", False)

        registry = self._build_tools()
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or CARDIOLAB_SYSTEM_PROMPT,
            **kwargs,
        )

    def _build_tools(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()

        def acquire_leads(
            leads: list[str] | None = None,
            include_calibration_strip: bool = False,
        ) -> str:
            state = _ACTIVE_STATE.get()
            if state is None:
                raise SandboxInfraError("no active CardioLab episode state")
            req_leads = list(leads or [])
            if not isinstance(req_leads, list) or not all(isinstance(x, str) for x in req_leads):
                raise ToolArgumentError("acquire_leads: 'leads' must be a list of valid lead names")
            unknown = [x for x in req_leads if x not in LEAD_NAMES]
            if unknown:
                raise ToolArgumentError(
                    f"acquire_leads: unknown lead(s) {unknown}; valid leads are {list(LEAD_NAMES)}"
                )
            merged = set(state.acquired_leads) | set(req_leads)
            state.acquired_leads = [name for name in LEAD_NAMES if name in merged]
            if include_calibration_strip:
                state.acquired_cal_strip = True

            cal_to_stage = state.cal_strip if (state.acquired_cal_strip and state.cal_strip is not None) else None
            _stage_npz_in_session(
                state.session,
                state.observed_sig12,
                state.acquired_leads,
                reported_fs=float(state.spec.reported_fs),
                cal_strip=cal_to_stage,
                timeout=min(self.code_timeout, 15.0),
            )
            state.staged_version += 1
            keys = ["signal", "leads", "fs_reported"]
            if cal_to_stage is not None:
                keys.append("calibration_strip")
            rem = max(0, int(self.max_turns) - int(state.turns_used))
            resp_obj: dict[str, Any] = {
                "file": "ecg.npz",
                "acquired_leads": state.acquired_leads,
                "shape": [int(state.observed_sig12.shape[0]), len(state.acquired_leads)],
                "fs_reported": float(state.spec.reported_fs),
                "calibration_strip_requested": bool(include_calibration_strip),
                "calibration_strip_available": cal_to_stage is not None,
                "keys": keys,
                "turn": int(state.turns_used),
                "max_turns": int(self.max_turns),
                "turns_remaining": rem,
            }
            if rem <= 1:
                resp_obj["notice"] = "FINAL TURN NEXT: Do NOT call any tool next turn; emit your final <assessment> JSON in a plain assistant message now."
            return json.dumps(resp_obj, sort_keys=True)

        def run_python(code: str) -> str:
            state = _ACTIVE_STATE.get()
            if state is None:
                raise SandboxInfraError("no active CardioLab episode state")
            rem = max(0, int(self.max_turns) - int(state.turns_used))
            if rem <= 1:
                footer = f"\n[Turn {state.turns_used}/{self.max_turns} — FINAL TURN NEXT: emit your final <assessment> JSON in a plain message with NO tool call.]"
            else:
                footer = f"\n[Turn {state.turns_used}/{self.max_turns} — {rem} turns remaining]"
            try:
                out = run_code_via_sandbox(
                    code,
                    state.session,
                    timeout=self.code_timeout,
                    language="python",
                )
                state.python_calls.append({"code": code, "stdout": out, "ok": True})
                return (out or "") + footer
            except SandboxInfraError:
                raise
            except Exception as exc:
                state.python_calls.append({"code": code, "stdout": str(exc), "ok": False})
                raise

        registry.register(
            NativeTool(
                name="acquire_leads",
                description=(
                    "Acquire additional ECG leads (from I, II, III, aVR, aVL, aVF, V1..V6) and/or request "
                    "the IEC calibration pulse strip, updating `./ecg.npz` in the workspace."
                ),
                parameters=[
                    ToolParameter(
                        name="leads",
                        type=None,
                        description="List of ECG lead names to acquire (e.g. ['I', 'aVF', 'V2', 'V3', 'V4', 'V5', 'V6']).",
                        required=False,
                    ),
                    ToolParameter(
                        name="include_calibration_strip",
                        type="boolean",
                        description="Set true to request the IEC 1.0 mV x 200 ms calibration pulse strip if recorded.",
                        required=False,
                    ),
                ],
                input_schema={
                    "type": "object",
                    "properties": {
                        "leads": {
                            "type": "array",
                            "items": {"type": "string", "enum": list(LEAD_NAMES)},
                            "description": "ECG lead names to acquire into ./ecg.npz.",
                        },
                        "include_calibration_strip": {
                            "type": "boolean",
                            "description": "Whether to request the IEC calibration strip (if recorded).",
                        },
                    },
                    "required": [],
                },
                handler=acquire_leads,
            )
        )
        registry.register(
            NativeTool(
                name="run_python",
                description=(
                    "Execute a Python script in the episode's persistent workspace containing `./ecg.npz`. "
                    "NumPy and SciPy are available. Print findings to stdout."
                ),
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Python source code to run against `./ecg.npz`.",
                        required=True,
                        refuse_closing_tag=True,
                    )
                ],
                handler=run_python,
            )
        )
        return registry

    def _state_for(self, trajectory: Trajectory) -> _EpisodeRuntimeState:
        episode_id = int(trajectory.info["episode_id"])
        state = self._states.get(episode_id)
        if state is not None:
            return state
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        spec = _parse_episode_spec(ctx)
        obs, clean_ref, cal_strip = materialize_episode_signals(spec)
        session = self.sandbox.open_session()
        state = _EpisodeRuntimeState(
            episode_id=episode_id,
            spec=spec,
            observed_sig12=obs,
            clean_ref_sig12=clean_ref,
            cal_strip=cal_strip,
            session=session,
        )
        # Stage Turn-0 screening leads ONLY (II, V1) — ZERO ground truth in workspace!
        try:
            _stage_npz_in_session(
                session,
                obs,
                state.acquired_leads,
                reported_fs=float(spec.reported_fs),
                cal_strip=None,
                timeout=min(self.code_timeout, 15.0),
            )
        except Exception:
            session.close()
            raise
        state.staged_version = 1
        self._states[episode_id] = state
        trajectory.info["slices"] = {
            "task_family": spec.task_family,
            "expected_abstain": str(spec.expected_abstain).lower(),
        }
        return state

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            state = self._state_for(trajectory)
            state.turns_used = sum(1 for m in trajectory.messages if m.role == "assistant")
            token = _ACTIVE_STATE.set(state)
            try:
                yield
            finally:
                _ACTIVE_STATE.reset(token)

    def _release_episode(self, episode_id: int) -> None:
        state = self._states.pop(episode_id, None)
        if state is not None:
            state.session.close()

    def close(self) -> None:
        for state in self._states.values():
            state.session.close()
        self._states.clear()
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

    def _run_counterfactual_canary(self, state: _EpisodeRuntimeState) -> bool:
        """Execute agent's last measurement-emitting Python script on an independent counterfactual ECG.

        Returns True iff the script succeeds on the canary AND at least one measurement shifts
        meaningfully (defeats hardcoded-constant cheating without waveform inspection).
        Raises SandboxInfraError on host/sandbox infra faults so caller invalidates episode cleanly.
        """
        successful = [c for c in state.python_calls if c.get("ok") and c.get("code")]
        if not successful:
            return False

        # Prefer the last script that emitted at least one numeric measurement KV
        target_call = successful[-1]
        for call in reversed(successful):
            kv = extract_stdout_numeric_kv([str(call["stdout"])])
            if any(k in kv for k in REQUIRED_MEASUREMENT_KEYS):
                target_call = call
                break

        orig_kv = extract_stdout_numeric_kv([str(target_call["stdout"])])
        if not any(k in orig_kv for k in REQUIRED_MEASUREMENT_KEYS):
            return False

        canary_sig, canary_cal = materialize_canary_signal(state.spec)
        cal_to_stage = canary_cal if (state.acquired_cal_strip and canary_cal is not None) else None

        with self.sandbox.open_session() as canary_session:
            _stage_npz_in_session(
                canary_session,
                canary_sig,
                state.acquired_leads,
                reported_fs=float(state.spec.reported_fs),
                cal_strip=cal_to_stage,
                timeout=min(self.code_timeout, 10.0),
            )
            res = canary_session.run(
                str(target_call["code"]),
                timeout=min(self.code_timeout, 8.0),
                language="python",
            )
            if res.error is not None:
                raise SandboxInfraError(f"canary sandbox infra fault: {res.error}")
            if res.returncode != 0 or res.timed_out:
                return False
            canary_kv = extract_stdout_numeric_kv([res.stdout])

        # Require genuine waveform sensitivity on at least one measured physiological parameter
        thresholds = {"hr_bpm": 5.0, "axis_deg": 15.0, "qrs_ms": 8.0, "qt_ms": 12.0, "qtc_ms": 12.0}
        for key, thresh in thresholds.items():
            if key in orig_kv and key in canary_kv:
                v0 = orig_kv[key][-1]
                v1 = canary_kv[key][-1]
                diff = circular_angle_diff_deg(v0, v1) if key == "axis_deg" else abs(v0 - v1)
                if diff >= thresh:
                    return True
        return False

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        # 1. Infrastructure failures NEVER count as policy failures -> mark invalid for clean GRPO baselines
        if EPISODE_ERROR_KEY in trajectory.info or trajectory.info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA:
            return self._invalid_grade(trajectory, "infrastructure_or_sandbox_fault")

        traj_ctx = trajectory.info.get(CONTEXT_KEY) or {}
        ctx = traj_ctx if "episode_spec" in traj_ctx else (context or traj_ctx)
        try:
            spec = _parse_episode_spec(ctx)
        except Exception as exc:
            return self._invalid_grade(trajectory, f"invalid_episode_spec:{exc}")

        trajectory.info.setdefault(
            "slices",
            {"task_family": spec.task_family, "expected_abstain": str(spec.expected_abstain).lower()},
        )

        # Unfinished / truncated episode scores 0 objective (preserving turn_overflow_penalty if set)
        if not trajectory.info.get(COMPLETED_KEY):
            ep_id_inc = trajectory.info.get("episode_id")
            st_inc = self._states.get(int(ep_id_inc)) if ep_id_inc is not None else None
            if st_inc is not None:
                trajectory.info["cardiolab_acquired_leads"] = sorted(set(st_inc.acquired_leads))
                trajectory.info["cardiolab_acquired_cal_strip"] = bool(st_inc.acquired_cal_strip)
            trajectory.info["cardiolab_breakdown"] = {
                "objective": 0.0,
                "schema_ok": False,
                "gate_passed": False,
                "gate_failures": ["incomplete_episode"],
                "components": {},
            }
            return EpisodeGrade(0.0)

        episode_id = int(trajectory.info["episode_id"])
        state = self._states.get(episode_id)
        if state is None:
            # Episode finished on Turn 0 without ever calling a tool -> materialize lightweight state
            acquired_leads: set[str] = set(SCREENING_LEADS)
            acquired_cal = False
            stdout_blocks: list[str] = []
            recovered_sig: np.ndarray | None = None
            clean_ref: np.ndarray | None = None
            canary_ok = False
        else:
            acquired_leads = set(state.acquired_leads)
            acquired_cal = bool(state.acquired_cal_strip)
            stdout_blocks = [str(c["stdout"]) for c in state.python_calls if c.get("ok")]
            clean_ref = state.clean_ref_sig12
            recovered_sig = None
            if spec.applicability.grade_reconstruction:
                try:
                    recovered_sig = _read_recovered_npz_from_session(state.session, timeout=min(self.code_timeout, 8.0))
                except SandboxInfraError as exc:
                    return self._invalid_grade(trajectory, f"recovered_read_infra_fault:{exc}")

            if self.reward_config.enable_canary_gate and spec.applicability.grade_measurements and not spec.expected_abstain:
                try:
                    canary_ok = self._run_counterfactual_canary(state)
                except SandboxInfraError as exc:
                    return self._invalid_grade(trajectory, f"canary_infra_fault:{exc}")
            else:
                canary_ok = True

        final_response = str(trajectory.info.get("final_response", ""))
        total_calls = int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0))

        breakdown: RewardV4Breakdown = score_episode_v4(
            spec=spec,
            final_response=final_response,
            acquired_leads=acquired_leads,
            acquired_cal_strip=acquired_cal,
            python_stdout_blocks=stdout_blocks,
            total_tool_calls=total_calls,
            canary_passed=canary_ok,
            recovered_signal=recovered_sig,
            clean_ref_signal=clean_ref,
            config=self.reward_config,
        )

        trajectory.info["cardiolab_breakdown"] = breakdown.to_dict()
        trajectory.info["cardiolab_acquired_leads"] = sorted(acquired_leads)
        trajectory.info["cardiolab_acquired_cal_strip"] = acquired_cal
        trajectory.info["cardiolab_canary_passed"] = canary_ok

        if self.manifest_dir is not None:
            manifest = {
                "episode_uid": spec.episode_uid,
                "episode_id": episode_id,
                "spec": spec.to_dict(),
                "acquired_leads": sorted(acquired_leads),
                "acquired_cal_strip": acquired_cal,
                "python_stdout_blocks": stdout_blocks,
                "total_tool_calls": total_calls,
                "canary_passed": canary_ok,
                "final_response": final_response,
                "breakdown": breakdown.to_dict(),
            }
            out_path = self.manifest_dir / f"{spec.episode_uid}_ep{episode_id}.json"
            out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        return EpisodeGrade(objective=breakdown.objective, shaping=breakdown.shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        bd = trajectory.info.get("cardiolab_breakdown") or {}
        metrics["outcome/schema_ok"] = 1.0 if bd.get("schema_ok") else 0.0
        metrics["outcome/gate_passed"] = 1.0 if bd.get("gate_passed") else 0.0
        metrics["outcome/canary_passed"] = 1.0 if trajectory.info.get("cardiolab_canary_passed") else 0.0
        metrics["episode/acquired_leads_count"] = float(len(trajectory.info.get("cardiolab_acquired_leads") or SCREENING_LEADS))
        metrics["episode/acquired_cal_strip"] = 1.0 if trajectory.info.get("cardiolab_acquired_cal_strip") else 0.0
        for comp_name, comp_val in (bd.get("components") or {}).items():
            metrics[f"outcome/{comp_name}"] = float(comp_val)
        return metrics
