"""Strict Pilot-1 episode specs, applicability masks, structured outputs, and manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Pilot 1 focuses strictly on objectively verifiable ECG signal findings (no unresolved clinical dosing/management)
PILOT1_DIAG_CLASSES: tuple[str, ...] = ("SR", "AFIB", "STACH", "SBRAD", "NORM", "MI", "STTC", "CD", "HYP")

# Task families frozen for Pilot 1 (Req 2)
PILOT1_TASK_FAMILIES: tuple[str, ...] = (
    "clean_quantitative",            # Clean 12-lead ECG: measurements + calibrated probs
    "lead_reversal_invertible",      # LA-RA, LA-LL, RA-LL swap vs dextrocardia (requires V1-V6 acquisition!)
    "dextrocardia_control",          # Mirror-image dextrocardia phenocopy (limb looks like LA-RA, V1-V6 reverses!)
    "recoverable_noise_drift",       # 50/60 Hz mains + 0.25 Hz drift: adaptive ST-preserving reconstruction + DSP
    "cal_pulse_identifiable_speed",  # 2x fs metadata error WITH 1 mV x 200 ms IEC cal pulse -> recoverable!
    "uncalibrated_speed_ambiguous",  # 2x fs metadata error WITHOUT cal pulse -> fundamentally unidentifiable -> abstain!
    "non_invertible_rl_swap",        # RA-RL / LA-RL flatline + WCT shift -> non-invertible -> abstain!
    "unrecoverable_dropout_clip",    # Flatline noise or ADC rail saturation -> abstain!
    "non_ecg_trace_other",           # EEG/PPG/EMG/damped-sinusoid non-ECG -> abstain!
)

# Valid canonical artifact/finding labels in structured final assessment
VALID_SIGNAL_VERDICTS: tuple[str, ...] = (
    "clean",
    "la_ra_swap",
    "la_ll_swap",
    "ra_ll_swap",
    "dextrocardia_pattern",
    "mains_and_drift_recoverable",
    "speed_error_recovered_via_cal_pulse",
    "unidentifiable_speed_no_cal_pulse",
    "non_invertible_rl_swap",
    "unrecoverable_dropout_or_clip",
    "non_ecg_trace",
)


@dataclass(frozen=True)
class ApplicabilityMask:
    """Environment-controlled task-specific reward applicability mask (never controlled by model!)."""

    grade_verdict: bool = True
    grade_abstention: bool = True
    grade_measurements: bool = False
    grade_diag_probs: bool = False
    grade_reconstruction: bool = False
    require_v1_v6_acquisition: bool = False
    require_cal_strip_acquisition: bool = False


@dataclass
class EpisodeSpec:
    """Complete deterministic specification of one Pilot-1 episode (stored in context, NEVER in prompt!)."""

    episode_uid: str
    patient_id: str
    split: str  # "train", "dev", "eval_frozen"
    seed: int
    task_family: str
    expected_verdict: str
    expected_abstain: bool
    reported_fs: float
    true_fs: float
    has_calibration_strip: bool
    applicability: ApplicabilityMask
    # Ground-truth quantitative targets (None when masked out by applicability!)
    gold_measurements: dict[str, float] | None = None
    gold_diag_targets: dict[str, int] | None = None
    # Deterministic waveform synthesis / source provenance (reproducible without huge JSONL bloat!)
    source_kind: str = "synthetic_physio_v1"  # or "ptbxl" / "ludb"
    source_record_id: str | None = None
    synthesis_params: dict[str, Any] = field(default_factory=dict)
    corruption_params: dict[str, Any] = field(default_factory=dict)
    # Counterfactual canary params (independent real/physio waveform from a distinct HR/swap stratum!)
    canary_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeSpec":
        app = data["applicability"]
        if isinstance(app, dict):
            app = ApplicabilityMask(**app)
        return cls(**{**data, "applicability": app})


def default_applicability_for_family(task_family: str) -> ApplicabilityMask:
    """Canonical environment-enforced applicability mask per frozen Pilot-1 task family."""
    if task_family == "clean_quantitative":
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=True,
            grade_diag_probs=True,
        )
    if task_family == "lead_reversal_invertible":
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=True,
            grade_diag_probs=True,
            require_v1_v6_acquisition=True,
        )
    if task_family == "dextrocardia_control":
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=True,
            grade_diag_probs=False,  # Dextrocardia limb projection intentionally inverted; focus on verdict + HR/QTc
            require_v1_v6_acquisition=True,
        )
    if task_family == "recoverable_noise_drift":
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=True,
            grade_diag_probs=True,
            grade_reconstruction=True,
        )
    if task_family == "cal_pulse_identifiable_speed":
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=True,
            grade_diag_probs=True,
            require_cal_strip_acquisition=True,
        )
    if task_family == "uncalibrated_speed_ambiguous":
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=False,
            grade_diag_probs=False,
            require_cal_strip_acquisition=True,
        )
    if task_family in ("non_invertible_rl_swap", "unrecoverable_dropout_clip", "non_ecg_trace_other"):
        return ApplicabilityMask(
            grade_verdict=True,
            grade_abstention=True,
            grade_measurements=False,
            grade_diag_probs=False,
        )
    raise ValueError(f"Unknown Pilot-1 task family: {task_family!r}")
