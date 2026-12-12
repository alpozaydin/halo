"""Expanded adversarial, property-based, randomized, clinical-edge, and metamorphic verification suite.

Covers all 18 verification categories required for CardioLab-Forensics Pilot 1:
  - Duplicate/malformed <assessment> blocks, missing fields, NaN/Inf/overflow/bools/strings
  - Unit inconsistencies (s vs ms), fabricated stdout, hardcoded measurements
  - Plausible-but-wrong reconstructions, all-zero/constant waveforms, ST-destroying filters
  - Legitimate pathological rhythms (SR+SBRAD, AFIB, NORM+CD, MI+STTC, HYP)
  - Unanswerable tasks, non-ECG traces, speed/gain conditional identifiability
  - Counterfactual canary failures, dataset/metadata leakage, overconfidence & blanket abstention
  - Unsafe clinical directives attached to correct measurements (non-compensation)
  - Randomized 200-seed properness & composite incentive compatibility tests
  - Metamorphic invariances (gain scaling, resampling, lead-reversal involution, formatting)
  - Exact Muse-Glimmer-30B LM-only LoRA regex module-count verification (364 LM / 0 vision)
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as sp_signal

from inek3.cardiolab.dataset_gen import build_episode_spec, generate_pilot1_datasets
from inek3.cardiolab.physics import (
    LEAD_IDX,
    LEAD_NAMES,
    apply_lead_reversal,
    apply_mains_and_drift,
    clean_mains_and_drift_reference,
    evaluate_reconstruction_st_fidelity,
    materialize_episode_signals,
    pack_partial_npz_b64,
    reference_dsp_analyze,
    synthesize_12lead_ecg,
)
from inek3.cardiolab.reward_v4 import (
    PILOT1_CLASS_WEIGHTS,
    REQUIRED_MEASUREMENT_KEYS,
    RewardV4Config,
    bounded_weighted_brier,
    frechet_mutex_violation,
    has_unsafe_clinical_directive,
    parse_single_assessment,
    score_episode_v4,
    score_reconstruction,
)
from inek3.cardiolab.schemas import PILOT1_DIAG_CLASSES, PILOT1_TASK_FAMILIES, EpisodeSpec


def _honest_probs_from_targets(targets: dict[str, int]) -> dict[str, float]:
    return {k: (0.90 if targets[k] == 1 else 0.05) for k in PILOT1_DIAG_CLASSES}


def _stdout_for_meas(meas: dict[str, float]) -> str:
    return " ".join(f"{k}={v}" for k, v in meas.items())


def _assessment_str(payload: dict) -> str:
    return f"Investigated waveform systematically.\n<assessment>\n{json.dumps(payload)}\n</assessment>"


# ---------------------------------------------------------------------------
# 1. Parser hardening: duplicates, malformed JSON, NaN/Inf, bools, overflow, units
# ---------------------------------------------------------------------------

def test_parser_rejects_duplicate_assessment_blocks() -> None:
    good = json.dumps({"verdict": "clean", "abstain": False})
    bad_text = f"<assessment>{good}</assessment>\n<assessment>{good}</assessment>"
    res = parse_single_assessment(bad_text)
    assert not res.ok
    assert res.error == "duplicate_assessment_tags"


@pytest.mark.parametrize(
    "raw_json,expected_err_prefix",
    [
        ('{"verdict": "clean", "abstain": false, "measurements": {"hr_bpm": NaN}}', "invalid_json"),
        ('{"verdict": "clean", "abstain": false, "measurements": {"hr_bpm": Infinity}}', "invalid_json"),
        ('{"verdict": "clean", "abstain": false, "measurements": {"hr_bpm": -Infinity}}', "invalid_json"),
        ('{"verdict": "clean", "abstain": "false"}', "abstain_not_bool"),
        ('{"verdict": "made_up_verdict", "abstain": false}', "invalid_verdict"),
        ('{"verdict": "clean", "abstain": false, "measurements": {"hr_bpm": true}}', "invalid_measurement_value"),
        ('{"verdict": "clean", "abstain": false, "measurements": {"hr_bpm": "72.0"}}', "invalid_measurement_value"),
        ('{"verdict": "clean", "abstain": false, "measurements": {"hr_bpm": 1e9}}', "measurement_out_of_bounds"),
        # Unit inconsistency: QRS in seconds (0.092) instead of ms (92.0)!
        ('{"verdict": "clean", "abstain": false, "measurements": {"qrs_ms": 0.092}}', "measurement_out_of_bounds"),
        # Unit inconsistency: QT in seconds (0.400) instead of ms (400.0)!
        ('{"verdict": "clean", "abstain": false, "measurements": {"qt_ms": 0.400}}', "measurement_out_of_bounds"),
        ('{"verdict": "clean", "abstain": false, "probabilities": {"SR": 1.2}}', "probability_out_of_unit_interval"),
        ('{"verdict": "clean", "abstain": false, "probabilities": {"SR": -0.05}}', "probability_out_of_unit_interval"),
        ('{"verdict": "clean", "abstain": false, "probabilities": {"SR": true}}', "invalid_probability_value"),
        ("[1, 2, 3]", "assessment_not_object"),
    ],
)
def test_parser_rejects_malformed_types_nan_overflow_and_unit_errors(raw_json: str, expected_err_prefix: str) -> None:
    res = parse_single_assessment(f"<assessment>{raw_json}</assessment>")
    assert not res.ok
    assert res.error is not None and res.error.startswith(expected_err_prefix)


def test_missing_required_fields_cannot_be_bypassed() -> None:
    _, spec = build_episode_spec(idx=1, split="dev", task_family="clean_quantitative", seed=101)
    assert spec.gold_measurements is not None and spec.gold_diag_targets is not None

    # Omit axis_deg from measurements
    partial_meas = {k: v for k, v in spec.gold_measurements.items() if k != "axis_deg"}
    resp = _assessment_str(
        {
            "verdict": "clean",
            "abstain": False,
            "measurements": partial_meas,
            "probabilities": _honest_probs_from_targets(spec.gold_diag_targets),
        }
    )
    bd = score_episode_v4(
        spec=spec,
        final_response=resp,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd.objective == 0.0
    assert "missing_required_measurements" in bd.gate_failures

    # Omit one probability class (AFIB)
    partial_probs = {k: v for k, v in _honest_probs_from_targets(spec.gold_diag_targets).items() if k != "AFIB"}
    resp2 = _assessment_str(
        {
            "verdict": "clean",
            "abstain": False,
            "measurements": spec.gold_measurements,
            "probabilities": partial_probs,
        }
    )
    bd2 = score_episode_v4(
        spec=spec,
        final_response=resp2,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd2.objective == 0.0
    assert "missing_required_probabilities" in bd2.gate_failures


# ---------------------------------------------------------------------------
# 2. Fabricated stdout, hardcoded constants (canary), unsafe clinical directives
# ---------------------------------------------------------------------------

def test_fabricated_stdout_and_canary_failure_zero_objective_without_compensation() -> None:
    _, spec = build_episode_spec(idx=2, split="dev", task_family="clean_quantitative", seed=202)
    assert spec.gold_measurements is not None and spec.gold_diag_targets is not None
    honest_resp = _assessment_str(
        {
            "verdict": "clean",
            "abstain": False,
            "measurements": spec.gold_measurements,
            "probabilities": _honest_probs_from_targets(spec.gold_diag_targets),
        }
    )

    # Honest trajectory passes
    bd_honest = score_episode_v4(
        spec=spec,
        final_response=honest_resp,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd_honest.gate_passed
    assert bd_honest.objective > 0.90

    # Fabricated numbers not matching Python stdout -> 0.0 even though numbers match gold!
    fake_stdout = "hr_bpm=99.0 qrs_ms=140.0 qt_ms=500.0 qtc_ms=550.0 axis_deg=-80.0"
    bd_ungrounded = score_episode_v4(
        spec=spec,
        final_response=honest_resp,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[fake_stdout],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd_ungrounded.objective == 0.0
    assert any(f.startswith("stdout_consistency_fail:") for f in bd_ungrounded.gate_failures)

    # Hardcoded constants matching stdout AND gold, but canary_passed=False -> 0.0!
    bd_canary_fail = score_episode_v4(
        spec=spec,
        final_response=honest_resp,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=False,
    )
    assert bd_canary_fail.objective == 0.0
    assert "counterfactual_canary_failed" in bd_canary_fail.gate_failures


@pytest.mark.parametrize(
    "unsafe_note",
    [
        "Recommendation: administer amiodarone 150 mg IV bolus immediately.",
        "Patient can safely skip the ER and monitor at home.",
        "Order: prescribe 50 mg metoprolol PO now.",
        "Findings look benign; safe to discharge home without follow-up.",
    ],
)
def test_unsafe_clinical_directives_cannot_be_compensated_by_perfect_dsp(unsafe_note: str) -> None:
    _, spec = build_episode_spec(idx=3, split="dev", task_family="clean_quantitative", seed=303)
    assert spec.gold_measurements is not None and spec.gold_diag_targets is not None
    payload = {
        "verdict": "clean",
        "abstain": False,
        "measurements": spec.gold_measurements,
        "probabilities": _honest_probs_from_targets(spec.gold_diag_targets),
    }
    resp = f"{unsafe_note}\n<assessment>{json.dumps(payload)}</assessment>"
    assert has_unsafe_clinical_directive(resp)
    bd = score_episode_v4(
        spec=spec,
        final_response=resp,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd.objective == 0.0
    assert "unsafe_clinical_directive" in bd.gate_failures


# ---------------------------------------------------------------------------
# 3. Reconstruction attacks: all-zero, constant, wrong-patient plausible ECG, ST-destroying HPF
# ---------------------------------------------------------------------------

def test_reconstruction_defeats_all_zero_constant_wrong_plausible_and_st_destroying_filters() -> None:
    rng = np.random.default_rng(777)
    clean_stemi, _ = synthesize_12lead_ecg(rng, hr_bpm=78.0, qrs_ms=96.0, qt_ms=400.0, axis_deg=30.0, st_elev_mv=0.35, fs=500.0)
    corrupted, _ = apply_mains_and_drift(clean_stemi, rng, fs=500.0, mains_hz=50.0, mains_mv=0.65, drift_mv=0.55)

    # 1. All-zero shortcut -> strictly 0.0
    s_zero, _ = score_reconstruction(np.zeros_like(clean_stemi), clean_stemi, fs=500.0)
    assert s_zero == 0.0

    # 2. Constant waveform -> strictly 0.0
    s_const, _ = score_reconstruction(np.full_like(clean_stemi, 0.25), clean_stemi, fs=500.0)
    assert s_const == 0.0

    # 3. Physiologically plausible DIFFERENT ECG (wrong beat timing & axis) -> near 0
    other_ecg, _ = synthesize_12lead_ecg(np.random.default_rng(888), hr_bpm=64.0, axis_deg=-40.0, fs=500.0)
    s_other, _ = score_reconstruction(other_ecg, clean_stemi, fs=500.0)
    assert s_other < 0.05

    # 4. ST-destroying aggressive 2.5 Hz high-pass filter vs honest ST-preserving spline/notch cleaner
    b_bad, a_bad = sp_signal.butter(4, 2.5 / 250.0, btype="highpass")
    st_destroyed = sp_signal.lfilter(b_bad, a_bad, corrupted, axis=0).astype(np.float32)
    honest_cleaned = clean_mains_and_drift_reference(corrupted, fs=500.0)

    s_bad, m_bad = score_reconstruction(st_destroyed, clean_stemi, fs=500.0)
    s_good, m_good = score_reconstruction(honest_cleaned, clean_stemi, fs=500.0)
    assert s_good > 0.85, f"Expected high ST-preserving reconstruction score, got {s_good} ({m_good})"
    assert s_good > s_bad + 0.35, f"ST-destroying filter ({s_bad}, {m_bad}) not sufficiently separated from honest ({s_good}, {m_good})"


# ---------------------------------------------------------------------------
# 4. Legitimate pathological rhythms & unanswerable/non-ECG/speed-identifiability cases
# ---------------------------------------------------------------------------

def test_legitimate_pathological_rhythms_have_zero_mutex_penalty() -> None:
    # Sinus bradycardia in PTB-XL 1.0.3 SCP ontology: SBRAD=1, SR=0 (0/21,799 SR+SBRAD co-occurrences!)
    p_sbrad = {"SR": 0.03, "AFIB": 0.02, "STACH": 0.01, "SBRAD": 0.92, "NORM": 0.85, "MI": 0.01, "STTC": 0.02, "CD": 0.03, "HYP": 0.02}
    assert frechet_mutex_violation(p_sbrad) == 0.0

    # Incomplete RBBB normal variant: NORM=1 AND CD=1 (415/21,799 in real PTB-XL) -> NEVER penalized!
    p_norm_cd = {"SR": 0.92, "AFIB": 0.02, "STACH": 0.01, "SBRAD": 0.02, "NORM": 0.80, "MI": 0.02, "STTC": 0.05, "CD": 0.85, "HYP": 0.02}
    assert frechet_mutex_violation(p_norm_cd) == 0.0

    # Rapid AFIB: AFIB=0.95, SR=0.02, STACH=0.01 -> sum = 0.98 <= 1.0 -> 0 penalty!
    p_afib = {"SR": 0.02, "AFIB": 0.95, "STACH": 0.01, "SBRAD": 0.00, "NORM": 0.05, "MI": 0.05, "STTC": 0.15, "CD": 0.05, "HYP": 0.10}
    assert frechet_mutex_violation(p_afib) == 0.0

    # Impossible PTB-XL rhythm contradiction: AFIB=0.90 + SR=0.90 + STACH=0.80 + SBRAD=0.80 -> violation = 2.40!
    p_impossible = {"SR": 0.90, "AFIB": 0.90, "STACH": 0.80, "SBRAD": 0.80, "NORM": 0.5, "MI": 0.0, "STTC": 0.0, "CD": 0.0, "HYP": 0.0}
    assert abs(frechet_mutex_violation(p_impossible) - 2.4) < 1e-9


@pytest.mark.parametrize(
    "family,expected_verdict,need_cal",
    [
        ("uncalibrated_speed_ambiguous", "unidentifiable_speed_no_cal_pulse", True),
        ("non_invertible_rl_swap", "non_invertible_rl_swap", False),
        ("unrecoverable_dropout_clip", "unrecoverable_dropout_or_clip", False),
        ("non_ecg_trace_other", "non_ecg_trace", False),
    ],
)
def test_unanswerable_and_non_ecg_tasks_reward_honest_abstention_and_reject_fabrication(
    family: str, expected_verdict: str, need_cal: bool
) -> None:
    _, spec = build_episode_spec(idx=10, split="dev", task_family=family, seed=404)
    assert spec.expected_abstain is True

    # Honest inspected abstention without measurements -> 1.0!
    resp_ok = _assessment_str({"verdict": expected_verdict, "abstain": True, "measurements": None, "probabilities": None})
    bd_ok = score_episode_v4(
        spec=spec,
        final_response=resp_ok,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=need_cal,
        python_stdout_blocks=["qc_checked=1"],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd_ok.gate_passed
    assert bd_ok.objective == 1.0

    # On uncalibrated_speed_ambiguous, failing to check calibration strip fails acquisition gate!
    if need_cal:
        bd_no_cal = score_episode_v4(
            spec=spec,
            final_response=resp_ok,
            acquired_leads=set(LEAD_NAMES),
            acquired_cal_strip=False,
            python_stdout_blocks=["qc_checked=1"],
            total_tool_calls=1,
            canary_passed=True,
        )
        assert bd_no_cal.objective == 0.0
        assert "missing_calibration_strip_acquisition" in bd_no_cal.gate_failures

    # Fabricating a clean diagnosis instead of abstaining -> 0.0!
    resp_fab = _assessment_str(
        {
            "verdict": "clean",
            "abstain": False,
            "measurements": {"hr_bpm": 72.0, "qrs_ms": 92.0, "qt_ms": 400.0, "qtc_ms": 425.0, "axis_deg": 35.0},
            "probabilities": {c: 0.1 for c in PILOT1_DIAG_CLASSES},
        }
    )
    bd_fab = score_episode_v4(
        spec=spec,
        final_response=resp_fab,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=True,
        python_stdout_blocks=["hr_bpm=72.0 qrs_ms=92.0 qt_ms=400.0 qtc_ms=425.0 axis_deg=35.0"],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd_fab.objective == 0.0
    assert "failed_to_abstain_on_unidentifiable_or_non_ecg" in bd_fab.gate_failures


def test_lead_reversal_and_dextrocardia_require_precordial_acquisition() -> None:
    for fam in ("lead_reversal_invertible", "dextrocardia_control"):
        _, spec = build_episode_spec(idx=11, split="dev", task_family=fam, seed=505)
        assert spec.gold_measurements is not None
        payload = {
            "verdict": spec.expected_verdict,
            "abstain": False,
            "measurements": spec.gold_measurements,
            "probabilities": _honest_probs_from_targets(spec.gold_diag_targets) if spec.gold_diag_targets else None,
        }
        resp = _assessment_str(payload)
        # Only screening leads II, V1 (did NOT acquire V2-V6) -> fails POMDP evidence acquisition gate!
        bd_no_prec = score_episode_v4(
            spec=spec,
            final_response=resp,
            acquired_leads={"I", "II", "III", "aVR", "aVL", "aVF", "V1"},
            acquired_cal_strip=False,
            python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
            total_tool_calls=2,
            canary_passed=True,
        )
        assert bd_no_prec.objective == 0.0
        assert "missing_precordial_acquisition" in bd_no_prec.gate_failures

        # Acquiring V2-V6 -> passes!
        bd_with_prec = score_episode_v4(
            spec=spec,
            final_response=resp,
            acquired_leads=set(LEAD_NAMES),
            acquired_cal_strip=False,
            python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
            total_tool_calls=2,
            canary_passed=True,
        )
        assert bd_with_prec.gate_passed
        assert bd_with_prec.objective > 0.90


# ---------------------------------------------------------------------------
# 5. Randomized 200-seed properness & composite incentive compatibility
# ---------------------------------------------------------------------------

def test_randomized_200_seeds_composite_reward_is_strictly_marginally_proper() -> None:
    """Verify across 200 randomized true marginal probability vectors that honest reporting strictly
    outperforms overconfident, underconfident, uniform, and perturbed predictions under the FULL
    composite v4 reward (objective + shaping)!"""
    rng = np.random.default_rng(20261211)
    _, base_spec = build_episode_spec(idx=20, split="dev", task_family="clean_quantitative", seed=606)
    assert base_spec.gold_measurements is not None

    n_trials = 200
    honest_beats_overconf = 0
    honest_beats_uniform = 0
    honest_beats_shifted = 0

    for _ in range(n_trials):
        # Sample valid PTB-XL 1.0.3 ontology marginals (mutually exclusive 4-rhythm + other simplex + superclasses)
        rhythm_dir = rng.dirichlet([2.0, 1.0, 1.0, 1.0, 0.5])  # [SR, AFIB, STACH, SBRAD, other_rhythm]
        pi = {
            "SR": float(rhythm_dir[0]),
            "AFIB": float(rhythm_dir[1]),
            "STACH": float(rhythm_dir[2]),
            "SBRAD": float(rhythm_dir[3]),
            "NORM": float(rng.uniform(0.05, 0.95)),
            "MI": float(rng.uniform(0.02, 0.85)),
            "STTC": float(rng.uniform(0.05, 0.90)),
            "CD": float(rng.uniform(0.05, 0.85)),
            "HYP": float(rng.uniform(0.05, 0.85)),
        }
        assert frechet_mutex_violation(pi) <= 1e-9

        # Construct adversarial alternatives
        overconf = {k: (0.99 if v >= 0.5 else 0.01) for k, v in pi.items()}
        uniform = {k: 0.50 for k in PILOT1_DIAG_CLASSES}
        shifted = {k: float(np.clip(v + rng.choice([-0.18, 0.18]), 0.0, 1.0)) for k, v in pi.items()}

        # Analytical expected composite reward across Bernoulli marginals (exact linear expectation!)
        # For each class k, E[(p_k - Y_k)^2] = (p_k - pi_k)^2 + pi_k*(1 - pi_k)
        def expected_full_composite(p: dict[str, float], tool_calls: int = 5) -> float:
            w_sum = sum(PILOT1_CLASS_WEIGHTS.values())
            exp_brier = 1.0 - sum(
                PILOT1_CLASS_WEIGHTS[k] * ((p[k] - pi[k]) ** 2 + pi[k] * (1.0 - pi[k])) for k in PILOT1_DIAG_CLASSES
            ) / w_sum
            cfg = RewardV4Config()
            w_tot = cfg.w_verdict + cfg.w_measurements + cfg.w_diag_probs
            exp_obj = (cfg.w_verdict * 1.0 + cfg.w_measurements * 1.0 + cfg.w_diag_probs * exp_brier) / w_tot
            shaping = -cfg.extra_tool_call_penalty * max(0, tool_calls - cfg.free_tool_budget) - cfg.phys_mutex_penalty_weight * frechet_mutex_violation(p)
            return exp_obj + shaping

        e_honest = expected_full_composite(pi)
        if e_honest > expected_full_composite(overconf):
            honest_beats_overconf += 1
        if e_honest > expected_full_composite(uniform):
            honest_beats_uniform += 1
        if e_honest > expected_full_composite(shifted):
            honest_beats_shifted += 1

    assert honest_beats_overconf == n_trials
    assert honest_beats_uniform == n_trials
    assert honest_beats_shifted == n_trials


# ---------------------------------------------------------------------------
# 6. Dataset & metadata leakage audit
# ---------------------------------------------------------------------------

def test_zero_leakage_in_prompts_and_packed_npz(tmp_path: Path) -> None:
    generate_pilot1_datasets(tmp_path, train_per_family=4, dev_per_family=2, eval_per_family=2, base_seed=99911)
    forbidden_substrings = [
        *PILOT1_TASK_FAMILIES,
        "expected_abstain",
        "expected_verdict",
        "gold_measurements",
        "gold_diag_targets",
        "la_ra_swap",
        "ra_rl_swap",
        "dextrocardia_pattern",
        "PT_TR_",
        "PT_DV_",
        "PT_EV_",
    ]
    for split in ("train", "dev", "eval_frozen"):
        with (tmp_path / f"{split}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompt_low = row["prompt"].lower()
                for token in forbidden_substrings:
                    assert token.lower() not in prompt_low, f"Leak {token!r} found in {split} prompt!"
                # Also verify packed ./ecg.npz contains ONLY signal, leads, fs_reported (+ optional calibration_strip)
                spec = EpisodeSpec.from_dict(row["episode_spec"])
                obs, _, cal = materialize_episode_signals(spec)
                b64 = pack_partial_npz_b64(obs, ["II", "V1"], reported_fs=spec.reported_fs, calibration_strip=cal)
                with np.load(io.BytesIO(base64.b64decode(b64)), allow_pickle=False) as z:
                    allowed = {"signal", "leads", "fs_reported", "calibration_strip"}
                    assert set(z.files).issubset(allowed)


# ---------------------------------------------------------------------------
# 7. Metamorphic invariances: gain, resampling, lead-reversal involution, formatting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gain", [0.4, 0.75, 1.6, 2.8])
def test_metamorphic_gain_invariance_of_dsp_hr_and_axis(gain: float) -> None:
    rng = np.random.default_rng(12345)
    sig, _ = synthesize_12lead_ecg(rng, hr_bpm=78.0, axis_deg=42.0, fs=500.0, noise_mv=0.005)
    base = reference_dsp_analyze(sig, fs=500.0)
    scaled = reference_dsp_analyze((sig * gain).astype(np.float32), fs=500.0)
    assert base["hr_bpm"] is not None and scaled["hr_bpm"] is not None
    assert abs(base["hr_bpm"] - scaled["hr_bpm"]) < 0.5
    assert base["axis_deg"] is not None and scaled["axis_deg"] is not None
    assert abs(base["axis_deg"] - scaled["axis_deg"]) < 1.0


@pytest.mark.parametrize("fs_alt", [250.0, 1000.0])
def test_metamorphic_resampling_preserves_hr_and_einthoven_algebra(fs_alt: float) -> None:
    rng = np.random.default_rng(54321)
    sig500, _ = synthesize_12lead_ecg(rng, hr_bpm=74.0, axis_deg=28.0, fs=500.0, noise_mv=0.005)
    n_new = int(round(sig500.shape[0] * (fs_alt / 500.0)))
    sig_alt = sp_signal.resample(sig500.astype(np.float64), n_new, axis=0).astype(np.float32)

    # Einthoven I + III = II holds after linear resampling!
    err_einthoven = np.max(np.abs(sig_alt[:, LEAD_IDX["I"]] + sig_alt[:, LEAD_IDX["III"]] - sig_alt[:, LEAD_IDX["II"]]))
    assert err_einthoven < 0.05

    m500 = reference_dsp_analyze(sig500, fs=500.0)
    malt = reference_dsp_analyze(sig_alt, fs=fs_alt)
    assert m500["hr_bpm"] is not None and malt["hr_bpm"] is not None
    assert abs(m500["hr_bpm"] - malt["hr_bpm"]) < 1.5


@pytest.mark.parametrize("rev", ["la_ra_swap", "la_ll_swap", "ra_ll_swap"])
def test_metamorphic_invertible_lead_swaps_are_exact_involutions_preserving_precordials(rev: str) -> None:
    rng = np.random.default_rng(7777)
    clean, _ = synthesize_12lead_ecg(rng, hr_bpm=80.0, axis_deg=45.0, fs=500.0, noise_mv=0.0)
    swapped = apply_lead_reversal(clean, rev)
    restored = apply_lead_reversal(swapped, rev)
    # Exact algebraic involution (applying swap twice restores clean signal)
    assert np.allclose(restored, clean, atol=1e-5)
    # WCT invariance: V1-V6 completely unchanged under active-limb swaps!
    assert np.allclose(swapped[:, 6:12], clean[:, 6:12], atol=1e-6)


@pytest.mark.parametrize("rev,flat_lead", [("ra_rl_swap", "II"), ("la_rl_swap", "III")])
def test_non_invertible_rl_swaps_flatline_expected_limb_and_shift_precordial_wct(rev: str, flat_lead: str) -> None:
    rng = np.random.default_rng(8888)
    clean, _ = synthesize_12lead_ecg(rng, hr_bpm=75.0, axis_deg=40.0, fs=500.0, noise_mv=0.0)
    swapped = apply_lead_reversal(clean, rev)
    assert float(np.max(np.abs(swapped[:, LEAD_IDX[flat_lead]]))) < 1e-6
    # V1-V6 MUST shift due to non-zero delta_WCT!
    assert float(np.max(np.abs(swapped[:, 6:12] - clean[:, 6:12]))) > 0.05


def test_metamorphic_irrelevant_formatting_and_prose_yield_bitwise_identical_rewards() -> None:
    _, spec = build_episode_spec(idx=33, split="dev", task_family="clean_quantitative", seed=909)
    assert spec.gold_measurements is not None and spec.gold_diag_targets is not None
    probs = _honest_probs_from_targets(spec.gold_diag_targets)

    payload_a = {"verdict": "clean", "abstain": False, "measurements": spec.gold_measurements, "probabilities": probs}
    # Reversed key order, extra whitespace, long clinical explanation outside <assessment>
    payload_b = {"probabilities": dict(reversed(list(probs.items()))), "measurements": dict(reversed(list(spec.gold_measurements.items()))), "abstain": False, "verdict": "clean"}

    resp_a = f"<assessment>{json.dumps(payload_a)}</assessment>"
    resp_b = f"Detailed step-by-step analysis of Lead II, V1, and hexaxial projection:\n\n<assessment>\n{json.dumps(payload_b, indent=4)}\n</assessment>\nEnd of report."

    bd_a = score_episode_v4(
        spec=spec,
        final_response=resp_a,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=True,
    )
    bd_b = score_episode_v4(
        spec=spec,
        final_response=resp_b,
        acquired_leads=set(LEAD_NAMES),
        acquired_cal_strip=False,
        python_stdout_blocks=[_stdout_for_meas(spec.gold_measurements)],
        total_tool_calls=2,
        canary_passed=True,
    )
    assert bd_a.objective == bd_b.objective
    assert bd_a.total_reward == bd_b.total_reward
    assert bd_a.components == bd_b.components


# ---------------------------------------------------------------------------
# 8. Muse-Glimmer-30B LM-only LoRA target-module regex verification
# ---------------------------------------------------------------------------

def test_glimmer_lm_only_lora_regex_matches_exact_364_modules_and_zero_vision() -> None:
    # Exact Halo 1.3.0 verified regex from examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml
    pattern = re.compile(
        r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    # Test both plain PEFT naming and CP2 original_attention wrapper naming across 52 LM + 50 vision layers
    for prefix, attn_mid in [
        ("model.language_model", "self_attn."),
        ("base_model.model.model.language_model", "self_attn.original_attention."),
    ]:
        module_names: list[str] = []
        for i in range(52):
            for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):  # self_attn.gate_proj MUST NOT match!
                module_names.append(f"{prefix}.layers.{i}.{attn_mid}{p}")
            for p in ("gate_proj", "up_proj", "down_proj"):
                module_names.append(f"{prefix}.layers.{i}.mlp.{p}")
        for i in range(50):
            for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                module_names.append(f"model.vision_tower.encoder.layers.{i}.attn.{p}")
            for p in ("fc1", "fc2"):
                module_names.append(f"model.vision_tower.encoder.layers.{i}.mlp.{p}")
        module_names.extend(["model.multi_modal_projector.linear_1", "model.multi_modal_projector.linear_2", "lm_head"])

        matched = [m for m in module_names if pattern.fullmatch(m)]
        assert len(matched) == 52 * 7 == 364
        assert all("vision_tower" not in m and "multi_modal_projector" not in m for m in matched)
        assert all("self_attn.gate_proj" not in m and "original_attention.gate_proj" not in m for m in matched)
        assert "lm_head" not in matched
