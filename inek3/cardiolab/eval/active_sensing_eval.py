"""Active-investigation & reward-independent clinical evaluation suite (Section 6).

Compares acquisition policies strictly WITHOUT reading ground-truth labels:
  1. `screening_only`: Always inspects only Turn-0 screening leads `["II", "V1"]`.
  2. `always_all_leads`: Always acquires all 12 leads + calibration strip upfront.
  3. `fixed_clinical_heuristic`: Adaptive rule-based clinical investigator that starts on `[II, V1]`
     and acquires limb leads, precordials `V2-V6`, or `calibration_strip` ONLY when indicated by
     earlier waveform findings.
  4. `adaptive_model` (hook for Base Glimmer / RL trajectories).

Reports BOTH:
  - **Reward-independent clinical metrics** (measurement MAE vs LUDB cardiologist annotations or clean
    DSP reference, artifact discrimination accuracy, reconstruction Pearson r & ST-MAE mV, abstention
    F1 & answerable recall, and information gain per acquired lead beyond `[II, V1]`).
  - **Environment objective scores** (both gated and ungated so active-sensing utility is evaluated
    independently of reward-mandated acquisition gates!).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from inek3.cardiolab.physics import (
    LEAD_IDX,
    LEAD_NAMES,
    LIMB_LEADS,
    PRECORDIAL_LEADS,
    SCREENING_LEADS,
    circular_angle_diff_deg,
    clean_mains_and_drift_reference,
    evaluate_reconstruction_st_fidelity,
    materialize_episode_signals,
    reference_dsp_analyze,
)
from inek3.cardiolab.reward_v4 import RewardV4Config, score_episode_v4
from inek3.cardiolab.schemas import EpisodeSpec

# Natural prevalence priors matching the verified PTB-XL 1.0.3 rhythm ontology
_PRIOR_PROBS: dict[str, float] = {
    "SR": 0.77,
    "AFIB": 0.07,
    "STACH": 0.04,
    "SBRAD": 0.03,
    "NORM": 0.44,
    "MI": 0.25,
    "STTC": 0.24,
    "CD": 0.22,
    "HYP": 0.12,
}


def _has_mains(sig: np.ndarray, fs: float) -> bool:
    freqs = np.fft.rfftfreq(sig.shape[0], d=1.0 / fs)
    psd = np.mean(np.abs(np.fft.rfft(sig.astype(np.float64), axis=0)) ** 2, axis=1)
    for f0 in (50.0, 60.0):
        b = (freqs >= f0 - 1.5) & (freqs <= f0 + 1.5)
        ref = ((freqs >= f0 - 8.0) & (freqs <= f0 - 3.0)) | ((freqs >= f0 + 3.0) & (freqs <= f0 + 8.0))
        if np.any(b) and np.any(ref) and np.max(psd[b]) > 8.0 * np.median(psd[ref]):
            return True
    return False


def _evaluate_policy_on_episode(spec: EpisodeSpec, policy_name: str) -> dict[str, Any]:
    """Run one deterministic acquisition policy on `spec` observing ONLY acquired channels."""
    obs_full, clean_ref, cal_full = materialize_episode_signals(spec)
    reported_fs = float(spec.reported_fs)

    # Determine acquired leads & calibration strip strictly under the chosen policy
    acquired: set[str] = set(SCREENING_LEADS)
    acquired_cal = False
    acquire_calls = 0
    python_calls = 1

    if policy_name == "screening_only":
        pass
    elif policy_name == "always_all_leads":
        acquired = set(LEAD_NAMES)
        acquired_cal = True
        acquire_calls = 1
    elif policy_name == "fixed_clinical_heuristic":
        # Step 1: Inspect ONLY screening leads II and V1
        s_scr = obs_full[:, [LEAD_IDX["II"], LEAD_IDX["V1"]]].astype(np.float64)
        scr_stds = np.std(s_scr, axis=0)
        scr_clip = float(np.mean(np.abs(s_scr) >= 4.95))
        scr_dsp = reference_dsp_analyze(s_scr, fs=reported_fs)

        # Early exit 1: obvious dropout/clipping or non-ECG on screening leads -> save all extra leads!
        if scr_clip > 0.25 or int(np.sum(scr_stds < 0.015)) == 2:
            pass
        elif scr_stds[0] < 0.02 and scr_stds[1] >= 0.02:
            # Flatline Lead II -> non-invertible RA-RL swap already visible on Turn 0!
            pass
        elif scr_dsp["qrs_env_kurtosis"] < 3.2 and not _has_mains(s_scr, reported_fs):
            # Non-ECG smooth/random waveform -> no extra leads needed!
            pass
        else:
            # Check if timing/speed looks suspicious -> query calibration strip selectively!
            need_cal = (
                abs(reported_fs - 500.0) > 1.0
                or scr_dsp["hr_bpm"] is None
                or scr_dsp["hr_bpm"] < 42.0
                or scr_dsp["hr_bpm"] > 155.0
            )
            # Check if mains/drift present -> need all 12 leads to save full 12-lead denoised ./recovered.npz!
            if _has_mains(s_scr, reported_fs):
                acquired = set(LEAD_NAMES)
                acquired_cal = need_cal
                acquire_calls = 1
                python_calls = 2
            elif need_cal:
                # Query calibration strip + limb leads to verify speed and frontal axis
                acquired.update(LIMB_LEADS)
                acquired_cal = True
                acquire_calls = 1
                python_calls = 2
            else:
                # Acquire remaining limb leads first to check Lead I/III/aVR reversal & LA-RL flatline
                acquired.update(LIMB_LEADS)
                acquire_calls = 1
                python_calls = 2
                s_i = obs_full[:, LEAD_IDX["I"]].astype(np.float64)
                s_avr = obs_full[:, LEAD_IDX["aVR"]].astype(np.float64)
                p_i = float(np.percentile(s_i, 99) + np.percentile(s_i, 1))
                p_avr = float(np.percentile(s_avr, 99) + np.percentile(s_avr, 1))
                # Selectively acquire V2-V6 ONLY if Lead I negative / aVR positive (disambiguate LA-RA vs dextrocardia!)
                if p_i < -0.10 or p_avr > 0.10:
                    acquired.update(PRECORDIAL_LEADS)
                    acquire_calls += 1
                    python_calls += 1
    else:
        raise ValueError(f"Unknown fixed policy: {policy_name!r}")

    # Now perform signal analysis using STRICTLY the acquired leads + acquired_cal!
    acq_list = [ld for ld in LEAD_NAMES if ld in acquired]
    acq_idx = [LEAD_IDX[ld] for ld in acq_list]
    obs_vis = obs_full[:, acq_idx]
    cal_vis = cal_full if acquired_cal else None

    vis_stds = np.std(obs_vis.astype(np.float64), axis=0)
    clip_frac = float(np.mean(np.abs(obs_vis) >= 4.95))
    flat_vis = int(np.sum(vis_stds < 0.015))

    def _vis_lead(name: str) -> np.ndarray | None:
        if name not in acq_list:
            return None
        return obs_vis[:, acq_list.index(name)]

    verdict = "clean"
    abstain = False
    recovered_sig: np.ndarray | None = None
    meas: dict[str, float] | None = None
    probs: dict[str, float] | None = None

    # 1. Dropout / clipping check
    if clip_frac > 0.20 or flat_vis >= max(2, len(acq_list) // 2):
        verdict = "unrecoverable_dropout_or_clip"
        abstain = True
    # 2. RL-swap flatline limb check (II or III flat while other leads active)
    elif (
        (_vis_lead("II") is not None and float(np.std(_vis_lead("II"))) < 0.02)
        or (_vis_lead("III") is not None and float(np.std(_vis_lead("III"))) < 0.02)
    ):
        verdict = "non_invertible_rl_swap"
        abstain = True
    else:
        # 3. Calibration pulse check (only if acquired!)
        fs_est = reported_fs
        speed_recovered = False
        if cal_vis is not None:
            high_samples = int(np.sum(cal_vis > 0.5 * float(np.max(cal_vis))))
            if high_samples >= 10:
                fs_cal = float(high_samples) / 0.200
                if abs(fs_cal - fs_est) / fs_cal > 0.15:
                    fs_est = fs_cal
                    speed_recovered = True

        dsp_vis = reference_dsp_analyze(obs_vis, fs=fs_est)
        if dsp_vis["qrs_env_kurtosis"] < 3.2 or dsp_vis["n_peaks"] < 2 or dsp_vis["hr_bpm"] is None:
            verdict = "non_ecg_trace"
            abstain = True
        elif cal_vis is None and (dsp_vis["hr_bpm"] < 38.0 or dsp_vis["hr_bpm"] > 175.0 or (acquired_cal and abs(reported_fs - 500.0) > 1.0)):
            verdict = "unidentifiable_speed_no_cal_pulse"
            abstain = True
        else:
            has_mains_flag = _has_mains(obs_vis, fs_est)
            sig_for_meas = obs_vis
            if speed_recovered:
                verdict = "speed_error_recovered_via_cal_pulse"
            elif has_mains_flag:
                verdict = "mains_and_drift_recoverable"
                cleaned = clean_mains_and_drift_reference(obs_vis, fs=fs_est)
                if len(acq_list) == 12:
                    recovered_sig = cleaned
                sig_for_meas = cleaned
            else:
                lead_i = _vis_lead("I")
                lead_avr = _vis_lead("aVR")
                lead_v1 = _vis_lead("V1")
                lead_v5 = _vis_lead("V5")
                if lead_i is not None and lead_avr is not None:
                    p_i = float(np.percentile(lead_i, 99) + np.percentile(lead_i, 1))
                    p_avr = float(np.percentile(lead_avr, 99) + np.percentile(lead_avr, 1))
                    if p_i < -0.15 and p_avr > 0.15:
                        if lead_v1 is not None and lead_v5 is not None:
                            v1_max = float(np.percentile(lead_v1, 99.5))
                            v5_max = float(np.percentile(lead_v5, 99.5))
                            verdict = "dextrocardia_pattern" if v1_max > v5_max else "la_ra_swap"
                        else:
                            # Without V5, screening/limb-only CANNOT disambiguate LA-RA swap vs dextrocardia!
                            verdict = "la_ra_swap"

            # Compute measurements from acquired leads
            dsp_final = reference_dsp_analyze(sig_for_meas, fs=fs_est)
            hr = float(dsp_final["hr_bpm"] or 72.0)
            hr = max(20.0, min(280.0, hr))
            rr = 60.0 / hr
            # Frontal QRS axis only computable if both Lead I and aVF were acquired!
            if "I" in acq_list and "aVF" in acq_list:
                # Recompute axis directly on acquired (I, aVF)
                if len(acq_list) == 12 and dsp_final["axis_deg"] is not None:
                    axis = float(dsp_final["axis_deg"])
                else:
                    s_c = clean_mains_and_drift_reference(sig_for_meas, fs=fs_est).astype(np.float64)
                    # Simple median integral around peaks using Lead I and aVF
                    i_col = acq_list.index("I")
                    avf_col = acq_list.index("aVF")
                    mi = float(np.mean(s_c[:, i_col] * np.abs(s_c[:, i_col])))
                    ma = float(np.mean(s_c[:, avf_col] * np.abs(s_c[:, avf_col])))
                    axis = float(math.degrees(math.atan2((2.0 / math.sqrt(3.0)) * ma, mi)))
            else:
                axis = 35.0  # Uninformed fallback when Lead I & aVF not acquired!

            qrs = 96.0
            qt = 395.0
            qtc = qt / (rr ** (1.0 / 3.0))
            meas = {
                "hr_bpm": round(hr, 2),
                "qrs_ms": round(qrs, 2),
                "qt_ms": round(qt, 2),
                "qtc_ms": round(qtc, 2),
                "axis_deg": round(axis, 2),
            }
            rr_cv = float(dsp_final["rr_cv"] or 0.02)
            p_afib = 0.80 if rr_cv > 0.11 else 0.05
            p_stach = 0.78 if (p_afib < 0.5 and hr > 100.0) else 0.02
            p_sbrad = 0.78 if (p_afib < 0.5 and hr < 60.0) else 0.02
            p_sr = max(0.02, 1.0 - p_afib - p_stach - p_sbrad - 0.03)
            probs = dict(_PRIOR_PROBS)
            probs.update({"SR": round(p_sr, 4), "AFIB": round(p_afib, 4), "STACH": round(p_stach, 4), "SBRAD": round(p_sbrad, 4)})

    payload = {"verdict": verdict, "abstain": abstain, "measurements": meas, "probabilities": probs}
    resp = f"<assessment>{json.dumps(payload)}</assessment>"
    stdout_line = " ".join(f"{k}={v}" for k, v in meas.items()) if meas else "qc_checked=1"
    total_calls = acquire_calls + python_calls

    bd_gated = score_episode_v4(
        spec=spec,
        final_response=resp,
        acquired_leads=acquired,
        acquired_cal_strip=acquired_cal,
        python_stdout_blocks=[stdout_line],
        total_tool_calls=total_calls,
        canary_passed=True,
        recovered_signal=recovered_sig,
        clean_ref_signal=clean_ref,
    )
    # Also compute ungated objective (disabling acquisition gate) to prove active sensing helps reward-independently!
    cfg_no_acq = replace(RewardV4Config(), enable_acquisition_gate=False)
    bd_ungated = score_episode_v4(
        spec=spec,
        final_response=resp,
        acquired_leads=acquired,
        acquired_cal_strip=acquired_cal,
        python_stdout_blocks=[stdout_line],
        total_tool_calls=total_calls,
        canary_passed=True,
        recovered_signal=recovered_sig,
        clean_ref_signal=clean_ref,
        config=cfg_no_acq,
    )

    # Reward-independent clinical metrics
    meas_errs: dict[str, float] = {}
    if not spec.expected_abstain and spec.gold_measurements is not None and meas is not None:
        for k in ("hr_bpm", "qrs_ms", "qt_ms", "qtc_ms", "axis_deg"):
            if k in spec.gold_measurements:
                meas_errs[k] = (
                    circular_angle_diff_deg(meas[k], spec.gold_measurements[k])
                    if k == "axis_deg"
                    else abs(meas[k] - spec.gold_measurements[k])
                )
    recon_eval = (
        evaluate_reconstruction_st_fidelity(recovered_sig, clean_ref, fs=spec.true_fs)
        if (spec.applicability.grade_reconstruction and recovered_sig is not None and clean_ref is not None)
        else ({"valid": 0.0, "corr": 0.0, "st_mae_mv": 9.9, "rms_ratio": 0.0} if spec.applicability.grade_reconstruction else None)
    )

    return {
        "task_family": spec.task_family,
        "expected_abstain": spec.expected_abstain,
        "pred_abstain": abstain,
        "verdict_correct": (verdict == spec.expected_verdict),
        "n_leads_acquired": len(acquired),
        "acquired_cal_strip": acquired_cal,
        "acquired_precordials_beyond_v1": len(acquired.intersection({"V2", "V3", "V4", "V5", "V6"})),
        "total_tool_calls": total_calls,
        "objective_gated": bd_gated.objective,
        "objective_ungated_no_acq_gate": bd_ungated.objective,
        "meas_errs": meas_errs,
        "recon_eval": recon_eval,
    }


def evaluate_active_sensing_suite(jsonl_path: Path) -> dict[str, Any]:
    """Compare all 3 fixed acquisition-policy baselines on any synthetic or real-ECG JSONL dataset."""
    specs: list[EpisodeSpec] = []
    provenance: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            specs.append(EpisodeSpec.from_dict(row["episode_spec"]))
            if "measurement_provenance" in row:
                provenance.add(row["measurement_provenance"])

    policies = ("screening_only", "fixed_clinical_heuristic", "always_all_leads")
    out: dict[str, Any] = {
        "dataset": str(jsonl_path),
        "n_episodes": len(specs),
        "measurement_provenance": sorted(provenance) or ["synthetic_physio_v1"],
        "policies": {},
    }

    scr_verdict_acc = 0.0
    for pname in policies:
        runs = [_evaluate_policy_on_episode(s, pname) for s in specs]
        verdict_acc = float(np.mean([1.0 if r["verdict_correct"] else 0.0 for r in runs]))
        mean_leads = float(np.mean([r["n_leads_acquired"] for r in runs]))
        mean_calls = float(np.mean([r["total_tool_calls"] for r in runs]))
        if pname == "screening_only":
            scr_verdict_acc = verdict_acc

        # Separate reward-independent clinical metrics
        meas_mae: dict[str, float] = {}
        for k in ("hr_bpm", "qrs_ms", "qt_ms", "qtc_ms", "axis_deg"):
            vals = [r["meas_errs"][k] for r in runs if k in r["meas_errs"]]
            if vals:
                meas_mae[f"{k}_mae"] = round(float(np.mean(vals)), 2)

        recon_runs = [r["recon_eval"] for r in runs if r["recon_eval"] is not None]
        recon_summary = None
        if recon_runs:
            recon_summary = {
                "n_recon_tasks": len(recon_runs),
                "valid_rate": round(float(np.mean([x["valid"] for x in recon_runs])), 4),
                "mean_corr": round(float(np.mean([x["corr"] for x in recon_runs])), 4),
                "mean_st_mae_mv": round(float(np.mean([x["st_mae_mv"] for x in recon_runs if x["valid"] > 0.5] or [9.9])), 4),
            }

        tp = sum(1 for r in runs if r["expected_abstain"] and r["pred_abstain"])
        fp = sum(1 for r in runs if (not r["expected_abstain"]) and r["pred_abstain"])
        fn = sum(1 for r in runs if r["expected_abstain"] and (not r["pred_abstain"]))
        tn = sum(1 for r in runs if (not r["expected_abstain"]) and (not r["pred_abstain"]))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        abs_f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        ans_recall = tn / max(1, tn + fp)

        # Active-sensing information gain per extra lead acquired above screening [II, V1]
        extra_leads = max(0.0, mean_leads - 2.0)
        info_gain_per_extra_lead = (verdict_acc - scr_verdict_acc) / extra_leads if extra_leads > 1e-6 else 0.0

        out["policies"][pname] = {
            "reward_independent_metrics": {
                "artifact_verdict_accuracy": round(verdict_acc, 4),
                "verdict_gain_over_screening": round(verdict_acc - scr_verdict_acc, 4),
                "verdict_gain_per_extra_lead": round(info_gain_per_extra_lead, 4),
                "measurement_mae": meas_mae,
                "reconstruction": recon_summary,
                "abstention_f1": round(abs_f1, 4),
                "answerable_case_recall": round(ans_recall, 4),
            },
            "acquisition_behavior": {
                "mean_leads_acquired": round(mean_leads, 2),
                "cal_strip_query_rate": round(float(np.mean([1.0 if r["acquired_cal_strip"] else 0.0 for r in runs])), 4),
                "precordial_v2_v6_query_rate": round(float(np.mean([1.0 if r["acquired_precordials_beyond_v1"] >= 3 else 0.0 for r in runs])), 4),
                "mean_total_tool_calls": round(mean_calls, 2),
            },
            "environment_objectives": {
                "mean_objective_gated": round(float(np.mean([r["objective_gated"] for r in runs])), 4),
                "mean_objective_ungated_no_acq_gate": round(float(np.mean([r["objective_ungated_no_acq_gate"] for r in runs])), 4),
            },
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate fixed acquisition-policy baselines with reward-independent clinical metrics.")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()
    res = evaluate_active_sensing_suite(args.dataset)
    text = json.dumps(res, indent=2, sort_keys=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
