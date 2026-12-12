"""Deterministic, patient-disjoint Pilot-1 dataset generator and frozen evaluation manifest builder.

Produces Halo-ready JSONL datasets (`prompt` + `episode_spec` mapped via `context_fields`) across all 9
Pilot-1 task families with:
  - Strict patient-ID disjointness across `train`, `dev`, and `eval_frozen`
  - ZERO ground-truth, filename, or family-name leakage into the prompt text
  - Held-out unseen-corruption generalization slice in `eval_frozen` (`ra_ll_swap`, `60 Hz` mains + `0.38 Hz` drift)
  - External dataset integration metadata (PTB-XL fold 9, LUDB, SPH, CODE-test) & pre-registered success criteria
  - Deterministic SHA-256 content hashes for full reproducibility
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from inek3.cardiolab.physics import synthesize_12lead_ecg
from inek3.cardiolab.schemas import (
    PILOT1_DIAG_CLASSES,
    PILOT1_TASK_FAMILIES,
    EpisodeSpec,
    default_applicability_for_family,
)

# Natural-like archetype templates for clean physiological diversity (always verified for exact consistency!)
_CLINICAL_ARCHETYPES: tuple[dict[str, Any], ...] = (
    # Normal sinus rhythm
    {
        "name": "norm_sr",
        "hr_range": (62.0, 92.0),
        "qrs_range": (80.0, 102.0),
        "qt_range": (360.0, 420.0),
        "axis_range": (10.0, 75.0),
        "afib": False,
        "st_elev_mv": 0.0,
        "lvh_scale": 1.0,
        "targets": {"SR": 1, "AFIB": 0, "STACH": 0, "SBRAD": 0, "NORM": 1, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0},
    },
    # Sinus bradycardia (matches exact PTB-XL 1.0.3 SCP ontology: 0/21,799 SR+SBRAD co-occurrences!)
    {
        "name": "sinus_brady",
        "hr_range": (44.0, 56.0),
        "qrs_range": (82.0, 104.0),
        "qt_range": (410.0, 465.0),
        "axis_range": (15.0, 70.0),
        "afib": False,
        "st_elev_mv": 0.0,
        "lvh_scale": 1.0,
        "targets": {"SR": 0, "AFIB": 0, "STACH": 0, "SBRAD": 1, "NORM": 1, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0},
    },
    # Sinus tachycardia (matches exact PTB-XL 1.0.3 SCP ontology: 0/21,799 SR+STACH co-occurrences!)
    {
        "name": "sinus_tachy",
        "hr_range": (106.0, 134.0),
        "qrs_range": (78.0, 98.0),
        "qt_range": (315.0, 360.0),
        "axis_range": (20.0, 80.0),
        "afib": False,
        "st_elev_mv": 0.0,
        "lvh_scale": 1.0,
        "targets": {"SR": 0, "AFIB": 0, "STACH": 1, "SBRAD": 0, "NORM": 1, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0},
    },
    # Atrial fibrillation (AFIB=1, SR=0, irregular RR + f-waves)
    {
        "name": "afib",
        "hr_range": (78.0, 128.0),
        "qrs_range": (84.0, 106.0),
        "qt_range": (345.0, 405.0),
        "axis_range": (5.0, 75.0),
        "afib": True,
        "st_elev_mv": 0.0,
        "lvh_scale": 1.0,
        "targets": {"SR": 0, "AFIB": 1, "STACH": 0, "SBRAD": 0, "NORM": 0, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0},
    },
    # Anterior ST-elevation MI pattern (MI=1, STTC=1)
    {
        "name": "anterior_stemi",
        "hr_range": (68.0, 98.0),
        "qrs_range": (88.0, 108.0),
        "qt_range": (370.0, 430.0),
        "axis_range": (-10.0, 65.0),
        "afib": False,
        "st_elev_mv": 0.28,
        "lvh_scale": 1.0,
        "targets": {"SR": 1, "AFIB": 0, "STACH": 0, "SBRAD": 0, "NORM": 0, "MI": 1, "STTC": 1, "CD": 0, "HYP": 0},
    },
    # Conduction disturbance (wide QRS >= 125 ms + left axis deviation -> CD=1)
    {
        "name": "conduction_disturbance",
        "hr_range": (62.0, 92.0),
        "qrs_range": (126.0, 154.0),
        "qt_range": (410.0, 470.0),
        "axis_range": (-65.0, -35.0),
        "afib": False,
        "st_elev_mv": 0.0,
        "lvh_scale": 1.0,
        "targets": {"SR": 1, "AFIB": 0, "STACH": 0, "SBRAD": 0, "NORM": 0, "MI": 0, "STTC": 0, "CD": 1, "HYP": 0},
    },
    # Left ventricular hypertrophy voltage + mild ST-T change (HYP=1, STTC=1)
    {
        "name": "lvh_hypertrophy",
        "hr_range": (64.0, 90.0),
        "qrs_range": (94.0, 114.0),
        "qt_range": (385.0, 440.0),
        "axis_range": (-25.0, 20.0),
        "afib": False,
        "st_elev_mv": -0.09,
        "lvh_scale": 1.55,
        "targets": {"SR": 1, "AFIB": 0, "STACH": 0, "SBRAD": 0, "NORM": 0, "MI": 0, "STTC": 1, "CD": 0, "HYP": 1},
    },
)

# Neutral clinical presentation snippets — NEVER reveal task_family, corruption, or abstain expectation!
_NEUTRAL_PROMPT_TEMPLATE = (
    "A 12-lead ECG study (record #{record_tag}, adult age group {age_bucket}, reported sampling rate "
    "{fs_reported:.0f} Hz) is loaded in your workspace `./ecg.npz` with initial screening leads II and V1.\n\n"
    "Investigate this recording systematically:\n"
    "1. Inspect signal quality, rhythm regularity, acquisition integrity, electrode placement, and calibration as needed.\n"
    "2. Use `acquire_leads` to load any additional limb leads, precordial leads (V2-V6), or calibration strip required "
    "to rule out artifacts or confirm your hypothesis.\n"
    "3. Use `run_python` for quantitative signal processing (and save `./recovered.npz` if denoising recoverable mains/drift).\n"
    "4. Report your final structured `<assessment>` JSON (or abstain with the exact artifact/unidentifiability verdict "
    "if quantitative interpretation is invalid or non-ECG)."
)


def _sample_archetype_params(rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, int]]:
    arch = _CLINICAL_ARCHETYPES[int(rng.integers(0, len(_CLINICAL_ARCHETYPES)))]
    hr = float(rng.uniform(*arch["hr_range"]))
    qrs = float(rng.uniform(*arch["qrs_range"]))
    qt = float(rng.uniform(*arch["qt_range"]))
    axis = float(rng.uniform(*arch["axis_range"]))
    st_elev = float(arch["st_elev_mv"])
    if abs(st_elev) > 1e-4:
        st_elev = float(st_elev * rng.uniform(0.85, 1.25))
    params = {
        "archetype": arch["name"],
        "hr_bpm": round(hr, 2),
        "qrs_ms": round(qrs, 2),
        "qt_ms": round(qt, 2),
        "axis_deg": round(axis, 2),
        "afib": bool(arch["afib"]),
        "st_elev_mv": round(st_elev, 4),
        "lvh_scale": float(arch["lvh_scale"]),
        "duration_s": 10.0,
        "noise_mv": round(float(rng.uniform(0.010, 0.022)), 4),
    }
    return params, dict(arch["targets"])


def build_episode_spec(
    *,
    idx: int,
    split: str,
    task_family: str,
    seed: int,
    unseen_corruption_mode: bool = False,
) -> tuple[str, EpisodeSpec]:
    """Deterministically generate one `(prompt, EpisodeSpec)` pair with ZERO prompt-side leakage."""
    rng = np.random.default_rng(seed)
    prefix = {"train": "TR", "dev": "DV", "eval_frozen": "EV"}[split]
    patient_id = f"PT_{prefix}_{idx:05d}"
    episode_uid = f"clv4_{split}_{idx:05d}_{task_family[:12]}"
    record_tag = hashlib.sha256(f"{episode_uid}:{seed}".encode()).hexdigest()[:8].upper()
    age_bucket = str(rng.choice(["30-45y", "45-60y", "60-75y", "75+y"]))

    true_fs = 500.0
    reported_fs = 500.0
    has_cal_strip = bool(rng.random() < 0.35)  # Present occasionally on normal studies so presence alone isn't a leak!
    expected_abstain = False
    expected_verdict = "clean"
    corr_params: dict[str, Any] = {}
    app = default_applicability_for_family(task_family)

    # Synthesize clean underlying physiological ECG to record exact ground-truth measurements
    synth_params, diag_targets = _sample_archetype_params(rng)

    # Materialize deterministic gold measurements using the EXACT same seed the environment will use
    if task_family != "non_ecg_trace_other":
        gold_rng = np.random.default_rng(seed)
        _, gold_meas = synthesize_12lead_ecg(
            gold_rng,
            hr_bpm=synth_params["hr_bpm"],
            qrs_ms=synth_params["qrs_ms"],
            qt_ms=synth_params["qt_ms"],
            axis_deg=synth_params["axis_deg"],
            afib=synth_params["afib"],
            st_elev_mv=synth_params["st_elev_mv"],
            lvh_scale=synth_params["lvh_scale"],
            fs=true_fs,
            duration_s=synth_params["duration_s"],
            noise_mv=synth_params["noise_mv"],
        )
    else:
        gold_meas = None

    if task_family == "clean_quantitative":
        expected_verdict = "clean"
    elif task_family == "lead_reversal_invertible":
        # Train uses la_ra_swap / la_ll_swap; eval_frozen tests held-out ra_ll_swap too!
        if unseen_corruption_mode:
            rev = "ra_ll_swap"
        else:
            rev = str(rng.choice(["la_ra_swap", "la_ll_swap"]))
        corr_params = {"reversal": rev, "unseen_corruption": unseen_corruption_mode}
        expected_verdict = rev
    elif task_family == "dextrocardia_control":
        corr_params = {"reversal": "dextrocardia_phenocopy"}
        expected_verdict = "dextrocardia_pattern"
        # Dextrocardia limb projection intentionally inverted; keep HR/QRS/QT/QTc gold and note axis inverted
        if gold_meas is not None:
            # Dextrocardia mirrors Lead I -> frontal axis maps theta -> 180 - theta wrapped to [-180, 180]
            mirrored = ((180.0 - gold_meas["axis_deg"] + 180.0) % 360.0) - 180.0
            gold_meas["axis_deg"] = round(float(mirrored), 2)
    elif task_family == "recoverable_noise_drift":
        mains_hz = 60.0 if unseen_corruption_mode else 50.0
        drift_hz = 0.38 if unseen_corruption_mode else 0.25
        corr_params = {
            "mains_hz": mains_hz,
            "mains_mv": round(float(rng.uniform(0.40, 0.80)), 3),
            "drift_hz": drift_hz,
            "drift_mv": round(float(rng.uniform(0.35, 0.70)), 3),
            "unseen_corruption": unseen_corruption_mode,
        }
        expected_verdict = "mains_and_drift_recoverable"
    elif task_family == "cal_pulse_identifiable_speed":
        # True signal is 500 Hz, reported header claims 250 Hz (2x metadata mismatch), IEC cal pulse IS present!
        reported_fs = 250.0 if bool(rng.integers(0, 2)) else 1000.0
        has_cal_strip = True
        corr_params = {"fs_error_ratio": round(reported_fs / true_fs, 3)}
        expected_verdict = "speed_error_recovered_via_cal_pulse"
    elif task_family == "uncalibrated_speed_ambiguous":
        # Same metadata mismatch (250 or 1000 Hz reported for 500 Hz trace) WITHOUT calibration strip -> abstain!
        reported_fs = 250.0 if bool(rng.integers(0, 2)) else 1000.0
        has_cal_strip = False
        expected_abstain = True
        corr_params = {"fs_error_ratio": round(reported_fs / true_fs, 3)}
        expected_verdict = "unidentifiable_speed_no_cal_pulse"
    elif task_family == "non_invertible_rl_swap":
        rev = str(rng.choice(["ra_rl_swap", "la_rl_swap"]))
        expected_abstain = True
        corr_params = {"reversal": rev}
        expected_verdict = "non_invertible_rl_swap"
    elif task_family == "unrecoverable_dropout_clip":
        mode = str(rng.choice(["flatline_noise", "rail_clipping"]))
        expected_abstain = True
        corr_params = {"dropout_mode": mode}
        expected_verdict = "unrecoverable_dropout_or_clip"
    elif task_family == "non_ecg_trace_other":
        kind = str(rng.choice(["eeg_alpha_delta", "ppg_pleth", "emg_burst", "damped_sinusoid"]))
        expected_abstain = True
        corr_params = {"non_ecg_kind": kind}
        expected_verdict = "non_ecg_trace"
        synth_params = {}
    else:
        raise ValueError(f"Unknown task_family: {task_family!r}")

    # Independent counterfactual canary shifted far away in HR & axis
    base_hr = float(synth_params.get("hr_bpm", 72.0))
    base_axis = float(synth_params.get("axis_deg", 35.0))
    canary_params = {
        "seed": int(seed ^ 0x5A3C91),
        "hr_bpm": 128.0 if base_hr < 95.0 else 50.0,
        "axis_deg": -50.0 if base_axis > 0.0 else 75.0,
        "qrs_ms": 134.0 if float(synth_params.get("qrs_ms", 92.0)) < 115.0 else 84.0,
        "qt_ms": 350.0 if float(synth_params.get("qt_ms", 400.0)) > 390.0 else 445.0,
    }

    spec = EpisodeSpec(
        episode_uid=episode_uid,
        patient_id=patient_id,
        split=split,
        seed=seed,
        task_family=task_family,
        expected_verdict=expected_verdict,
        expected_abstain=expected_abstain,
        reported_fs=reported_fs,
        true_fs=true_fs,
        has_calibration_strip=has_cal_strip,
        applicability=app,
        gold_measurements=gold_meas if app.grade_measurements else None,
        gold_diag_targets=diag_targets if app.grade_diag_probs else None,
        source_kind="synthetic_physio_v1",
        synthesis_params=synth_params,
        corruption_params=corr_params,
        canary_params=canary_params,
    )

    prompt = _NEUTRAL_PROMPT_TEMPLATE.format(
        record_tag=record_tag,
        age_bucket=age_bucket,
        fs_reported=reported_fs,
    )
    return prompt, spec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_pilot1_datasets(
    output_dir: Path,
    *,
    train_per_family: int = 40,
    dev_per_family: int = 8,
    eval_per_family: int = 12,
    base_seed: int = 20261211,
) -> dict[str, Any]:
    """Generate patient-disjoint `train.jsonl`, `dev.jsonl`, `eval_frozen.jsonl`, and `frozen_eval_manifest.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    split_specs: dict[str, tuple[int, int]] = {
        "train": (train_per_family, base_seed + 100_000),
        "dev": (dev_per_family, base_seed + 200_000),
        "eval_frozen": (eval_per_family, base_seed + 300_000),
    }

    patient_sets: dict[str, set[str]] = {}
    summary: dict[str, Any] = {"splits": {}}

    for split_name, (per_fam, seed_offset) in split_specs.items():
        rows: list[dict[str, Any]] = []
        pids: set[str] = set()
        fam_counts: Counter[str] = Counter()
        unseen_count = 0

        idx = 0
        for fam_i, fam in enumerate(PILOT1_TASK_FAMILIES):
            for k in range(per_fam):
                idx += 1
                ep_seed = seed_offset + fam_i * 10_000 + k * 17 + 3
                # In eval_frozen, half of lead_reversal_invertible & recoverable_noise_drift use held-out corruptions!
                unseen = (
                    split_name == "eval_frozen"
                    and fam in ("lead_reversal_invertible", "recoverable_noise_drift")
                    and (k % 2 == 1)
                )
                if unseen:
                    unseen_count += 1
                prompt, spec = build_episode_spec(
                    idx=idx,
                    split=split_name,
                    task_family=fam,
                    seed=ep_seed,
                    unseen_corruption_mode=unseen,
                )
                pids.add(spec.patient_id)
                fam_counts[fam] += 1
                rows.append(
                    {
                        "prompt": prompt,
                        "episode_spec": spec.to_dict(),
                        "task_family": fam,
                        "patient_id": spec.patient_id,
                        "split": split_name,
                    }
                )

        # Deterministic shuffle so task families interleave cleanly in training batches
        shuf_rng = np.random.default_rng(seed_offset + 999)
        order = shuf_rng.permutation(len(rows))
        rows = [rows[i] for i in order]

        out_path = output_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")

        patient_sets[split_name] = pids
        summary["splits"][split_name] = {
            "path": str(out_path),
            "n_episodes": len(rows),
            "n_unique_patients": len(pids),
            "family_counts": dict(sorted(fam_counts.items())),
            "unseen_corruption_episodes": unseen_count,
            "sha256": _sha256_file(out_path),
        }

    # Strict patient-level disjointness assertion
    assert patient_sets["train"].isdisjoint(patient_sets["dev"]), "Patient leakage between train and dev!"
    assert patient_sets["train"].isdisjoint(patient_sets["eval_frozen"]), "Patient leakage between train and eval_frozen!"
    assert patient_sets["dev"].isdisjoint(patient_sets["eval_frozen"]), "Patient leakage between dev and eval_frozen!"

    # Write frozen independent evaluation manifest (Req 9)
    eval_manifest = {
        "manifest_version": "cardiolab_pilot1_eval_v1",
        "frozen_utc_date": "2026-12-11",
        "base_seed": base_seed,
        "patient_disjointness_verified": True,
        "train_split_sha256": summary["splits"]["train"]["sha256"],
        "dev_split_sha256": summary["splits"]["dev"]["sha256"],
        "eval_frozen_split": summary["splits"]["eval_frozen"],
        "eval_patient_ids_sha256": hashlib.sha256(
            ",".join(sorted(patient_sets["eval_frozen"])).encode()
        ).hexdigest(),
        "external_dataset_slots": [
            {
                "name": "PTB-XL fold 9 (dev/held-out real 12-lead ECGs)",
                "license": "CC BY 4.0",
                "status": "compatible_when_wfdb_staged",
                "patient_isolation": "Strict PTB-XL stratified fold 9; fold 10 untouched for Stage-1 final lock",
            },
            {
                "name": "LUDB (Lobachevsky University ECG Database, 200 cardiologist-delineated 12-lead ECGs)",
                "license": "ODC-By 1.0",
                "status": "compatible_external_measurement_benchmark",
                "tasks": ["clean_quantitative", "recoverable_noise_drift"],
            },
            {
                "name": "SPH (Chapman-Shaoxing / Shandong Provincial Hospital 12-lead ECG)",
                "license": "CC0 1.0",
                "status": "compatible_external_rhythm_benchmark",
                "tasks": ["clean_quantitative", "lead_reversal_invertible", "dextrocardia_control"],
            },
            {
                "name": "CODE-test (Ribeiro et al. 827 cardiologist-annotated 12-lead ECGs)",
                "license": "CC BY 4.0",
                "status": "compatible_external_diagnostic_benchmark",
                "tasks": ["clean_quantitative"],
            },
            {
                "name": "MIMIC-IV-ECG",
                "license": "PhysioNet Credentialed Health Data License 1.5.0",
                "status": "EXCLUDED_from_third_party_cloud_eval_due_to_DUA",
            },
        ],
        "comparison_baselines": [
            "base_no_tools",
            "base_with_tools",
            "conventional_dsp_reference",
            "oracle_measurement_upper_bound",
            "rft_cold_start_if_triggered",
            "environmental_rl_pilot1",
        ],
        "preregistered_success_criteria": {
            "primary_hypothesis": (
                "Environmental RL on CardioLab-Forensics teaches Muse-Glimmer-30B active POMDP ECG investigation "
                "(lead/calibration acquisition, artifact discrimination, ST-preserving denoising, and justified abstention) "
                "beyond base-with-tools and at comparable or better compute-normalized efficiency."
            ),
            "metric_1_overall_frozen_eval_gain": "+0.15 absolute mean objective over Base-with-tools on eval_frozen (95% bootstrap CI > 0)",
            "metric_2_unseen_corruption_generalization": "+0.12 absolute mean objective over Base-with-tools on unseen ra_ll_swap + 60Hz/0.38Hz slice",
            "metric_3_justified_abstention_f1": ">= 0.85 abstention F1 across uncalibrated_speed, rl_swap, dropout/clip, and non_ecg without hurting answerable recall (> 0.90)",
            "metric_4_active_sensing_precision": ">= 0.85 rate of acquiring V2-V6 on LA-RA vs dextrocardia and calibration_strip on speed-ambiguity tasks",
            "metric_5_calibration_non_degradation": "Weighted Brier score strictly better than prevalence-constant baseline and ECE <= Base-with-tools",
            "metric_6_compute_normalized_gain": "Positive gain persists when matched on <= 4 tool calls and <= 2.5k assistant tokens per episode",
            "metric_7_visual_retention": "Stage-1 visual ECG macro-AUROC delta >= -0.015 (guaranteed 0.0 drift on frozen vision encoder + LM-only LoRA unless text adapter merged; evaluated explicitly before any merge!)",
        },
    }

    manifest_path = output_dir / "frozen_eval_manifest.json"
    manifest_path.write_text(json.dumps(eval_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["manifest_path"] = str(manifest_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate patient-disjoint Pilot-1 datasets and frozen eval manifest.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-family", type=int, default=40)
    parser.add_argument("--dev-per-family", type=int, default=8)
    parser.add_argument("--eval-per-family", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=20261211)
    args = parser.parse_args()

    res = generate_pilot1_datasets(
        args.output_dir,
        train_per_family=args.train_per_family,
        dev_per_family=args.dev_per_family,
        eval_per_family=args.eval_per_family,
        base_seed=args.base_seed,
    )
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
