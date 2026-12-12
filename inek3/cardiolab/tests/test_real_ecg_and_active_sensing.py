"""Unit & integration tests for real WFDB reading, PTB-XL label ontology, DUA guardrails, and active sensing."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from inek3.cardiolab.eval.active_sensing_eval import evaluate_active_sensing_suite
from inek3.cardiolab.real_ecg_ingest import (
    assert_open_dataset_allowed,
    audit_ptbxl_label_ontology,
)
from inek3.cardiolab.reward_v4 import frechet_mutex_violation
from inek3.cardiolab.wfdb_io import extract_ludb_expert_measurements, read_wfdb_12lead

# Local PTB-XL and LUDB copies. Default: data_real_ecg/ next to worktrees/ on the author's machine.
REAL_DATA_ROOT = Path(os.environ.get("INEK3_REAL_ECG_DIR",
                                     Path(os.environ.get("CARDIOLAB_WORKSPACE", Path(__file__).resolve().parents[5])) / "data_real_ecg"))


def test_credentialed_mimic_dataset_is_explicitly_rejected() -> None:
    assert_open_dataset_allowed("ptb-xl-1.0.3")
    assert_open_dataset_allowed("ludb-1.0.1")
    with pytest.raises(PermissionError):
        assert_open_dataset_allowed("mimic-iv-ecg")
    with pytest.raises(PermissionError):
        assert_open_dataset_allowed("MIMIC-IV")


@pytest.mark.skipif(not (REAL_DATA_ROOT / "ptbxl/ptbxl_database.csv").exists(), reason="Local PTB-XL CSV not staged")
def test_real_ptbxl_21799_label_ontology_matches_frechet_mutex_constraint() -> None:
    audit = audit_ptbxl_label_ontology(REAL_DATA_ROOT / "ptbxl")
    assert audit["total_records"] == 21799
    assert audit["patient_disjoint_folds_1_8_vs_9"] is True
    assert audit["patient_disjoint_folds_1_8_vs_10"] is True
    assert audit["patient_disjoint_fold_9_vs_10"] is True
    # All 6 pairs among {SR, AFIB, STACH, SBRAD} have ZERO overlaps in real PTB-XL 1.0.3!
    assert audit["rhythm_4way_mutex_holds_100pct"] is True
    assert audit["rhythm_4way_overlap_count"] == 0
    # NORM+CD legitimately co-occurs (415 records) -> frechet_mutex_violation MUST NOT penalize it!
    assert audit["selected_pair_counts"]["NORM+CD"] > 400
    assert frechet_mutex_violation({"SR": 0.9, "AFIB": 0.0, "STACH": 0.0, "SBRAD": 0.0, "NORM": 0.85, "CD": 0.85}) == 0.0


@pytest.mark.skipif(not (REAL_DATA_ROOT / "ludb/data/1.hea").exists(), reason="Local LUDB record 1 not staged")
def test_real_ludb_wfdb_checksum_gain_baseline_and_cardiologist_delineation() -> None:
    sig12, meta = read_wfdb_12lead(REAL_DATA_ROOT / "ludb/data/1", verify_checksum=True)
    assert sig12.shape == (5000, 12)
    assert sig12.dtype == np.float32
    assert meta.fs == 500.0
    assert meta.checksum_verified is True
    assert np.all(np.isfinite(sig12))
    # Verify per-channel gain & baseline produced realistic mV amplitudes (not raw ADC counts ~1000!)
    assert 0.1 < float(np.max(np.abs(sig12))) < 8.0

    # Verify independent cardiologist delineation matches LUDB record 1 (Sinus bradycardia, ~44 bpm)
    expert = extract_ludb_expert_measurements(REAL_DATA_ROOT / "ludb/data/1", fs=500.0)
    assert expert["complete"] is True
    assert expert["annotation_provenance"] == "ludb_cardiologist_delineation"
    assert 38.0 <= expert["hr_bpm"] <= 55.0
    assert 60.0 <= expert["qrs_ms"] <= 140.0
    assert 350.0 <= expert["qt_ms"] <= 560.0


@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "staged_v1/ptbxl_dev/ptbxl_dev.jsonl").exists(),
    reason="Staged real PTB-XL dev JSONL not present",
)
def test_active_sensing_fixed_heuristic_beats_screening_with_higher_lead_efficiency_on_real_ptbxl() -> None:
    res = evaluate_active_sensing_suite(REAL_DATA_ROOT / "staged_v1/ptbxl_dev/ptbxl_dev.jsonl")
    scr = res["policies"]["screening_only"]
    heur = res["policies"]["fixed_clinical_heuristic"]
    all_l = res["policies"]["always_all_leads"]

    # Active acquisition strictly improves reward-independent verdict accuracy & ungated objective!
    assert heur["reward_independent_metrics"]["artifact_verdict_accuracy"] > scr["reward_independent_metrics"]["artifact_verdict_accuracy"]
    assert heur["environment_objectives"]["mean_objective_ungated_no_acq_gate"] > scr["environment_objectives"]["mean_objective_ungated_no_acq_gate"]
    # Selective heuristic uses fewer leads than always_all_leads AND gets higher gain per extra lead!
    assert heur["acquisition_behavior"]["mean_leads_acquired"] < all_l["acquisition_behavior"]["mean_leads_acquired"]
    assert heur["reward_independent_metrics"]["verdict_gain_per_extra_lead"] > all_l["reward_independent_metrics"]["verdict_gain_per_extra_lead"]
