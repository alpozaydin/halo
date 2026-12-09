"""Shared loaders for agent Q's (ecg-quality) round-3 checks.

Rebuilds the fold-9 reference rows of the pilot eval from PTB-XL + PTB-XL+ with Alp's own label code
(snapshot halo-work-524a49a6), and joins them to the raw predictions. Read-only on every input.
Run any script here with:  python3 -I <script>.py   (numpy is the only third-party dependency)
"""

from __future__ import annotations

import gzip
import json
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the read-only snapshot
from pathlib import Path

ROOT = Path("~/Developer/halo-competition")
BACKUP = Path("~/Developer/halo-competition-backup")
SNAPSHOT = ROOT / "inek3/ege/research/round3/src/halo-work-524a49a6"
PRED_DIR = ROOT / "team-repos/inek3-halo/exp/ecg-pilot/results/2026-12-08-pilot-lora-sft"
PTBXL_META = BACKUP / "dl-ptbxl-meta"
PTBXL_PLUS = BACKUP / "dl-ptbxlplus"
HR_COLUMN = "HR_Ventr_Global"  # research/deep/r2-generator.md:358

sys.path.insert(0, str(SNAPSHOT))
from inek3.ecg import labels as alp_labels  # noqa: E402
from inek3.ecg import metrics as alp_metrics  # noqa: E402,F401
from inek3.ecg import report as alp_report  # noqa: E402,F401

RHYTHMS = alp_labels.RHYTHMS
SUPERCLASSES = alp_labels.SUPERCLASSES
STATEMENTS = RHYTHMS + SUPERCLASSES


def load_preds(model: str) -> list[dict]:
    """Raw preds with statements, heart rate and boxed set parsed again by the current parser, as
    evaluate.read_predictions does (evaluate.py:40-47). Only `boxed` differs from the stored fields (1,477 base rows)."""
    with gzip.open(PRED_DIR / f"preds-{model}.jsonl.gz", "rt") as f:
        preds = [json.loads(line) for line in f if line.strip()]
    for pred in preds:
        parsed = alp_report.parse_answer(pred["content"])
        pred["statements"], pred["heart_rate"] = parsed.statements, parsed.heart_rate
        pred["boxed"] = None if parsed.boxed is None else sorted(parsed.boxed)
    return preds


_RECORDS = None


def records_by_id() -> dict[int, "alp_labels.EcgRecord"]:
    """Every PTB-XL record with Alp's labels and the 12SL HR_Ventr_Global heart rate."""
    global _RECORDS
    if _RECORDS is None:
        hr = alp_labels.load_heart_rates(PTBXL_PLUS / "12sl_features.csv", HR_COLUMN)
        _RECORDS = {r.ecg_id: r for r in alp_labels.load_records(PTBXL_META, hr)}
    return _RECORDS


def truth_row(ecg_id: int) -> dict:
    r = records_by_id()[ecg_id]
    return {
        "ecg_id": ecg_id, "patient_id": r.patient_id, "fold": r.fold,
        "rhythms": sorted(r.rhythms), "superclasses": sorted(r.superclasses), "heart_rate": r.heart_rate,
    }


def joined(model: str, condition: str = "image", variant: str = "clean") -> list[tuple[dict, dict]]:
    """(truth row, prediction) pairs for one model/condition/variant, ordered by ecg_id."""
    preds = [p for p in load_preds(model) if p["condition"] == condition and p["variant"] == variant]
    preds.sort(key=lambda p: p["ecg_id"])
    return [(truth_row(p["ecg_id"]), p) for p in preds]
