"""PTB-XL reference labels for the ECG reader.

Diagnostic superclasses follow the PTB-XL benchmark code (every diagnostic statement, whatever its likelihood, mapped
through ``diagnostic_class``). The four rhythm statements are scored as independent binary labels. Heart rate is
optional and comes from a PTB-XL+ feature table.
"""

from __future__ import annotations

import ast
import csv
import math
from dataclasses import dataclass
from pathlib import Path

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
RHYTHMS = ("SR", "AFIB", "STACH", "SBRAD")
SPLIT_FOLDS = {"train": frozenset(range(1, 9)), "val": frozenset({9}), "test": frozenset({10})}
NOISE_COLUMNS = ("static_noise", "burst_noise", "baseline_drift", "electrodes_problems")


@dataclass(frozen=True)
class EcgRecord:
    """One PTB-XL ECG with the reference labels and the metadata the evaluation stratifies by."""

    ecg_id: int
    patient_id: int
    fold: int
    record: str
    superclasses: frozenset[str]
    rhythms: frozenset[str]
    age: float | None
    sex: int | None
    device: str
    noisy: bool
    pacemaker: bool
    heart_rate: float | None = None

    @property
    def split(self) -> str:
        return next(name for name, folds in SPLIT_FOLDS.items() if self.fold in folds)


def load_diagnostic_classes(statements_csv: Path) -> dict[str, str]:
    """Map each diagnostic SCP statement to its superclass, as ``scp_statements.csv`` defines it."""
    with open(statements_csv, newline="") as f:
        return {row[""]: row["diagnostic_class"] for row in csv.DictReader(f) if row["diagnostic"] == "1.0"}


def load_heart_rates(features_csv: Path, column: str) -> dict[int, float]:
    """Read one heart-rate column of a PTB-XL+ feature table, keyed by ``ecg_id``; empty cells are skipped."""
    with open(features_csv, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or column not in reader.fieldnames or "ecg_id" not in reader.fieldnames:
            raise KeyError(f"{features_csv} has no 'ecg_id' or '{column}' column; check feature_description.csv")
        rates = {}
        for row in reader:
            value = row[column].strip()
            if value and math.isfinite(float(value)):
                rates[int(float(row["ecg_id"]))] = float(value)
        return rates


def _optional_float(value: str) -> float | None:
    return float(value) if value.strip() else None


def load_records(ptbxl_dir: Path, heart_rates: dict[int, float] | None = None) -> list[EcgRecord]:
    """Read every record of ``ptbxl_database.csv`` with its superclass set, rhythm statements and metadata."""
    diagnostic_classes = load_diagnostic_classes(ptbxl_dir / "scp_statements.csv")
    records = []
    with open(ptbxl_dir / "ptbxl_database.csv", newline="") as f:
        for row in csv.DictReader(f):
            codes = ast.literal_eval(row["scp_codes"])
            ecg_id = int(row["ecg_id"])
            sex = _optional_float(row["sex"])
            records.append(
                EcgRecord(
                    ecg_id=ecg_id,
                    patient_id=int(float(row["patient_id"])),
                    fold=int(row["strat_fold"]),
                    record=row["filename_hr"],
                    superclasses=frozenset(diagnostic_classes[c] for c in codes if c in diagnostic_classes),
                    rhythms=frozenset(c for c in codes if c in RHYTHMS),
                    age=_optional_float(row["age"]),
                    sex=None if sex is None else int(sex),
                    device=row["device"],
                    noisy=any(row[c].strip() for c in NOISE_COLUMNS),
                    pacemaker=bool(row["pacemaker"].strip()),
                    heart_rate=(heart_rates or {}).get(ecg_id),
                )
            )
    return records
