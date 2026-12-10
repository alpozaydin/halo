"""PTB-XL reference labels for the ECG reader.

Diagnostic superclasses follow the PTB-XL benchmark code (every diagnostic statement, whatever its likelihood, mapped
through ``diagnostic_class``). The four rhythm statements are scored as independent binary labels. Heart rate is
optional and comes from a PTB-XL+ feature table.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
RHYTHMS = ("SR", "AFIB", "STACH", "SBRAD")
SPLIT_FOLDS = {"train": frozenset(range(1, 9)), "val": frozenset({9}), "test": frozenset({10})}
NOISE_COLUMNS = ("static_noise", "burst_noise", "baseline_drift", "electrodes_problems")

# Rate-consistent rhythm labels (``rate_consistent_rhythms``). The question defines SBRAD and STACH as sinus brady- and
# tachycardia, read at the clinical 60 / 100 bpm limits on the same rounded rate the answer's heart-rate line states.
BRADY_BELOW, TACHY_ABOVE = 60, 100
SINUS_ARRHYTHMIA = "SARRH"  # a sinus rhythm with phasic variation: scored as SR
# PTB-XL rhythm statements outside our four: such an ECG is correctly "no" on all four lines.
OTHER_RHYTHMS = frozenset({"SVARR", "SVTAC", "AFLT", "BIGU", "PSVT", "PACE", "TRIGU"})
TWELVE_SL_BRADY = frozenset({"SBRAD", "MSBRAD"})  # GE 12SL statements in PTB-XL+ 12sl_statements.csv
TWELVE_SL_TACHY = frozenset({"STACH"})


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
    scp_codes: frozenset[str] = frozenset()

    @property
    def split(self) -> str:
        return next(name for name, folds in SPLIT_FOLDS.items() if self.fold in folds)


def read_ecg_ids(path: Path) -> set[int]:
    """ECG ids from a file: JSONL with an ``ecg_id`` field, one id per line, or a TSV/CSV whose first column is the id
    (``splits/fold10-excluded.tsv``). A first line whose first field is not a number is a header and is skipped."""
    ids = set()
    for n, line in enumerate(Path(path).read_text().splitlines()):
        text = line.strip()
        if not text:
            continue
        if text.startswith("{"):
            ids.add(int(json.loads(text)["ecg_id"]))
            continue
        field = text.replace(",", "\t").split("\t")[0].strip()
        if not field.lstrip("-").isdigit():
            if n == 0:
                continue
            raise ValueError(f"{path}:{n + 1}: not an ECG id: {line!r}")
        ids.add(int(field))
    return ids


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


MEASUREMENT_COLUMNS = {"p_found": "P_Found_Global", "qrs_ms": "QRS_Dur_Global", "axis_deg": "R_AxisFrontal_Global"}


def load_measurements(features_csv: Path) -> dict[int, dict[str, float]]:
    """The 12SL global measurements the measurement lines state, keyed by ``ecg_id``: P waves found (0/1), QRS
    duration (ms) and frontal R axis (degrees). A record missing any of the three is left out."""
    with open(features_csv, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ("ecg_id", *MEASUREMENT_COLUMNS.values()) if c not in (reader.fieldnames or [])]
        if missing:
            raise KeyError(f"{features_csv} lacks {missing}; check feature_description.csv")
        out = {}
        for row in reader:
            values = {k: row[c].strip() for k, c in MEASUREMENT_COLUMNS.items()}
            if all(v and math.isfinite(float(v)) for v in values.values()):
                out[int(float(row["ecg_id"]))] = {k: float(v) for k, v in values.items()}
        return out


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
                    scp_codes=frozenset(codes),
                )
            )
    return records


def load_12sl_statements(statements_csv: Path) -> dict[int, frozenset[str]]:
    """The GE 12SL statements of each ECG from PTB-XL+ ``12sl_statements.csv``, keyed by ``ecg_id``."""
    with open(statements_csv, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"ecg_id", "statements"} <= set(reader.fieldnames):
            raise KeyError(f"{statements_csv} has no 'ecg_id' or 'statements' column")
        return {int(float(row["ecg_id"])): frozenset(ast.literal_eval(row["statements"])) for row in reader}


def rate_consistent_rhythms(record: EcgRecord, twelve_sl: frozenset[str]) -> frozenset[str] | None:
    """The record's rhythm set made consistent with its own heart-rate line, or ``None`` to leave the record out.

    PTB-XL keeps SR on most sinus ECGs under 60 bpm (its SBRAD is about < 52 bpm), so a row could read "SR: yes,
    SBRAD: no, Heart rate: 55 bpm" though the question defines SBRAD as sinus bradycardia. Rules, on the rounded
    12SL rate the answer states:
    - no rhythm statement: SARRH counts as SR; another PTB-XL rhythm (``OTHER_RHYTHMS``) keeps all four "no";
      none at all leaves the record out (every answer has rhythm lines, and Halo SFT cannot mask one line);
    - SR under 60 becomes SBRAD and SR over 100 becomes STACH where 12SL agrees; where it does not, the record is
      left out;
    - SBRAD at 60 or more, or STACH at 100 or less, is left out (the label and the rate contradict each other);
    - AFIB and every superclass are kept as PTB-XL has them.
    """
    rhythms = set(record.rhythms)
    if not rhythms:
        if SINUS_ARRHYTHMIA in record.scp_codes:  # checked first: SARRH + BIGU (2 PTB-XL records) count as SR
            rhythms = {"SR"}
        elif record.scp_codes & OTHER_RHYTHMS:
            return frozenset()
        else:
            return None
    if record.heart_rate is None:
        return frozenset(rhythms)
    rate = round(record.heart_rate)  # the number build_answer writes
    if rhythms == {"SR"} and rate < BRADY_BELOW:
        return frozenset({"SBRAD"}) if twelve_sl & TWELVE_SL_BRADY else None
    if rhythms == {"SR"} and rate > TACHY_ABOVE:
        return frozenset({"STACH"}) if twelve_sl & TWELVE_SL_TACHY else None
    if "SBRAD" in rhythms and rate >= BRADY_BELOW:
        return None
    if "STACH" in rhythms and rate <= TACHY_ABOVE:
        return None
    return frozenset(rhythms)


def relabel_rhythms(records: list[EcgRecord], twelve_sl: dict[int, frozenset[str]]) -> list[EcgRecord]:
    """``records`` with rate-consistent rhythm sets; records the rules leave out are dropped."""
    out = []
    for record in records:
        rhythms = rate_consistent_rhythms(record, twelve_sl.get(record.ecg_id, frozenset()))
        if rhythms is not None:
            out.append(replace(record, rhythms=rhythms))
    return out
