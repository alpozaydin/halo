"""Shared loaders for agent G (r4-recipe). Read-only on every input. Run scripts with: python3 -I <script>.py

Preds: base + pilot from exp/ecg-pilot/results/2026-12-08-pilot-lora-sft, R + M from
exp/ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval. Truth: Alp's label code at dbe1ceff (r4/src/work),
12SL global features from PTB-XL+.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys

sys.dont_write_bytecode = True
from pathlib import Path

ROOT = Path("~/Developer/halo-competition")
BACKUP = Path("~/Developer/halo-competition-backup")
SNAPSHOT = ROOT / "research/deep/r4/src/work"
TEAM = ROOT / "team-repos/inek3-halo"
PRED_FILES = {
    "base": TEAM / "exp/ecg-pilot/results/2026-12-08-pilot-lora-sft/preds-base.jsonl.gz",
    "pilot": TEAM / "exp/ecg-pilot/results/2026-12-08-pilot-lora-sft/preds-tuned.jsonl.gz",
    "R": TEAM / "exp/ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval/preds-tuned-R.jsonl.gz",
    "M": TEAM / "exp/ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval/preds-tuned-M.jsonl.gz",
}
sys.path.insert(0, str(SNAPSHOT))
from inek3.ecg import labels as L  # noqa: E402
from inek3.ecg import report as REP  # noqa: E402

RHYTHMS, SUPERCLASSES = L.RHYTHMS, L.SUPERCLASSES
STATEMENTS = RHYTHMS + SUPERCLASSES


def load_preds(model: str, condition="image", variant="clean") -> list[dict]:
    with gzip.open(PRED_FILES[model], "rt") as f:
        preds = [json.loads(x) for x in f if x.strip()]
    out = []
    for p in preds:
        if p["condition"] != condition or p["variant"] != variant:
            continue
        parsed = REP.parse_answer(p["content"])
        p["statements"], p["heart_rate"] = parsed.statements, parsed.heart_rate
        p["boxed"] = None if parsed.boxed is None else sorted(parsed.boxed)
        out.append(p)
    out.sort(key=lambda p: p["ecg_id"])
    return out


_REC = None
_FEAT = None
FEAT_COLS = ("HR_Ventr_Global", "HR_Atrial_Global", "RR_Mean_Global", "PR_Int_Global", "QRS_Dur_Global",
             "QT_Int_Global", "QT_IntCorr_Global", "P_AxisFront_Global", "R_AxisFrontal_Global",
             "T_AxisFront_Global", "P_Found_Global", "QRS_Count_Global")


def records():
    global _REC
    if _REC is None:
        hr = L.load_heart_rates(BACKUP / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
        _REC = {r.ecg_id: r for r in L.load_records(BACKUP / "dl-ptbxl-meta", hr)}
    return _REC


def features():
    """12SL global features per ecg_id (floats or None)."""
    global _FEAT
    if _FEAT is None:
        _FEAT = {}
        with open(BACKUP / "dl-ptbxlplus/12sl_features.csv", newline="") as f:
            for row in csv.DictReader(f):
                d = {}
                for c in FEAT_COLS:
                    v = row.get(c, "").strip()
                    try:
                        d[c] = float(v) if v else None
                    except ValueError:
                        d[c] = None
                _FEAT[int(float(row["ecg_id"]))] = d
    return _FEAT


_STMT12 = None


def statements_12sl():
    global _STMT12
    if _STMT12 is None:
        import ast
        _STMT12 = {}
        with open(BACKUP / "dl-ptbxlplus/12sl_statements.csv", newline="") as f:
            for row in csv.DictReader(f):
                _STMT12[int(row["ecg_id"])] = ast.literal_eval(row["statements"])
    return _STMT12


def truth(ecg_id: int) -> set[str]:
    r = records()[ecg_id]
    return set(r.rhythms) | set(r.superclasses)
