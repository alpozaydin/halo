"""Agent L (r4-rare) shared loaders. Reuses agent Q's round-3 loaders (r3/ecg-quality/common.py), which import Alp's
labels/report/metrics read-only from snapshot 524a49a6. labels.py, report.py, metrics.py are byte-identical at
dbe1ceff (r4/src/work/inek3/ecg), checked with diff -q. Adds the R and M preds and the 12SL statements.
Run with: python3 -I <script>.py   (numpy only)
"""
from __future__ import annotations

import ast
import csv
import gzip
import json
import random
import sys

sys.dont_write_bytecode = True
from pathlib import Path

Q = Path("~/Developer/halo-competition/research/deep/r3/ecg-quality")
sys.path.insert(0, str(Q))
import common as qc  # noqa: E402
from common import (PTBXL_META, PTBXL_PLUS, RHYTHMS, STATEMENTS, SUPERCLASSES, alp_metrics,  # noqa: E402,F401
                    alp_report, records_by_id, truth_row)

ROOT = qc.ROOT
PILOT_DIR = ROOT / "team-repos/inek3-halo/exp/ecg-pilot/results/2026-12-08-pilot-lora-sft"
RM_DIR = ROOT / "team-repos/inek3-halo/exp/ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval"
FILES = {"base": PILOT_DIR / "preds-base.jsonl.gz", "pilot": PILOT_DIR / "preds-tuned.jsonl.gz",
         "R": RM_DIR / "preds-tuned-R.jsonl.gz", "M": RM_DIR / "preds-tuned-M.jsonl.gz"}
VAL_IDS = [int(x) for x in (Q / "pilot_val_ids.txt").read_text().split()]
TRAIN_IDS = [int(x) for x in (Q / "pilot_train_ids.txt").read_text().split()]


def load_preds(model: str) -> list[dict]:
    with gzip.open(FILES[model], "rt") as f:
        preds = [json.loads(line) for line in f if line.strip()]
    for p in preds:
        parsed = alp_report.parse_answer(p["content"])
        p["statements"], p["heart_rate"] = parsed.statements, parsed.heart_rate
        p["boxed"] = None if parsed.boxed is None else sorted(parsed.boxed)
    return preds


def joined(model: str, condition: str = "image", variant: str = "clean"):
    preds = [p for p in load_preds(model) if p["condition"] == condition and p["variant"] == variant]
    preds.sort(key=lambda p: p["ecg_id"])
    return [(truth_row(p["ecg_id"]), p) for p in preds]


_SL = None


def twelve_sl() -> dict[int, set[str]]:
    global _SL
    if _SL is None:
        with open(PTBXL_PLUS / "12sl_statements.csv", newline="") as f:
            _SL = {int(r["ecg_id"]): set(ast.literal_eval(r["statements"])) for r in csv.DictReader(f)}
    return _SL


_CODES = None


def scp_codes() -> dict[int, dict[str, float]]:
    global _CODES
    if _CODES is None:
        with open(PTBXL_META / "ptbxl_database.csv", newline="") as f:
            _CODES = {int(r["ecg_id"]): ast.literal_eval(r["scp_codes"]) for r in csv.DictReader(f)}
    return _CODES


def wilson(k, n, z=1.96):
    import math
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def halves(pids, seed):
    import numpy as np
    u = sorted(set(pids))
    random.Random(seed).shuffle(u)
    a = set(u[: len(u) // 2])
    return np.array([x in a for x in pids])
