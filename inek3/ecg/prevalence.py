"""The training prevalence of each statement, for the prevalence decision rule (``evaluate --prevalence``).

The rule says "yes" when a statement's P(yes) is at least its prevalence in the rows the adapter trained on. For a
calibrated P(yes) that is the decision that maximizes balanced accuracy, and it needs no fitting on held-out data.
The prevalence must be that of the exact training file: oversampling repeats rare-class rows, and the model's P(yes)
follows the mix it saw, so raw fold 1-8 rates would count the oversampling twice. Every ECG row counts once per line
of the file (copies included); abstention rows carry no labels and are left out.

    python -m inek3.ecg.prevalence --rows <train.jsonl> --out prevalence.json

Freeze the file with the adapter, before any fold-10 row is scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from inek3.ecg.labels import RHYTHMS, SUPERCLASSES


def training_prevalence(rows: list[dict]) -> dict[str, float]:
    """Share of ECG rows whose answer says yes, per statement; the rhythm set is the one the answer was built from."""
    ecg = [r for r in rows if not str(r.get("variant", "")).startswith("abstain")]
    if not ecg:
        raise ValueError("no ECG rows to count")
    out = {n: sum(n in r["rhythms"] for r in ecg) / len(ecg) for n in RHYTHMS}
    out |= {n: sum(n in r["superclasses"] for r in ecg) / len(ecg) for n in SUPERCLASSES}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="the training JSONL the adapter was trained on")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    text = args.rows.read_text()
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    result = {
        "prevalence": training_prevalence(rows),
        "n_ecg_rows": sum(not str(r.get("variant", "")).startswith("abstain") for r in rows),
        "rows_file": args.rows.name,
        "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["prevalence"], indent=1))


if __name__ == "__main__":
    main()
