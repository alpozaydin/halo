"""Freeze the fold-10 split (TASKS.md E0.3): whole patients go to the final eval ("frozen") or to the fresh-item pool.

Fold 10 holds 2,198 records; 2,158 carry a superclass. Excluded from both halves: the 284 of those that the Dec 7
base probe read (``exp/ecg-baseline/run1/items.jsonl`` in inek3-halo) and the 6 demo-gallery records (2 of them were
probed), so 2,158 - 288 = 1,870 records remain. Patients are assigned whole, so no patient has records in both
halves: 164 of the pool's patients have 2 or more records. Within each stratum (a patient with AFIB, STACH or SBRAD;
else a patient with HYP; else the rest), patients are taken in the order of a salted SHA-256 of their id until the
fresh share of that stratum's records is reached, so rare rhythms land in both halves in proportion.

The split is a pure function of the PTB-XL metadata, the exclusion list and the salt: rerunning it writes the same
file. ``--check`` recomputes it and fails if the committed file differs.

    python -m inek3.ecg.fold10_split --ptbxl <PTB-XL 1.0.3 dir> --out inek3/ecg/splits/fold10-v1.json
    python -m inek3.ecg.fold10_split --ptbxl <PTB-XL 1.0.3 dir> --check inek3/ecg/splits/fold10-v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from inek3.ecg.labels import load_records

SPLITS_DIR = Path(__file__).resolve().parent / "splits"
SPLIT_FILE = SPLITS_DIR / "fold10-v1.json"
EXCLUDED_FILE = SPLITS_DIR / "fold10-excluded.tsv"
ECGBENCH_FILE = SPLITS_DIR / "ecgbench-ptb-test-ids.txt"
SALT = "inek3-fold10-v1"
FRESH_RECORDS = 870  # TASKS.md E0.3: about 1,000 records for the final eval and about 870 for fresh items
RARE_RHYTHMS = frozenset({"AFIB", "STACH", "SBRAD"})
EXPECTED = {"fold10": 2198, "with_superclass": 2158, "excluded": 288, "pool": 1870}


def read_excluded(path: Path = EXCLUDED_FILE) -> dict[int, str]:
    """``ecg_id`` -> reason, from a TSV with a header line (ecg_id, reason)."""
    lines = path.read_text().splitlines()[1:]
    return {int(line.split("\t")[0]): line.split("\t")[1] for line in lines if line.strip()}


def _rank(patient_id: int) -> str:
    return hashlib.sha256(f"{SALT}:{patient_id}".encode()).hexdigest()


def _stratum(rhythms: set[str], superclasses: set[str]) -> str:
    if rhythms & RARE_RHYTHMS:
        return "rare_rhythm"
    return "hyp" if "HYP" in superclasses else "other"


def make_split(ptbxl: Path, excluded: dict[int, str], fresh_records: int = FRESH_RECORDS) -> dict:
    records = [r for r in load_records(ptbxl) if r.fold == 10]
    labelled = [r for r in records if r.superclasses]
    pool = [r for r in labelled if r.ecg_id not in excluded]
    counts = {"fold10": len(records), "with_superclass": len(labelled),
              "excluded": len({r.ecg_id for r in labelled} & set(excluded)), "pool": len(pool)}
    if counts != EXPECTED:
        raise SystemExit(f"fold-10 counts {counts} differ from {EXPECTED}: wrong PTB-XL release or exclusion list")
    stray = set(excluded) - {r.ecg_id for r in records}
    if stray:
        raise SystemExit(f"excluded ids outside fold 10: {sorted(stray)}")

    by_patient: dict[int, list] = {}
    for r in pool:
        by_patient.setdefault(r.patient_id, []).append(r)
    strata: dict[str, list[int]] = {}
    for pid, recs in by_patient.items():
        rhythms = set().union(*(r.rhythms for r in recs))
        supers = set().union(*(r.superclasses for r in recs))
        strata.setdefault(_stratum(rhythms, supers), []).append(pid)

    share = fresh_records / len(pool)
    fresh_patients: set[int] = set()
    for pids in strata.values():
        target = round(share * sum(len(by_patient[p]) for p in pids))
        taken = 0
        for pid in sorted(pids, key=_rank):
            if taken >= target:
                break
            fresh_patients.add(pid)
            taken += len(by_patient[pid])

    fresh = sorted(r.ecg_id for r in pool if r.patient_id in fresh_patients)
    frozen = sorted(r.ecg_id for r in pool if r.patient_id not in fresh_patients)
    fresh_set, frozen_set = set(fresh), set(frozen)
    fresh_pids = {r.patient_id for r in pool if r.ecg_id in fresh_set}
    if fresh_pids & {r.patient_id for r in pool if r.ecg_id in frozen_set}:
        raise AssertionError("a patient has records in both halves")

    excluded_patients = {r.patient_id for r in records if r.ecg_id in excluded}

    def summary(ids: list[int]) -> dict:
        recs = [r for r in pool if r.ecg_id in set(ids)]
        return {
            "records": len(recs),
            "patients": len({r.patient_id for r in recs}),
            "superclasses": dict(sorted(Counter(c for r in recs for c in r.superclasses).items())),
            "rhythms": dict(sorted(Counter(c for r in recs for c in r.rhythms).items())),
        }

    return {
        "version": "fold10-v1",
        "salt": SALT,
        "rule": "whole patients; per stratum (rare rhythm AFIB/STACH/SBRAD, else HYP, else other) in salted "
                "SHA-256 order of patient_id until the fresh share of the stratum's records is reached",
        "inputs": {
            "ptbxl_database.csv": hashlib.sha256((ptbxl / "ptbxl_database.csv").read_bytes()).hexdigest(),
            "scp_statements.csv": hashlib.sha256((ptbxl / "scp_statements.csv").read_bytes()).hexdigest(),
            EXCLUDED_FILE.name: hashlib.sha256(EXCLUDED_FILE.read_bytes()).hexdigest(),
        },
        "counts": counts | {"pool_patients": len(by_patient),
                            "pool_patients_with_2plus_records": sum(len(v) > 1 for v in by_patient.values()),
                            "excluded_reasons": dict(Counter(excluded.values())),
                            # Exclusion is by record (E0.3): these patients keep their other records in the pool.
                            "frozen_patients_with_an_excluded_record": len(
                                {r.patient_id for r in pool if r.ecg_id in frozen_set} & excluded_patients),
                            "fresh_patients_with_an_excluded_record": len(fresh_pids & excluded_patients)},
        "frozen": summary(frozen),
        "fresh": summary(fresh),
        "frozen_ids": frozen,
        "fresh_ids": fresh,
        "excluded_ids": sorted(excluded),
        "frozen_patient_ids": sorted({r.patient_id for r in pool if r.ecg_id in frozen_set}),
        "fresh_patient_ids": sorted(fresh_pids),
    }


def ecgbench_overlap(split: dict, path: Path = ECGBENCH_FILE) -> dict:
    ids = {int(x) for x in path.read_text().split()}
    return {name: len(ids & set(split[f"{name}_ids"])) for name in ("frozen", "fresh", "excluded")} | {
        "ecgbench_ptb_test": len(ids)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptbxl", type=Path, required=True, help="PTB-XL 1.0.3 folder (ptbxl_database.csv)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="write the split JSON here")
    group.add_argument("--check", type=Path, help="recompute and compare with this committed split")
    args = ap.parse_args()
    split = make_split(args.ptbxl, read_excluded())
    if ECGBENCH_FILE.exists():
        split["ecgbench_overlap"] = ecgbench_overlap(split)
    text = json.dumps(split, indent=1) + "\n"
    if args.check:
        if args.check.read_text() != text:
            raise SystemExit(f"{args.check} differs from the recomputed split")
        print(f"{args.check}: matches")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    shown = {k: split[k] for k in ("counts", "frozen", "fresh")} | {"ecgbench": split.get("ecgbench_overlap")}
    print(json.dumps(shown, indent=1))


def load_split(path: Path) -> dict:
    """The committed split, for ``run_eval`` and ``fresh``: frozen, fresh and excluded ECG ids and the frozen and fresh
    patient ids, as sets."""
    data = json.loads(Path(path).read_text())
    out = {k: set(data[f"{k}_ids"]) for k in ("frozen", "fresh", "excluded")}
    out |= {f"{k}_patients": set(data[f"{k}_patient_ids"]) for k in ("frozen", "fresh")}
    return out


if __name__ == "__main__":
    main()
