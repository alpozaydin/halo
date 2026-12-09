"""A0: rebuild the fold-9 pilot eval rows (500 ECGs x clean/photo) locally and unpack the R/M/pilot/base predictions.

The real val.jsonl lives on Modal. evaluate.py needs only ecg_id, patient_id, variant, rhythms, superclasses and
heart_rate per row, so the rows are rebuilt from PTB-XL + PTB-XL+ with the team's own label code (dbe1ceff snapshot)
and agent Q's id list. Output goes to the scratch folder given as argv[1].
Usage: python3 -I a0_rows.py <outdir> <snapshot-or-patched-src>
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

out = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
sys.dont_write_bytecode = True
from inek3.ecg import labels  # noqa: E402

ROOT = Path("~/Developer/halo-competition")
BACKUP = Path("~/Developer/halo-competition-backup")
ids = [int(x) for x in (ROOT / "research/deep/r3/ecg-quality/pilot_val_ids.txt").read_text().split()]
hr = labels.load_heart_rates(BACKUP / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
recs = {r.ecg_id: r for r in labels.load_records(BACKUP / "dl-ptbxl-meta", hr)}
out.mkdir(parents=True, exist_ok=True)
with open(out / "val.jsonl", "w") as f:
    for variant in ("clean", "photo"):
        for i in ids:
            r = recs[i]
            assert r.fold == 9 and r.superclasses, i
            f.write(json.dumps({"ecg_id": i, "patient_id": r.patient_id, "fold": r.fold, "variant": variant,
                                "rhythms": sorted(r.rhythms), "superclasses": sorted(r.superclasses),
                                "heart_rate": r.heart_rate}) + "\n")
E = ROOT / "team-repos/inek3-halo/exp"
preds = {"base": E / "ecg-pilot/results/2026-12-08-pilot-lora-sft/preds-base.jsonl.gz",
         "pilot": E / "ecg-pilot/results/2026-12-08-pilot-lora-sft/preds-tuned.jsonl.gz",
         "R": E / "ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval/preds-tuned-R.jsonl.gz",
         "M": E / "ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval/preds-tuned-M.jsonl.gz"}
for name, src in preds.items():
    with gzip.open(src, "rb") as fi, open(out / f"preds-{name}.jsonl", "wb") as fo:
        shutil.copyfileobj(fi, fo)
print(f"wrote {len(ids) * 2} rows and {len(preds)} pred files to {out}")
