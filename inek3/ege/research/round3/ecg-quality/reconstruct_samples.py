"""Rebuild the pilot's train (2,000) and val (500) record samples with Alp's own select_records rule
(build_dataset.py:35-50: split folds, has a superclass, has a heart rate, random.Random(seed=0).sample, sorted),
and check the val sample against the ecg_ids in the raw preds. Writes pilot_train_ids.txt / pilot_val_ids.txt.

Usage: python3 -I reconstruct_samples.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import alp_labels, load_preds, records_by_id  # noqa: E402

HERE = Path(__file__).parent


def sample(split: str, limit: int, seed: int = 0) -> list[int]:
    recs = sorted(records_by_id().values(), key=lambda r: r.ecg_id)  # load_records keeps csv order = ecg_id order
    chosen = [r for r in recs if r.fold in alp_labels.SPLIT_FOLDS[split] and r.superclasses and r.heart_rate is not None]
    print(f"{split}: {len(chosen)} eligible records")
    if limit and limit < len(chosen):
        chosen = random.Random(seed).sample(chosen, limit)
    return sorted(r.ecg_id for r in chosen)


def main():
    val = sample("val", 500)
    pred_ids = sorted({p["ecg_id"] for p in load_preds("tuned")})
    print("val sample == preds ecg_ids:", val == pred_ids, f"(overlap {len(set(val) & set(pred_ids))}/500)")
    train = sample("train", 2000)
    (HERE / "pilot_val_ids.txt").write_text("\n".join(map(str, val)) + "\n")
    (HERE / "pilot_train_ids.txt").write_text("\n".join(map(str, train)) + "\n")
    # photo/clean draw for train: build_jobs uses rng = Random(seed) and one rng.random() per record in sorted order
    rng = random.Random(0)
    photo = sum(rng.random() < 0.5 for _ in train)
    print(f"train photo share draw: {photo}/2000 photo")


if __name__ == "__main__":
    main()
