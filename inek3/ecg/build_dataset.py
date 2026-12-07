"""Build one split of the ECG reading dataset: render the images and write Halo SFT-VLM rows.

Each row is a ``prompt`` conversation as a JSON string (the image and the question, then the reference read), a ``reasoning_effort``
column for Halo's ``reasoning_effort_field``, and the labels and metadata the evaluation reads. Images are written
under ``<out>/images/<split>/`` and referenced by absolute path, so the dataset must be built where it is trained.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

from inek3.ecg.labels import SPLIT_FOLDS, EcgRecord, load_heart_rates, load_records
from inek3.ecg.render import IMAGE_SIZES, VARIANTS, RenderJob, render_all
from inek3.ecg.report import REASONING_EFFORT, build_answer, build_question

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 200


def _read_ecg_ids(path: Path) -> set[int]:
    """Read ``ecg_id`` values from a JSONL file with an ``ecg_id`` field, or from a file of one id per line."""
    ids = set()
    for line in path.read_text().splitlines():
        if line.strip():
            ids.add(int(json.loads(line)["ecg_id"]) if line.lstrip().startswith("{") else int(line))
    return ids


def select_records(records: list[EcgRecord], args: argparse.Namespace) -> list[EcgRecord]:
    """The split's records with a diagnostic superclass, filtered by the id lists, then sampled down to ``--limit``."""
    keep = None if args.only_ecg_ids is None else _read_ecg_ids(args.only_ecg_ids)
    drop = set() if args.exclude_ecg_ids is None else _read_ecg_ids(args.exclude_ecg_ids)
    chosen = [
        r
        for r in records
        if r.fold in SPLIT_FOLDS[args.split]
        and r.superclasses
        and (keep is None or r.ecg_id in keep)
        and r.ecg_id not in drop
        and (r.heart_rate is not None or args.heart_rates is None)
    ]
    if args.limit and args.limit < len(chosen):
        chosen = random.Random(args.seed).sample(chosen, args.limit)
    return sorted(chosen, key=lambda r: r.ecg_id)


def build_jobs(records: list[EcgRecord], args: argparse.Namespace) -> list[RenderJob]:
    """One job per record and variant, or with ``--photo-share`` one job per record whose variant is drawn."""
    # The size is part of the path: a rebuild at another size must not reuse images, and the changed paths also give
    # Halo's dataset map cache a new key.
    # absolute(), not resolve(): on Modal the mount point is a symlink into the volume's internal path, and rows
    # must name the mount path that every container shares.
    image_dir = (args.out / "images" / args.split / args.size).absolute()
    rng = random.Random(args.seed)
    jobs = []
    for record in records:
        if args.photo_share is None:
            variants = args.variants
        else:
            variants = ["photo" if rng.random() < args.photo_share else "clean"]
        for variant in variants:
            jobs.append(
                RenderJob(
                    record=(args.ptbxl / record.record).absolute(),
                    variant=variant,
                    seed=args.seed * 1_000_000 + record.ecg_id,
                    dest=image_dir / variant / f"{record.ecg_id}.jpg",
                    size=IMAGE_SIZES[args.size],
                )
            )
    missing = [j.record for j in jobs if not j.record.with_suffix(".hea").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} WFDB records are missing under --ptbxl, e.g. {missing[0]}.hea")
    return jobs


def build_row(record: EcgRecord, job: RenderJob, with_heart_rate: bool) -> dict:
    """A Halo SFT-VLM row for ``record`` rendered by ``job``, with the evaluation's labels alongside."""
    question = build_question(with_heart_rate)
    conversation = [
        {"role": "user", "content": [{"type": "image", "image": str(job.dest)}, {"type": "text", "text": question}]},
        {"role": "assistant", "content": build_answer(record, with_heart_rate)},
    ]
    return {
        # A JSON string: the user turn's content is a list and the assistant's a string, which one Arrow column
        # cannot hold; Halo parses a string conversation the same way.
        "prompt": json.dumps(conversation),
        "reasoning_effort": REASONING_EFFORT,
        "ecg_id": record.ecg_id,
        "patient_id": record.patient_id,
        "fold": record.fold,
        "variant": job.variant,
        "superclasses": sorted(record.superclasses),
        "rhythms": sorted(record.rhythms),
        "heart_rate": record.heart_rate,
        "age": record.age,
        "sex": record.sex,
        "device": record.device,
        "noisy": record.noisy,
        "pacemaker": record.pacemaker,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl", type=Path, required=True, help="PTB-XL 1.0.3 folder (ptbxl_database.csv, records500/)")
    ap.add_argument("--kit", type=Path, required=True, help="ecg-image-kit checkout")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=sorted(SPLIT_FOLDS), required=True)
    ap.add_argument("--limit", type=int, default=0, help="sample this many records (0: all)")
    ap.add_argument("--variants", default="clean", help="comma list; every record is rendered in each")
    ap.add_argument("--photo-share", type=float, help="instead render one image per record, photo with this chance")
    ap.add_argument("--size", choices=sorted(IMAGE_SIZES), default="full")
    ap.add_argument("--heart-rates", type=Path, help="PTB-XL+ feature CSV; adds the heart-rate line")
    ap.add_argument("--heart-rate-column", help="column of --heart-rates holding the ventricular rate")
    ap.add_argument("--only-ecg-ids", type=Path, help="keep only these ECGs (JSONL with ecg_id, or one id per line)")
    ap.add_argument("--exclude-ecg-ids", type=Path, help="drop these ECGs, e.g. the records probed on Dec 7")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.variants = args.variants.split(",")
    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        ap.error(f"unknown variants {sorted(unknown)}; choose from {VARIANTS}")
    if (args.heart_rates is None) != (args.heart_rate_column is None):
        ap.error("--heart-rates and --heart-rate-column go together")

    heart_rates = None if args.heart_rates is None else load_heart_rates(args.heart_rates, args.heart_rate_column)
    records = select_records(load_records(args.ptbxl, heart_rates), args)
    jobs = build_jobs(records, args)
    by_id = {r.ecg_id: r for r in records}
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / f"{args.split}.jsonl"
    logger.info(f"{args.split}: {len(records)} records, {len(jobs)} images, {args.workers} workers")
    with open(rows_path.with_suffix(".part"), "w") as f:
        for n, (job, _) in enumerate(zip(jobs, render_all(jobs, args.kit, args.workers), strict=True), start=1):
            record = by_id[int(job.dest.stem)]
            f.write(json.dumps(build_row(record, job, heart_rates is not None)) + "\n")
            if n % PROGRESS_EVERY == 0 or n == len(jobs):
                logger.info(f"  {n}/{len(jobs)}")
    rows_path.with_suffix(".part").rename(rows_path)
    logger.info(f"wrote {rows_path}")


if __name__ == "__main__":
    main()
