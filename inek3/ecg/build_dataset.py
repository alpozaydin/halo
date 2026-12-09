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
from dataclasses import replace
from pathlib import Path

from inek3.ecg.labels import (
    RHYTHMS,
    SPLIT_FOLDS,
    EcgRecord,
    load_12sl_statements,
    load_heart_rates,
    load_measurements,
    load_records,
    rate_consistent_rhythms,
)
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


# Extra copies per record for --oversample (rare classes and rate tails; agent L, r4-rare.md). A record gets the
# largest factor of its groups; the fractional part is a seeded coin. Groups use the record's own rhythm set, so a
# rate build oversamples the relabelled classes.
REPEAT_FACTORS = {
    "AFIB, rate <= 100": 2.0,  # the pilot-replay arm R found AFIB mostly when fast: 1/18 under 90 bpm, 6/12 above
    "AFIB, rate > 100": 1.3,
    "STACH": 2.0,
    "rate > 105, not AFIB": 1.5,  # fast sinus rows: the hard negatives for AFIB and the top of the HR range
    "HYP": 1.5,
    "SBRAD, rate < 50": 1.5,
}
COPY_SEED_STRIDE = 50_000_000  # > every ecg_id, so copy seeds never collide with first-copy seeds


def repeat_factor(record: EcgRecord) -> float:
    """How many times ``record`` appears in an oversampled train split (1.0 = once)."""
    rate = None if record.heart_rate is None else round(record.heart_rate)
    groups = []
    if "AFIB" in record.rhythms:
        groups.append("AFIB, rate <= 100" if rate is not None and rate <= 100 else "AFIB, rate > 100")
    if "STACH" in record.rhythms:
        groups.append("STACH")
    if rate is not None and rate > 105 and "AFIB" not in record.rhythms:
        groups.append("rate > 105, not AFIB")
    if "HYP" in record.superclasses:
        groups.append("HYP")
    if "SBRAD" in record.rhythms and rate is not None and rate < 50:
        groups.append("SBRAD, rate < 50")
    return max([1.0] + [REPEAT_FACTORS[g] for g in groups])


def build_repeat_jobs(records: list[EcgRecord], jobs: list[RenderJob], args: argparse.Namespace) -> list[RenderJob]:
    """Extra renders of oversampled records: copy 1 uses the other variant than the record's first image (clean and
    photo), later copies draw the variant as --photo-share does; every copy has its own render seed and file. A
    separate generator keeps the first-copy draw identical to a build without --oversample."""
    first = {_ecg_id(j): j for j in jobs}
    rng = random.Random(args.seed + 1)
    extra = []
    for record in records:
        x = repeat_factor(record)
        copies = int(x) + (1 if rng.random() < x - int(x) else 0)
        base = first[record.ecg_id]
        for copy in range(1, copies):
            if copy == 1:
                variant = "photo" if base.variant == "clean" else "clean"
            else:
                variant = "photo" if rng.random() < (args.photo_share or 0.5) else "clean"
            extra.append(
                RenderJob(
                    record=base.record,
                    variant=variant,
                    seed=base.seed + copy * COPY_SEED_STRIDE,
                    dest=base.dest.parent.parent / variant / f"{record.ecg_id}_r{copy}.jpg",
                    size=base.size,
                )
            )
    return extra


def _ecg_id(job: RenderJob) -> int:
    """The ECG id of a job from its file name: ``<ecg_id>.jpg`` or ``<ecg_id>_r<copy>.jpg``."""
    return int(job.dest.stem.split("_")[0])


def _copy(job: RenderJob) -> int:
    return int(job.dest.stem.split("_r")[1]) if "_r" in job.dest.stem else 0


_UNSET = object()


def build_row(
    record: EcgRecord,
    job: RenderJob,
    with_heart_rate: bool,
    rhythm_labels: str = "ptbxl",
    rate_rhythms=_UNSET,
    measurements: dict[str, float] | None = None,
) -> dict:
    """A Halo SFT-VLM row for ``record`` rendered by ``job``, with the evaluation's labels alongside.

    ``rhythms`` is the label set the answer was built from (``rhythm_labels``). ``rhythms_ptbxl`` always holds PTB-XL's
    own rhythm statements. ``rhythms_rate`` (only when 12SL statements were given) holds the rate-consistent set, or
    ``None`` where that rule leaves the record out. An eval split built with ``ptbxl`` labels and ``--twelve-sl``
    therefore keeps every row and can be scored under either label set."""
    question = build_question(with_heart_rate, with_measurements=measurements is not None)
    conversation = [
        {"role": "user", "content": [{"type": "image", "image": str(job.dest)}, {"type": "text", "text": question}]},
        {"role": "assistant", "content": build_answer(record, with_heart_rate, measurements)},
    ]
    row = {
        # A JSON string: the user turn's content is a list and the assistant's a string, which one Arrow column
        # cannot hold; Halo parses a string conversation the same way.
        "prompt": json.dumps(conversation),
        "reasoning_effort": REASONING_EFFORT,
        "ecg_id": record.ecg_id,
        "patient_id": record.patient_id,
        "fold": record.fold,
        "variant": job.variant,
        "copy": _copy(job),
        "superclasses": sorted(record.superclasses),
        "rhythms": sorted(record.rhythms),
        "rhythms_ptbxl": sorted(c for c in record.scp_codes if c in RHYTHMS),
        "rhythm_labels": rhythm_labels,
        "heart_rate": record.heart_rate,
        "age": record.age,
        "sex": record.sex,
        "device": record.device,
        "noisy": record.noisy,
        "pacemaker": record.pacemaker,
    }
    if rate_rhythms is not _UNSET:
        row["rhythms_rate"] = None if rate_rhythms is None else sorted(rate_rhythms)
    return row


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
    ap.add_argument("--rhythm-labels", choices=("ptbxl", "rate"), default="ptbxl",
                    help="rate: answers use rate-consistent rhythm lines (labels.rate_consistent_rhythms) and records "
                    "that rule leaves out are dropped; needs --twelve-sl and --heart-rates")
    ap.add_argument("--twelve-sl", type=Path,
                    help="PTB-XL+ 12sl_statements.csv; also adds a rhythms_rate column to every row")
    ap.add_argument("--oversample", action="store_true",
                    help="train only: extra renders of rare-class and rate-tail records (REPEAT_FACTORS)")
    ap.add_argument("--measurement-lines", action="store_true",
                    help="open each answer with heart rate, P waves, QRS duration and axis from --heart-rates (12SL)")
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
    if args.rhythm_labels == "rate" and (args.twelve_sl is None or args.heart_rates is None):
        ap.error("--rhythm-labels rate needs --twelve-sl and --heart-rates")
    if args.measurement_lines and args.heart_rates is None:
        ap.error("--measurement-lines reads the 12SL table given by --heart-rates")
    if args.oversample and args.split != "train":
        ap.error("--oversample is for the train split only; eval splits keep one image per record and variant")

    # Without heart rates every record has heart_rate None and rate_consistent_rhythms cannot relabel by rate, so
    # rhythms_rate would silently hold PTB-XL's labels.
    if args.twelve_sl is not None and args.heart_rates is None:
        ap.error("--twelve-sl needs --heart-rates: rhythms_rate is computed from the 12SL rate")
    # build_repeat_jobs pairs each record with its one first image; --variants clean,photo gives two.
    if args.oversample and args.photo_share is None and len(args.variants) > 1:
        ap.error("--oversample needs one first image per record: use --photo-share, or a single --variants entry")
    heart_rates = None if args.heart_rates is None else load_heart_rates(args.heart_rates, args.heart_rate_column)
    records = select_records(load_records(args.ptbxl, heart_rates), args)
    # Sampling and the photo draw happen before any relabelling, so a rate build keeps the same ids, variants and
    # render seeds as a ptbxl build with the same arguments (a subset of them, after the drops).
    jobs = build_jobs(records, args)
    rate = {}
    if args.twelve_sl is not None:
        twelve_sl = load_12sl_statements(args.twelve_sl)
        rate = {r.ecg_id: rate_consistent_rhythms(r, twelve_sl.get(r.ecg_id, frozenset())) for r in records}
    if args.rhythm_labels == "rate":
        kept = [replace(r, rhythms=rate[r.ecg_id]) for r in records if rate[r.ecg_id] is not None]
        logger.info(f"rate-consistent rhythms: kept {len(kept)} of {len(records)} records")
        records = kept
        jobs = [j for j in jobs if rate[_ecg_id(j)] is not None]
    measurements = load_measurements(args.heart_rates) if args.measurement_lines else None
    if measurements is not None:
        kept = [r for r in records if r.ecg_id in measurements]
        logger.info(f"--measurement-lines: {len(records) - len(kept)} records without all three 12SL measurements dropped")
        records = kept
        jobs = [j for j in jobs if _ecg_id(j) in measurements]
    if args.oversample:
        extra = build_repeat_jobs(records, jobs, args)
        logger.info(f"oversample: {len(extra)} extra renders on top of {len(jobs)}")
        jobs += extra
    by_id = {r.ecg_id: r for r in records}
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / f"{args.split}.jsonl"
    logger.info(f"{args.split}: {len(records)} records, {len(jobs)} images, {args.workers} workers")
    with open(rows_path.with_suffix(".part"), "w") as f:
        for n, (job, _) in enumerate(zip(jobs, render_all(jobs, args.kit, args.workers), strict=True), start=1):
            record = by_id[_ecg_id(job)]
            extra = {"rate_rhythms": rate[record.ecg_id]} if rate else {}
            if measurements is not None:
                extra["measurements"] = measurements[record.ecg_id]
            row = build_row(record, job, heart_rates is not None, args.rhythm_labels, **extra)
            f.write(json.dumps(row) + "\n")
            if n % PROGRESS_EVERY == 0 or n == len(jobs):
                logger.info(f"  {n}/{len(jobs)}")
    rows_path.with_suffix(".part").rename(rows_path)
    logger.info(f"wrote {rows_path}")


if __name__ == "__main__":
    main()
