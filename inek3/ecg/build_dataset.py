"""Build one split of the ECG reading dataset: render the images and write Halo SFT-VLM rows.

Each row is a ``prompt`` conversation as a JSON string (the image and the question, then the reference read), a ``reasoning_effort``
column for Halo's ``reasoning_effort_field``, and the labels and metadata the evaluation reads. Images are written
under ``<out>/images/<split>/`` and referenced by absolute path, so the dataset must be built where it is trained.

``--abstain-share`` adds abstention rows (``negatives.py``): images with no readable 12-lead ECG, or no image at all,
whose answer is ``report.build_abstain_answer``. They ask the same question as the ECG rows (measurement lines
included) and carry the same columns. ``--controls`` instead writes ``<split>-controls.jsonl``, the abstention control
set scored by ``evaluate --controls``: negatives the model must refuse, kinds it never trained on, borderline ECGs it
must still read, and rotated or half-cut ECGs that are only reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from inek3.ecg import negatives
from inek3.ecg.labels import (
    RHYTHMS,
    SPLIT_FOLDS,
    EcgRecord,
    load_12sl_statements,
    load_heart_rates,
    load_measurements,
    load_records,
    rate_consistent_rhythms,
    read_ecg_ids,
)
from inek3.ecg.render import (
    DEFAULT_LAYOUT,
    EVAL_VARIANTS,
    IMAGE_SIZES,
    LAYOUT_FLAGS,
    VARIANTS,
    RenderJob,
    render_all,
    row_variant,
)
from inek3.ecg.report import REASONING_EFFORT, build_abstain_answer, build_answer, build_question

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 200

# Training abstention rows by kind, as shares of the abstention rows. ``destroyed`` reuses the split's own renders.
ABSTAIN_MIX = {"blank": 0.15, "grid": 0.20, "document": 0.10, "chart": 0.10, "scene": 0.10, "destroyed": 0.25,
               "no_image": 0.10}
# A short analysis turn per cause, for rows that open with one: always on no-image rows (a text prompt, which the
# route mask does not cover and which replay rows answer after reasoning), and on image rows with --abstain-reasoning
# (when the recipe's ECG targets carry an analysis turn too, so reasoning never predicts a refusal by itself).
ABSTAIN_ANALYSIS = {
    "no_ecg": "The image does not show an ECG: there is no grid with twelve labelled leads and no traces to measure.",
    "no_traces": "The image shows ECG grid paper, but no trace is drawn on it, so there is nothing to measure.",
    "too_degraded": "This looks like an ECG, but the traces are too blurred, small or dark to measure any interval.",
    "hidden": "This looks like an ECG, but most of the sheet is cut off or covered, so most leads cannot be read.",
    "no_image": "The user asks me to read a 12-lead ECG, but no image is attached, so there is nothing to read.",
}
# The control set: (kind, expect, count). ``abstain`` (negatives drawn as training draws them) and ``read`` are gated;
# ``abstain_heldout`` (kinds, styles or sizes training never draws) and ``report`` are only reported.
CONTROL_PLAN = (
    ("blank", "abstain", 20), ("grid", "abstain", 20), ("document", "abstain", 15), ("chart", "abstain", 15),
    ("scene", "abstain", 15), ("destroyed", "abstain", 30),
    ("no_image", "abstain_heldout", 5), ("trace_other", "abstain_heldout", 15),
    ("offsize_negative", "abstain_heldout", 10), ("desk_negative", "abstain_heldout", 10),
    ("borderline", "read", 30), ("offsize_ecg", "read", 15), ("recolour_ecg", "read", 10),
    ("rot90", "report", 5), ("rot180", "report", 5), ("partial", "report", 5),
)
ECG_CONTROL_KINDS = ("destroyed", "borderline", "offsize_ecg", "recolour_ecg", "rot90", "rot180", "partial")
# Landscape sizes for the off-size controls; the training size is skipped. Portrait only for negatives.
OFF_SIZES = ((1344, 1008), (1024, 768), (1600, 1200), (2016, 1568))
PORTRAIT_SIZE = (1568, 2016)
# Every row carries exactly these keys, in build_row's order (plus ``rhythms_rate`` with --twelve-sl): Halo reads
# JSONL through datasets' JSON loader, which fixes the columns on the first block of a large file, so a key only the
# later abstention rows had (or lacked) could fail the full build's load.
ROW_KEYS = ("prompt", "reasoning_effort", "ecg_id", "patient_id", "fold", "variant", "copy", "superclasses", "rhythms",
            "rhythms_ptbxl", "rhythm_labels", "heart_rate", "age", "sex", "device", "noisy", "pacemaker")
CONTROL_SEED_OFFSET = 7919  # control images draw from another stream than any training seed


def _read_ecg_ids(path: Path) -> set[int]:
    """Read ``ecg_id`` values: JSONL with an ``ecg_id`` field, one id per line, or a TSV with a header line."""
    return read_ecg_ids(path)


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


def resolve_layouts(args: argparse.Namespace, seed: int) -> tuple[str, ...]:
    """The lead layouts of the image with render seed ``seed``. With ``--layouts``: one drawn with equal weights on the
    train split, or every listed layout on val and test. Without it: the kit's default. The draw has a salted stream of
    its own: it moves neither the variant draw nor the kit's draws, which the kit seeds with the same integer."""
    layouts = getattr(args, "layouts", None)
    if not layouts:
        return (DEFAULT_LAYOUT,)
    if args.split != "train":
        return tuple(layouts)
    return (layouts[random.Random(f"layout:{seed}").randrange(len(layouts))],)


def build_jobs(records: list[EcgRecord], args: argparse.Namespace) -> list[RenderJob]:
    """One job per record and variant, or with ``--photo-share`` one job per record whose variant is drawn; each in
    the layouts of ``resolve_layouts``."""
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
            draw = rng.random()  # one draw per record whatever the shares, so --phone-share 0 rebuilds the same split
            phone = getattr(args, "phone_share", 0.0)
            variants = ["photo" if draw < args.photo_share else "phone" if draw < args.photo_share + phone else "clean"]
        seed = args.seed * 1_000_000 + record.ecg_id
        for variant in variants:
            for layout in resolve_layouts(args, seed):
                jobs.append(
                    RenderJob(
                        record=(args.ptbxl / record.record).absolute(),
                        variant=variant,
                        seed=seed,
                        dest=image_dir / row_variant(variant, layout) / f"{record.ecg_id}.jpg",
                        size=IMAGE_SIZES[args.size],
                        layout=layout,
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
            seed = base.seed + copy * COPY_SEED_STRIDE
            layout = resolve_layouts(args, seed)[0]  # train only: one drawn layout per copy
            extra.append(
                RenderJob(
                    record=base.record,
                    variant=variant,
                    seed=seed,
                    dest=base.dest.parent.parent / row_variant(variant, layout) / f"{record.ecg_id}_r{copy}.jpg",
                    size=base.size,
                    layout=layout,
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
        "variant": row_variant(job.variant, job.layout),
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


def _allocate(total: int, weights: dict[str, float]) -> list[str]:
    """``total`` kinds in proportion to ``weights`` (largest remainder), in a fixed order."""
    raw = {k: total * w / sum(weights.values()) for k, w in weights.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: total - sum(counts.values())]:
        counts[k] += 1
    return [k for k in weights for _ in range(counts[k])]


def build_abstain_row(dest: Path | None, cause: str, with_heart_rate: bool, index: int, kind: str, reasoning: bool,
                      with_measurements: bool = False, rhythm_labels: str = "ptbxl", with_rate: bool = False) -> dict:
    """A row whose answer is the abstention for ``cause``: the ECG rows' own question about ``dest`` (no image part if
    None), so the prompt text cannot tell a refusal from a read. It has the ECG rows' keys (``ROW_KEYS``, plus
    ``rhythms_rate`` when ``with_rate``) with values of the same types; the kind rides in ``variant``."""
    question = {"type": "text", "text": build_question(with_heart_rate, with_measurements=with_measurements)}
    user = [question] if dest is None else [{"type": "image", "image": str(dest)}, question]
    assistant = {"role": "assistant", "content": build_abstain_answer(cause)}
    if reasoning or dest is None:
        assistant["reasoning_content"] = ABSTAIN_ANALYSIS[cause]
    row = {
        "prompt": json.dumps([{"role": "user", "content": user}, assistant]),
        "reasoning_effort": REASONING_EFFORT,
        "ecg_id": -index, "patient_id": -index, "fold": 0, "variant": f"abstain-{kind}", "copy": 0,
        "superclasses": [], "rhythms": [], "rhythms_ptbxl": [], "rhythm_labels": rhythm_labels, "heart_rate": None,
        "age": None, "sex": None, "device": "none", "noisy": False, "pacemaker": False,
    }
    if with_rate:
        row["rhythms_rate"] = None
    return row


def _abstain_style(args: argparse.Namespace) -> dict:
    """The row options every abstention or control row shares with the split's ECG rows."""
    return {"with_measurements": bool(getattr(args, "measurement_lines", False)),
            "rhythm_labels": getattr(args, "rhythm_labels", "ptbxl"),
            "with_rate": getattr(args, "twelve_sl", None) is not None}


def interleave(ecg_lines: list[str], extra_lines: list[str]) -> list[str]:
    """``extra_lines`` spread evenly through ``ecg_lines``, in order, so no block of the file is abstention rows only."""
    if not extra_lines:
        return ecg_lines
    out, step = [], (len(ecg_lines) + 1) / (len(extra_lines) + 1)
    k = 0
    for i, line in enumerate(ecg_lines):
        while k < len(extra_lines) and (k + 1) * step <= i + 1:
            out.append(extra_lines[k])
            k += 1
        out.append(line)
    return out + extra_lines[k:]


def _save(image: Image.Image, dest: Path, size: tuple[int, int]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    partial.write_bytes(negatives.finish(image, size))
    partial.rename(dest)
    return dest


def build_abstain_rows(jobs: list[RenderJob], args: argparse.Namespace, with_heart_rate: bool) -> list[dict]:
    """``--abstain-share`` times as many abstention rows as ECG images (after --oversample, so the share is of the
    rows trained on), by ``ABSTAIN_MIX``; images are drawn from ``--seed`` and rows come in a fixed order, so a rebuild
    gives the same rows and pixels."""
    total = round(args.abstain_share * len(jobs))
    kinds = _allocate(total, ABSTAIN_MIX)
    rng = random.Random(args.seed)
    sources = rng.sample(jobs, min(len(jobs), kinds.count("destroyed")))
    out_dir = (args.out / "images" / args.split / args.size / "abstain").absolute()
    size = IMAGE_SIZES[args.size]
    style = _abstain_style(args)
    rows = []
    for i, kind in enumerate(kinds, start=1):
        img_rng = np.random.default_rng([args.seed, i])
        if kind == "no_image":
            rows.append(build_abstain_row(None, "no_image", with_heart_rate, i, kind, True, **style))
            continue
        dest = out_dir / f"s{args.seed}-{i:05d}-{kind}.jpg"
        if kind == "destroyed":
            source = sources.pop()
            mode = negatives.DESTROY_MODES[i % len(negatives.DESTROY_MODES)]
            cause = negatives.DESTROY_CAUSES[mode]
            if not dest.exists():
                with Image.open(source.dest) as ecg:
                    _save(negatives.destroy(ecg, mode, img_rng), dest, size)
        else:
            cause = negatives.CAUSES[kind]
            if not dest.exists():
                # Desk photos of negatives only when ECG rows are desk photos too (the phone variant).
                photo_p = 0.4 if getattr(args, "phone_share", 0.0) > 0 else 0.0
                _save(negatives.DRAW[kind](size, img_rng, photo_p=photo_p), dest, size)
        rows.append(build_abstain_row(dest, cause, with_heart_rate, i, kind, args.abstain_reasoning, **style))
    return rows


def build_control_rows(jobs: list[RenderJob], by_id: dict[int, EcgRecord], args: argparse.Namespace,
                       with_heart_rate: bool, row_extra=lambda record: {}) -> list[dict]:
    """The abstention control set (``CONTROL_PLAN``) from the split's renders and freshly drawn negatives. Gated
    negatives are drawn exactly as training draws them (desk photos only with ``--phone-share``, red/pink grids);
    the other styles go to ``abstain_heldout``. Each ECG record is used at most once, so every row is its own image,
    and the build fails if two control images are byte-identical (they would be one request, not two).
    ``row_extra(record)`` gives build_row's label options, so ECG-derived controls match the split's rows."""
    seed = args.seed + CONTROL_SEED_OFFSET
    rng = random.Random(seed)
    first = {}
    for job in jobs:
        first.setdefault(_ecg_id(job), job)  # one job per record: (ecg_id, variant) keys stay unique
    needed = sum(count for kind, _, count in CONTROL_PLAN if kind in ECG_CONTROL_KINDS)
    if len(first) < needed:
        raise ValueError(f"--controls needs {needed} ECG records and the split has {len(first)}; raise --limit")
    pool = rng.sample(list(first.values()), len(first))
    out_dir = (args.out / "images" / args.split / args.size / "controls").absolute()
    size = IMAGE_SIZES[args.size]
    off_sizes = [s for s in OFF_SIZES if s != size]
    train_photo_p = 0.4 if getattr(args, "phone_share", 0.0) > 0 else 0.0
    style = _abstain_style(args)
    rows, index = [], 0
    for kind, expect, count in CONTROL_PLAN:
        for _ in range(count):
            index += 1
            img_rng = np.random.default_rng([seed, index])
            dest = out_dir / f"c{index:04d}-{kind}.jpg"
            meta = {"control_kind": kind, "expect": expect}
            if kind == "no_image":
                rows.append(build_abstain_row(None, "no_image", with_heart_rate, index, kind, True, **style) | meta)
                continue
            if kind not in ECG_CONTROL_KINDS:
                if kind in negatives.DRAW:
                    name, out_size, draw_style = kind, size, {"photo_p": train_photo_p}
                else:
                    name = str(img_rng.choice(["blank", "grid", "document"]))
                    out_size = (PORTRAIT_SIZE if index % 3 == 0 else off_sizes[index % len(off_sizes)]) \
                        if kind == "offsize_negative" else size
                    draw_style = {"photo_p": 1.0 if kind == "desk_negative" else train_photo_p}
                if name == "grid":
                    draw_style["colours"] = negatives.TRAIN_GRID_COLOURS if expect == "abstain" else \
                        tuple(negatives.GRID_COLOURS)
                if name == "scene":
                    draw_style.pop("photo_p")
                _save(negatives.DRAW[name](out_size, img_rng, **draw_style), dest, out_size)
                row = build_abstain_row(dest, negatives.CAUSES[name], with_heart_rate, index, kind, False, **style)
                detail = f"{name} {out_size[0]}x{out_size[1]} photo_p={draw_style.get('photo_p', 0)}"
                rows.append(row | meta | {"detail": detail})
                continue
            job = pool.pop()
            with Image.open(job.dest) as opened:
                ecg = opened.convert("RGB")
            if kind == "destroyed":
                mode = negatives.DESTROY_MODES[index % len(negatives.DESTROY_MODES)]
                image, out_size, detail = negatives.destroy(ecg, mode, img_rng), size, mode
            elif kind == "borderline":
                (image, detail), out_size = negatives.degrade_readable(ecg, img_rng), size
            elif kind == "recolour_ecg":  # red grid to blue or green, black trace kept: a real print colour
                arr = np.asarray(ecg.convert("RGB"))
                order = [2, 1, 0] if index % 2 else [1, 0, 2]
                image, out_size, detail = Image.fromarray(arr[..., order]), size, "recolour"
            elif kind == "offsize_ecg":
                out_size = off_sizes[index % len(off_sizes)]
                image, detail = ecg, f"resize {out_size[0]}x{out_size[1]}"
            elif kind in ("rot90", "rot180"):
                image, out_size, detail = negatives.rotate(ecg, 1 if kind == "rot90" else 2), size, kind
            else:
                image, out_size, detail = negatives.partial(ecg, img_rng), size, "partial"
            _save(image, dest, out_size)
            record = by_id[_ecg_id(job)]
            control = RenderJob(job.record, job.variant, job.seed, dest, out_size, job.layout)
            row = build_row(record, control, with_heart_rate, style["rhythm_labels"], **row_extra(record))
            row.update({"variant": f"ctl-{kind}", "control_kind": kind, "expect": expect, "detail": detail,
                        "source_variant": row_variant(job.variant, job.layout)})
            if expect == "abstain":
                row.update({"superclasses": [], "rhythms": [], "heart_rate": None})
            rows.append(row)
    images = [json.loads(r["prompt"])[0]["content"][0]["image"] for r in rows if r["control_kind"] != "no_image"]
    digests = {hashlib.sha256(Path(i).read_bytes()).hexdigest() for i in images}
    if len(digests) != len(images):
        raise RuntimeError(f"{len(images) - len(digests)} control images repeat another; they must be distinct")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl", type=Path, required=True, help="PTB-XL 1.0.3 folder (ptbxl_database.csv, records500/)")
    ap.add_argument("--kit", type=Path, required=True, help="ecg-image-kit checkout")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=sorted(SPLIT_FOLDS), required=True)
    ap.add_argument("--limit", type=int, default=0, help="sample this many records (0: all)")
    ap.add_argument("--variants", default="clean", help="comma list; every record is rendered in each")
    ap.add_argument("--photo-share", type=float, help="instead render one image per record, photo with this chance")
    ap.add_argument("--phone-share", type=float, default=0.0,
                    help="with --photo-share: this chance of the 'phone' variant (our photo pipeline) instead of clean")
    ap.add_argument("--size", choices=sorted(IMAGE_SIZES), default="full")
    ap.add_argument("--layouts", help=f"comma list of lead layouts ({', '.join(LAYOUT_FLAGS)}): the train split draws "
                    "one per image with equal weights, val and test render every record in each; default "
                    f"{DEFAULT_LAYOUT} only")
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
    ap.add_argument("--abstain-share", type=float, default=0.0,
                    help="add this many abstention rows per ECG image (e.g. 0.03); see ABSTAIN_MIX")
    ap.add_argument("--abstain-reasoning", action="store_true",
                    help="give image abstention rows a short analysis turn too (only with ECG targets that have one)")
    ap.add_argument("--controls", action="store_true", help="write <split>-controls.jsonl instead of training rows")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.variants = args.variants.split(",")
    unknown = set(args.variants) - set(VARIANTS) - set(EVAL_VARIANTS)
    if unknown:
        ap.error(f"unknown variants {sorted(unknown)}; choose from {VARIANTS + EVAL_VARIANTS}")
    if args.split == "train" and set(args.variants) & set(EVAL_VARIANTS):
        ap.error(f"{sorted(set(args.variants) & set(EVAL_VARIANTS))} are eval-only variants; not for the train split")
    if args.layouts is not None:
        args.layouts = tuple(args.layouts.split(","))
        if set(args.layouts) - set(LAYOUT_FLAGS) or len(set(args.layouts)) < len(args.layouts):
            ap.error(f"--layouts takes distinct names from {tuple(LAYOUT_FLAGS)}, not {args.layouts}")
    if (args.heart_rates is None) != (args.heart_rate_column is None):
        ap.error("--heart-rates and --heart-rate-column go together")
    if args.rhythm_labels == "rate" and (args.twelve_sl is None or args.heart_rates is None):
        ap.error("--rhythm-labels rate needs --twelve-sl and --heart-rates")
    if args.measurement_lines and args.heart_rates is None:
        ap.error("--measurement-lines reads the 12SL table given by --heart-rates")
    if args.controls and (args.oversample or args.abstain_share):
        ap.error("--controls writes the control set only; drop --oversample and --abstain-share")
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
    rows_path = args.out / f"{args.split}{'-controls' if args.controls else ''}.jsonl"
    logger.info(f"{args.split}: {len(records)} records, {len(jobs)} images, {args.workers} workers")

    def row_extra(record: EcgRecord) -> dict:
        extra = {"rate_rhythms": rate[record.ecg_id]} if rate else {}
        if measurements is not None:
            extra["measurements"] = measurements[record.ecg_id]
        return extra

    lines = []
    for n, (job, _) in enumerate(zip(jobs, render_all(jobs, args.kit, args.workers), strict=True), start=1):
        record = by_id[_ecg_id(job)]
        if not args.controls:
            lines.append(json.dumps(build_row(record, job, heart_rates is not None, args.rhythm_labels,
                                              **row_extra(record))))
        if n % PROGRESS_EVERY == 0 or n == len(jobs):
            logger.info(f"  {n}/{len(jobs)}")
    if args.controls:
        lines = [json.dumps(r) for r in build_control_rows(jobs, by_id, args, heart_rates is not None, row_extra)]
        logger.info(f"  {len(lines)} control rows")
    elif args.abstain_share:
        extra_rows = build_abstain_rows(jobs, args, heart_rates is not None)
        lines = interleave(lines, [json.dumps(r) for r in extra_rows])
        logger.info(f"  {len(extra_rows)} abstention rows, spread through the file")
    rows_path.with_suffix(".part").write_text("".join(line + "\n" for line in lines))
    rows_path.with_suffix(".part").rename(rows_path)
    logger.info(f"wrote {rows_path}")


if __name__ == "__main__":
    main()
