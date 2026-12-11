"""ECGBench ``ptb-test`` (PULSE-ECG/ECGBench) as eval rows for our reader: images, rows, strata and a manifest.

Each item is a PTB-XL fold-10 record drawn by PULSE's renderer. ``build`` lays its PNG on white as ``render`` does and
writes it at its own size (``native``) and scaled into the training canvas on whole 28-px tokens (``up``). Rows come
from ``build_dataset.build_row`` with labels from ``labels.load_records``, so ``predict`` and ``evaluate`` read them.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from inek3.ecg.build_dataset import build_row
from inek3.ecg.fold10_split import ECGBENCH_FILE, EXCLUDED_FILE, SPLIT_FILE, SPLITS_DIR, load_split, read_excluded
from inek3.ecg.labels import (
    SUPERCLASSES,
    EcgRecord,
    load_12sl_statements,
    load_heart_rates,
    load_measurements,
    load_records,
    rate_consistent_rhythms,
    read_ecg_ids,
)
from inek3.ecg.render import IMAGE_SIZES, JPEG_QUALITY, RenderJob, flatten_on_white
from inek3.ecg.report import build_question

logger = logging.getLogger(__name__)

# The locked adapter trained on format (b): build_dataset --heart-rates --measurement-lines.
QUESTION = build_question(True, with_measurements=True)
THEIR_PROMPT = (
    "You are provided with an ECG signal image. Please classify the ECG image into the following diagnostic statement "
    "classes:\nNORM: Normal ECG\nMI: Myocardial Infarction\nSTTC: ST/T Change\nCD: Conduction Disturbance\n"
    "HYP: Hypertrophy. Directly output the class name and separate with a semicolon."
)
# Variant -> (image, question). The last one is written only with --native-theirs.
VARIANTS = {
    "ecgb-up": ("up", "ours"),
    "ecgb-up-theirs": ("up", "theirs"),
    "ecgb-native": ("native", "ours"),
    "ecgb-native-theirs": ("native", "theirs"),
}
TOKEN_PX = 28  # one Glimmer image token per 28x28 px (render.IMAGE_SIZES)
ID_PATTERN = re.compile(r"ptb-xl-(\d+)")
IMAGE_PATH = "ptb-xl/{:05d}_hr-0.png"
PARQUET_COLUMNS = ("id", "image_path", "image", "conversations")
PARQUET_BATCH = 64
IMAGE_BATCH = 128  # items decoded at a time, so the 3 GB parquet never sits in memory
IN_ECGINSTRUCT_FILE = SPLITS_DIR / "ecgbench-ptb-test-in-ecginstruct.txt"
IN_ECGINSTRUCT_COUNT = 753  # ECGBench items among ECGInstruct's rows (r7-sota.md section G, full scan)
HEART_RATE_COLUMN = "HR_Ventr_Global"  # the column the locked adapter's rows were built with
SMOKE_ROWS = 3  # predict_lora's built-in smoke reads the first three 'clean' rows
# Printed header (r7-sota.md C1.5b): the page's top band, dark ink only so the red grid drops out, read by tesseract.
# Band, width and threshold were chosen on the 21 hand-labelled ECGBench samples; 20 of them land in their class.
HEADER_BAND = 0.16
HEADER_WIDTH = 1000
HEADER_INK_BELOW = 120  # max(R, G, B) under this is ink
MEASUREMENT_TEXT = re.compile(r"Rate:|QRS|axis|QTc|PR:", re.IGNORECASE)
DEMOGRAPHIC_TEXT = re.compile(r"Sex:|Age:|Height|Weight", re.IGNORECASE)


@dataclass(frozen=True)
class EcgBenchItem:
    """One ECGBench row: its position, ECGBench id, PTB-XL id, image path, PNG bytes, prompt and gold answer."""

    index: int
    source_id: str
    ecg_id: int
    image_path: str
    png: bytes
    prompt: str
    answer: str

    @property
    def gold(self) -> frozenset[str]:
        return parse_gold(self.answer)


@dataclass(frozen=True)
class ItemImages:
    """What ``write_images`` wrote for one item: the source mode, both sizes and the header class (None: no OCR)."""

    ecg_id: int
    mode: str
    native: tuple[int, int]
    up: tuple[int, int]
    header: str | None


@dataclass(frozen=True)
class Labels:
    """The reference tables ``build_dataset`` reads, keyed by ``ecg_id``."""

    records: dict[int, EcgRecord]
    measurements: dict[int, dict[str, float]]
    twelve_sl: dict[int, frozenset[str]]


def parse_ecg_id(source_id: str) -> int:
    """The PTB-XL ``ecg_id`` of an ECGBench id ``ptb-xl-<ecg_id>``; raises ValueError on any other form."""
    match = ID_PATTERN.fullmatch(source_id)
    if match is None:
        raise ValueError(f"ECGBench id {source_id!r} is not 'ptb-xl-<ecg_id>', the form the id mapping reads")
    return int(match.group(1))


def parse_gold(answer: str) -> frozenset[str]:
    """The superclass set of an ECGBench answer such as ``STTC;MI``; raises ValueError on an empty or unknown label."""
    labels = frozenset(part.strip() for part in answer.split(";") if part.strip())
    if not labels or not labels <= set(SUPERCLASSES):
        raise ValueError(f"ECGBench answer {answer!r} is not a ';'-separated set of {SUPERCLASSES}")
    return labels


def parse_item(index: int, row: dict) -> EcgBenchItem:
    """One parquet row as an item. Raises ValueError when the id, image path, turns, prompt or answer differ from the
    ``ptb-test`` form, since every later step relies on it."""
    ecg_id = parse_ecg_id(row["id"])
    if row["image_path"] != IMAGE_PATH.format(ecg_id):
        raise ValueError(f"row {index}: image path {row['image_path']!r} does not name ECG {ecg_id}")
    turns = row["conversations"]
    if [turn["from"] for turn in turns] != ["human", "gpt"]:
        raise ValueError(f"row {index}: turns {[turn['from'] for turn in turns]}, expected ['human', 'gpt']")
    if turns[0]["value"] != THEIR_PROMPT:
        raise ValueError(f"row {index}: the prompt differs from THEIR_PROMPT: {turns[0]['value'][:80]!r}")
    image = row["image"]
    png = image.get("bytes") if isinstance(image, dict) else None
    if not png:
        raise ValueError(f"row {index}: the image column holds no embedded bytes ({type(image).__name__})")
    parse_gold(turns[1]["value"])
    return EcgBenchItem(index=index, source_id=row["id"], ecg_id=ecg_id, image_path=row["image_path"], png=png,
                        prompt=turns[0]["value"], answer=turns[1]["value"])


def read_parquet_rows(path: Path) -> Iterator[dict]:
    """The rows of the ECGBench parquet as dicts, a batch at a time: ``image`` is ``{"bytes", "path"}``."""
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415  optional: only reading the parquet needs it
    except ImportError as error:
        raise SystemExit("reading the ECGBench parquet needs pyarrow: pip install pyarrow, or build on Modal "
                         "(inek3/modal/ecgbench_build.py)") from error
    for batch in pq.ParquetFile(path).iter_batches(batch_size=PARQUET_BATCH, columns=list(PARQUET_COLUMNS)):
        yield from batch.to_pylist()


def resolve_up_size(size: tuple[int, int], canvas: tuple[int, int] = IMAGE_SIZES["full"]) -> tuple[int, int]:
    """``size`` scaled by min(canvas_w / w, canvas_h / h), each side floored to whole tokens. Integer arithmetic, so
    the side that binds fills the canvas exactly where a float scale could land one token short."""
    (w, h), (cw, ch) = size, canvas
    scaled = (cw, h * cw // w) if cw * h <= ch * w else (w * ch // h, ch)
    out = (scaled[0] // TOKEN_PX * TOKEN_PX, scaled[1] // TOKEN_PX * TOKEN_PX)
    if 0 in out:
        raise ValueError(f"image {w}x{h} scales to {scaled[0]}x{scaled[1]}, under one {TOKEN_PX}-px token on a side")
    return out


def header_class(text: str) -> str:
    """``demo+meas``, ``meas``, ``demo`` or ``none``: which kinds of printed header OCR found in ``text``."""
    meas, demo = bool(MEASUREMENT_TEXT.search(text)), bool(DEMOGRAPHIC_TEXT.search(text))
    return "demo+meas" if meas and demo else "meas" if meas else "demo" if demo else "none"


def header_band(page: Image.Image) -> Image.Image:
    """The top band of a flattened page, ``HEADER_WIDTH`` px wide, as black ink on white (mode L)."""
    w, h = page.size
    band = page.crop((0, 0, w, max(1, int(h * HEADER_BAND))))
    band = band.resize((HEADER_WIDTH, max(1, int(band.height * HEADER_WIDTH / w))), Image.Resampling.BICUBIC)
    ink = np.asarray(band.convert("RGB")).max(axis=2) < HEADER_INK_BELOW
    return Image.fromarray(np.where(ink, 0, 255).astype(np.uint8))


def read_header_text(page: Image.Image) -> str:
    """Tesseract's text for the header band of ``page``, on one thread (builds already run a process per core)."""
    buffer = io.BytesIO()
    header_band(page).save(buffer, "PNG")
    done = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "6"], input=buffer.getvalue(), capture_output=True,
                          check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return done.stdout.decode(errors="replace")


def find_tesseract() -> str | None:
    """The version line of the tesseract on PATH, or None when there is none."""
    if shutil.which("tesseract") is None:
        return None
    done = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, check=True)
    return (done.stdout or done.stderr).splitlines()[0]


def _save_jpeg(image: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    image.save(partial, "JPEG", quality=JPEG_QUALITY)
    partial.rename(dest)


def write_images(png: bytes, ecg_id: int, image_dir: Path, ocr: bool) -> ItemImages:
    """Write ``native/<ecg_id>.jpg`` and ``up/<ecg_id>.jpg`` under ``image_dir`` from one ECGBench PNG; with ``ocr``,
    also read its printed header. JPEG, because ``predict`` sends every image as ``image/jpeg``."""
    with Image.open(io.BytesIO(png)) as opened:
        mode = opened.mode
        page = flatten_on_white(opened)
    up_size = resolve_up_size(page.size)
    _save_jpeg(page, image_dir / "native" / f"{ecg_id}.jpg")
    _save_jpeg(page.resize(up_size, Image.Resampling.LANCZOS), image_dir / "up" / f"{ecg_id}.jpg")
    return ItemImages(ecg_id, mode, page.size, up_size, header_class(read_header_text(page)) if ocr else None)


def _row_question(row: dict) -> str:
    """The text part of a build_dataset row's user turn."""
    return json.loads(row["prompt"])[0]["content"][-1]["text"]


def verify_question(path: Path, question: str = QUESTION) -> None:
    """Raise SystemExit unless the first row of ``path`` asks exactly ``question``."""
    with open(path) as f:
        found = _row_question(json.loads(next(line for line in f if line.strip())))
    if found != question:
        at = next((i for i, (a, b) in enumerate(zip(found, question, strict=False)) if a != b),
                  min(len(found), len(question)))
        raise SystemExit(f"{path} asks another question than QUESTION, first at character {at}: "
                         f"{found[at:at + 40]!r} against {question[at:at + 40]!r}")


def read_smoke_lines(path: Path, count: int = SMOKE_ROWS) -> list[str]:
    """The first ``count`` 'clean' rows of ``path`` as written, for predict_lora's smoke. Raises SystemExit when there
    are fewer or one asks another question than QUESTION."""
    lines = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["variant"] != "clean":
                continue
            if _row_question(row) != QUESTION:
                raise SystemExit(f"{path}: smoke row ECG {row['ecg_id']} asks another question than QUESTION")
            lines.append(line.rstrip("\n"))
            if len(lines) == count:
                return lines
    raise SystemExit(f"{path} has {len(lines)} 'clean' rows; predict_lora's smoke reads {count}")


def load_in_ecginstruct(path: Path, expected: int = IN_ECGINSTRUCT_COUNT) -> set[int]:
    """The ECGBench ``ecg_id`` values present in ECGInstruct. Raises SystemExit unless the file names ``expected``."""
    ids = read_ecg_ids(path)
    if len(ids) != expected:
        raise SystemExit(f"{path} names {len(ids)} ECGs, not {expected}; check the list, or pass "
                         "--expect-in-ecginstruct with the count you mean to use")
    return ids


def load_labels(ptbxl: Path, heart_rates: Path, heart_rate_column: str, twelve_sl: Path) -> Labels:
    """The tables build_dataset reads: PTB-XL records with the 12SL heart rate, 12SL measurements and statements."""
    records = load_records(ptbxl, load_heart_rates(heart_rates, heart_rate_column))
    return Labels({r.ecg_id: r for r in records}, load_measurements(heart_rates), load_12sl_statements(twelve_sl))


def fold10_parts() -> dict[int, str]:
    """``ecg_id`` -> ``frozen``, ``fresh`` or the exclusion reason, from the committed fold-10 split."""
    split = load_split(SPLIT_FILE)
    parts = dict.fromkeys(split["frozen"], "frozen") | dict.fromkeys(split["fresh"], "fresh")
    return parts | read_excluded()


def skip_reason(ecg_id: int, labels: Labels) -> str | None:
    """Why no row can carry ``ecg_id``'s reference answer, or None when one can."""
    record = labels.records.get(ecg_id)
    if record is None:
        return "not in ptbxl_database.csv"
    if not record.superclasses:
        return "no diagnostic superclass in PTB-XL"
    if record.heart_rate is None:
        return "no 12SL heart rate"
    if ecg_id not in labels.measurements:
        return "no 12SL measurements (P waves, QRS duration, QRS axis)"
    return None


def build_item_rows(item: EcgBenchItem, images: ItemImages, labels: Labels, image_dir: Path,
                    variants: tuple[str, ...]) -> dict[str, dict]:
    """The item's row for each variant, as ``build_dataset`` writes a fold-9 eval row with ``--measurement-lines
    --twelve-sl``. A ``theirs`` row asks ECGBench's prompt and carries its answer instead."""
    record = labels.records[item.ecg_id]
    rate = rate_consistent_rhythms(record, labels.twelve_sl.get(item.ecg_id, frozenset()))
    rows = {}
    for variant in variants:
        kind, question = VARIANTS[variant]
        dest = image_dir / kind / f"{item.ecg_id}.jpg"
        job = RenderJob(record=Path(record.record), variant=variant, seed=0, dest=dest, size=getattr(images, kind))
        row = build_row(record, job, True, "ptbxl", rate_rhythms=rate, measurements=labels.measurements[item.ecg_id])
        if question == "theirs":
            user = [{"type": "image", "image": str(dest)}, {"type": "text", "text": item.prompt}]
            answer = {"role": "assistant", "content": item.answer}
            row["prompt"] = json.dumps([{"role": "user", "content": user}, answer])
        rows[variant] = row
    return rows


def gold_line(item: EcgBenchItem, size: tuple[int, int]) -> str:
    """The item with the fields, in order, of the datasets-server pull ``ecgbench_ptbtest_gold.jsonl``."""
    return json.dumps({"row_idx": item.index, "id": item.source_id, "image_path": item.image_path, "w": size[0],
                       "h": size[1], "prompt": item.prompt, "gold": item.answer})


def _write(path: Path, text: str) -> str:
    """Write ``text`` through a .part file and return its sha256."""
    partial = path.with_suffix(".part")
    partial.write_text(text)
    partial.rename(path)
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _spread(values: list[int]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def _count(values: Iterable[str | bool | None]) -> dict[str, int]:
    """Counts keyed by the value, with true, false and null spelled as in JSON."""
    return dict(Counter(v if isinstance(v, str) else json.dumps(v) for v in values))


def write_all_images(rows: Iterable[dict], image_dir: Path, ocr: bool,
                     workers: int) -> tuple[list[EcgBenchItem], list[ItemImages]]:
    """Parse the parquet ``rows`` and write each item's images, ``IMAGE_BATCH`` items at a time over ``workers``."""
    source, items, images = iter(rows), [], []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else contextlib.nullcontext() as pool:
        mapper = map if pool is None else pool.map
        while batch := [parse_item(len(items) + n, row) for n, row in
                        enumerate(itertools.islice(source, IMAGE_BATCH))]:
            items += batch
            images += mapper(write_images, [i.png for i in batch], [i.ecg_id for i in batch],
                             itertools.repeat(image_dir), itertools.repeat(ocr))
            logger.info(f"  {len(items)} items")
    return items, images


def verify_ids(ids: list[int], expected_ids: set[int] | None, in_ecginstruct: set[int]) -> None:
    """Raise SystemExit when an id repeats, the ids differ from ``expected_ids``, or the ECGInstruct list names an
    id that is not an item."""
    repeated = [ecg_id for ecg_id, n in Counter(ids).items() if n > 1]
    if repeated:
        raise SystemExit(f"{len(repeated)} ECG ids appear more than once, e.g. {repeated[0]}")
    if expected_ids is not None and set(ids) != expected_ids:
        raise SystemExit(f"the parquet's ECG ids differ from the frozen ECGBench list: {len(set(ids) - expected_ids)} "
                         f"extra, {len(expected_ids - set(ids))} missing")
    stray = sorted(in_ecginstruct - set(ids))
    if stray:
        raise SystemExit(f"{len(stray)} ids of the ECGInstruct list are not ECGBench items, e.g. {stray[0]}")


def summarize_images(images: list[ItemImages]) -> dict:
    """Source modes, the spread of native sizes, the up sizes and their token counts."""
    tokens = [(m.up[0] // TOKEN_PX) * (m.up[1] // TOKEN_PX) for m in images]
    return {
        "source_modes": dict(Counter(m.mode for m in images)),
        "native": {"width": _spread([m.native[0] for m in images]), "height": _spread([m.native[1] for m in images])},
        "up": {"sizes": dict(Counter(f"{m.up[0]}x{m.up[1]}" for m in images).most_common()),
               "tokens": _spread(tokens)},
    }


def build(rows: Iterable[dict], labels: Labels, out_dir: Path, *, variants: tuple[str, ...], in_ecginstruct: set[int],
          fold10: dict[int, str], expected_ids: set[int] | None, question_from: Path | None = None,
          smoke_from: Path | None = None, ocr_version: str | None = None, workers: int = 1,
          inputs: dict[str, Path] | None = None) -> dict:
    """Write ``images/``, ``rows.jsonl``, ``gold.jsonl``, ``strata.json`` and ``manifest.json`` under ``out_dir``
    from the parquet ``rows``; returns the manifest. OCR runs only with ``ocr_version`` (tesseract's version line).

    Items whose record cannot carry a reference answer are skipped and listed with the reason. A gold set that
    differs from ours is counted and listed while its rows keep our labels. Raises SystemExit before writing any row
    when the question check, the smoke rows, the item ids or the ECGInstruct list do not hold."""
    if question_from is not None:
        verify_question(question_from)
    smoke_lines = read_smoke_lines(smoke_from) if smoke_from is not None else []
    # absolute(), not resolve(): on Modal the mount point is a symlink; rows must name the shared mount path.
    image_dir = (out_dir / "images").absolute()
    items, images = write_all_images(rows, image_dir, ocr_version is not None, workers)
    verify_ids([item.ecg_id for item in items], expected_ids, in_ecginstruct)

    by_variant: dict[str, list[str]] = {v: [] for v in variants}
    kept, skipped, disagreements = [], [], []
    for item, image in zip(items, images, strict=True):
        record = labels.records.get(item.ecg_id)
        if record is not None and record.superclasses != item.gold:
            disagreements.append({"ecg_id": item.ecg_id, "gold": sorted(item.gold),
                                  "ours": sorted(record.superclasses)})
        reason = skip_reason(item.ecg_id, labels)
        if reason is not None:
            skipped.append({"ecg_id": item.ecg_id, "id": item.source_id, "reason": reason})
            logger.warning(f"skipped ECG {item.ecg_id}: {reason}")
            continue
        kept.append(item)
        for variant, row in build_item_rows(item, image, labels, image_dir, variants).items():
            by_variant[variant].append(json.dumps(row))

    out_dir.mkdir(parents=True, exist_ok=True)
    lines = smoke_lines + [line for v in variants for line in by_variant[v]]
    pairs = list(zip(items, images, strict=True))
    strata = {str(i.ecg_id): {"in_ecginstruct": i.ecg_id in in_ecginstruct, "header": m.header,
                              "fold10_split": fold10.get(i.ecg_id)} for i, m in pairs}
    outputs = {
        "rows.jsonl": _write(out_dir / "rows.jsonl", "".join(line + "\n" for line in lines)),
        "gold.jsonl": _write(out_dir / "gold.jsonl", "".join(gold_line(i, m.native) + "\n" for i, m in pairs)),
        "strata.json": _write(out_dir / "strata.json", json.dumps(strata, indent=1) + "\n"),
    }
    header = ({"status": "done", "tesseract": ocr_version, "band": HEADER_BAND, "width": HEADER_WIDTH,
               "ink_below": HEADER_INK_BELOW} if ocr_version is not None else
              {"status": "missing", "reason": "tesseract is not on PATH: the header stratum is null for every item"})
    manifest = {
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in (inputs or {}).items()},
        "outputs": outputs,
        "items": len(items),
        "items_with_rows": len(kept),
        "skipped": skipped,
        "label_disagreements": {"count": len(disagreements), "items": disagreements},
        "ids_match_frozen_list": None if expected_ids is None else True,
        "folds": {str(k): n for k, n in sorted(Counter(labels.records[i.ecg_id].fold for i in kept).items())},
        "rows": {"total": len(lines), "smoke": len(smoke_lines), **{v: len(by_variant[v]) for v in variants}},
        "smoke_ecg_ids": [json.loads(line)["ecg_id"] for line in smoke_lines],
        "question": QUESTION,
        "question_from": None if question_from is None else str(question_from),
        "their_prompt": THEIR_PROMPT,
        "image_sizes": summarize_images(images),
        "strata": {k: _count(s[k] for s in strata.values()) for k in ("in_ecginstruct", "header", "fold10_split")},
        "header_ocr": header,
    }
    _write(out_dir / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    logger.info(f"{len(items)} items, {len(kept)} with rows, {len(skipped)} skipped, {len(disagreements)} label "
                f"disagreements; wrote {out_dir}")
    return manifest


def check_clean(manifest: dict) -> None:
    """Stop a build whose gold disagrees with our labels on any item or that skipped any item. The manifest is
    already written, so its ``label_disagreements`` and ``skipped`` lists say which items and why."""
    disagreements, skipped = manifest["label_disagreements"]["count"], len(manifest["skipped"])
    if disagreements or skipped:
        raise SystemExit(f"ECGBench build not clean: {disagreements} gold disagreements and {skipped} skipped items "
                         f"(see manifest.json); rerun with --allow-unclean only if the card states both counts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write images, rows, gold, strata and manifest from the ptb-test parquet")
    b.add_argument("--parquet", type=Path, required=True, help="ptb-test/test-00000-of-00001.parquet")
    b.add_argument("--ptbxl", type=Path, required=True, help="PTB-XL 1.0.3 folder (ptbxl_database.csv)")
    b.add_argument("--heart-rates", type=Path, required=True, help="PTB-XL+ 12sl_features.csv")
    b.add_argument("--heart-rate-column", default=HEART_RATE_COLUMN)
    b.add_argument("--twelve-sl", type=Path, required=True, help="PTB-XL+ 12sl_statements.csv")
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--question-from", type=Path,
                   help="a training or eval rows file; the build stops unless its first row asks QUESTION")
    b.add_argument("--smoke-from", type=Path,
                   help="copy the first 3 'clean' rows of this rows file (e.g. val-la-meas.jsonl) for predict_lora's "
                   "built-in smoke")
    b.add_argument("--native-theirs", action="store_true", help="also write ecgb-native-theirs rows")
    b.add_argument("--in-ecginstruct", type=Path, default=IN_ECGINSTRUCT_FILE,
                   help="ECGBench ecg_ids present in ECGInstruct, one per line")
    b.add_argument("--expect-in-ecginstruct", type=int, default=IN_ECGINSTRUCT_COUNT,
                   help="the count --in-ecginstruct must hold")
    b.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    b.add_argument("--allow-unclean", action="store_true",
                   help="exit 0 even with gold disagreements or skipped items (the manifest lists them)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    in_ecginstruct = load_in_ecginstruct(args.in_ecginstruct, args.expect_in_ecginstruct)
    ocr_version = find_tesseract()
    if ocr_version is None:
        logger.warning("tesseract is not on PATH: the header stratum stays null and the manifest says so")
    variants = tuple(v for v in VARIANTS if v != "ecgb-native-theirs" or args.native_theirs)
    inputs = {"parquet": args.parquet, "ptbxl_database.csv": args.ptbxl / "ptbxl_database.csv",
              "scp_statements.csv": args.ptbxl / "scp_statements.csv", "heart_rates": args.heart_rates,
              "twelve_sl": args.twelve_sl, "in_ecginstruct": args.in_ecginstruct, "ecgbench_ids": ECGBENCH_FILE,
              "fold10_split": SPLIT_FILE, "fold10_excluded": EXCLUDED_FILE}
    for name in ("question_from", "smoke_from"):
        if getattr(args, name) is not None:
            inputs[name] = getattr(args, name)
    manifest = build(read_parquet_rows(args.parquet), load_labels(args.ptbxl, args.heart_rates, args.heart_rate_column,
                                                       args.twelve_sl),
          args.out_dir, variants=variants, in_ecginstruct=in_ecginstruct, fold10=fold10_parts(),
          expected_ids=read_ecg_ids(ECGBENCH_FILE), question_from=args.question_from, smoke_from=args.smoke_from,
          ocr_version=ocr_version, workers=args.workers, inputs=inputs)
    if not args.allow_unclean:
        check_clean(manifest)


if __name__ == "__main__":
    main()
