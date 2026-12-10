"""ECG-Image-Database D0 (Reyna et al., Kaggle physionet/ecg-image-database, CC BY-ND 4.0) as eval rows for our reader.

D0 holds 977 PTB-XL records, laser-printed by ecg-image-kit with an ID/age/sex header and captured nine ways. Each
record gets our clean and photo renders (build_dataset with the fold-9 gate flags) plus one row per D0 capture: the
clean row with its image swapped for the capture, prepared as the demo prepares an upload. The probe's launch lines
and its read-out live here too. Rows, images and manifest stay on the Volume: resized D0 copies are derivatives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from inek3.ecg import robustness_probe
from inek3.ecg.fold10_split import SPLITS_DIR, read_excluded
from inek3.ecg.labels import (
    SPLIT_FOLDS,
    EcgRecord,
    load_heart_rates,
    load_measurements,
    load_records,
    read_ecg_ids,
)
from inek3.ecg.render import IMAGE_SIZES, JPEG_QUALITY
from inek3.ecg.report import build_question
from inek3.ecg.sweep_readout import load_preds, load_rows, rnd

KAGGLE_DATASET = "physionet/ecg-image-database"
# The nine captures of note 2026-12-10-egemertbalcik-real-paper-probe, section 2. D0 also ships 01 and 14 (PDF) and 15.
CAPTURES = {
    "02": "digital page with header",
    "04": "colour scan",
    "05": "greyscale scan",
    "06": "phone photo",
    "07": "monitor photo",
    "10": "stained photo",
    "11": "mould photo",
    "12": "mould colour scan",
    "13": "mould black-and-white scan",
}
OUR_VARIANTS = ("clean", "photo")
VARIANTS = OUR_VARIANTS + tuple(f"d0-{c}" for c in CAPTURES)
D0_ID = re.compile(r"D0/D0_(\d{6})/")
# Per split: the committed id list and the build name (a folder under /mnt/halo/ecg).
ID_FILES = {"val": SPLITS_DIR / "real-paper-fold9.txt", "test": SPLITS_DIR / "real-paper-fold10.txt"}
NAMES = {"val": "real-paper", "test": "real-paper-f10"}
OURS = "ours"  # subfolder of a build that ecg_pipeline.build renders our clean and photo rows into
# Our renders' flags: those of the fold-9 gate rows /mnt/halo/ecg/g1/val-la-meas.jsonl (the Gate 1 build chain's VAL
# plus --measurement-lines), with the record list in place of --limit 500.
HR = "--heart-rates /mnt/halo/ecg/raw/ptb-xl-plus/12sl_features.csv --heart-rate-column HR_Ventr_Global"
SL = "--twelve-sl /mnt/halo/ecg/raw/ptb-xl-plus/12sl_statements.csv"
OUR_FLAGS = f"--variants clean,photo --rhythm-labels ptbxl {SL} {HR} --measurement-lines"
HEART_RATE_COLUMN = "HR_Ventr_Global"
FETCH_WORKERS = 2  # Kaggle rate-limits downloads per token; more workers only reach the limit sooner
FETCH_ATTEMPTS = 5  # errors other than the rate limit, per file
RATE_LIMIT_PAUSE_S = 120
RATE_LIMIT_PAUSE_MAX_S = 900
BUDGET_REASON = "not fetched within the time budget"
EXIT_RETRY = 75  # fetch stage: the budget ran out before every file was fetched; run the stage again
QUESTION = build_question(True, with_measurements=True)
RESIZE_RULE = ("EXIF rotation, alpha flattened on white, padded on white to the 2016:1568 aspect (centred), LANCZOS "
               "to 2016x1568, JPEG quality 92: the demo's upload rule (glimmer_serving.prepare_image, fit='pad'); the "
               "renderer's stretch would squeeze the 3000x4000 portrait monitor photos (07) by 1.7x")
# The read-out: checkpoint-1640 and base Glimmer, one pass per variant, forced route.
CHECKPOINT = robustness_probe.CHECKPOINT
MODELS = {"c1640": "C1640", "base": "base"}
PREDS_DIRS = {"val": "/mnt/halo/preds/real-paper", "test": "/mnt/halo/preds/real-paper-f10"}
ROUTE = "--answer-route user"
# Pairs read besides every variant against clean (note section 2): what paper and camera cost against the page.
EXTRA_PAIRS = (("d0-04", "d0-02"), ("d0-06", "d0-02"))
TRIGGER = ("on D0 phone photos (06), checkpoint-1640's superclass BA is >= 5 points below its own D0 02 read of the "
           "same records, or\nit abstains falsely on >= 5% of the D0 06 rows.")


def capture_file(ecg_id: int, capture: str) -> str:
    """The Kaggle file name of a D0 capture: 02 is the PNG page, every other capture a JPEG."""
    return f"D0/D0_{ecg_id:06d}/D0_{ecg_id:06d}_{capture}.{'png' if capture == '02' else 'jpeg'}"


def record_files(ecg_id: int) -> list[str]:
    """The D0 files a record needs: its WFDB header and signal (the id evidence), then the nine captures."""
    stem = f"D0/D0_{ecg_id:06d}/D0_{ecg_id:06d}"
    return [f"{stem}.hea", f"{stem}.dat", *(capture_file(ecg_id, c) for c in CAPTURES)]


def read_folds(ptbxl_database_csv: Path) -> dict[int, int]:
    """``ecg_id`` -> ``strat_fold`` from PTB-XL's ``ptbxl_database.csv``."""
    with open(ptbxl_database_csv, newline="") as f:
        return {int(float(row["ecg_id"])): int(row["strat_fold"]) for row in csv.DictReader(f)}


def select_ids(names: Iterable[str], folds: dict[int, int], split: str, excluded: Iterable[int] = ()) -> list[int]:
    """The D0 record ids of ``split``'s fold in the Kaggle listing ``names``, without ``excluded``. Raises ValueError
    for a D0 id that is not a PTB-XL ``ecg_id``."""
    ids = {int(m.group(1)) for m in map(D0_ID.match, names) if m}
    unknown = sorted(ids - set(folds))
    if unknown:
        raise ValueError(f"D0 ids {unknown[:5]} are not PTB-XL ecg_ids; the id mapping does not hold")
    drop = set(excluded)
    return sorted(i for i in ids if folds[i] in SPLIT_FOLDS[split] and i not in drop)


def resolve_excluded(split: str) -> dict[int, str]:
    """Records left out of ``split``: on test, the fold-10 records the Dec 7 base probe or the demo already showed."""
    return read_excluded() if split == "test" else {}


def verify_record_id(ecg_id: int, header: str, d0_dat: bytes, ptbxl_dat: bytes) -> None:
    """Raise ValueError unless the D0 header names record ``D0_<ecg_id>`` and its signal file is byte-identical to
    PTB-XL's 500 Hz record of ``ecg_id``."""
    name = header.split(maxsplit=1)[0] if header.strip() else ""
    if name != f"D0_{ecg_id:06d}":
        raise ValueError(f"D0 header of ECG {ecg_id} names record {name!r}")
    if hashlib.sha256(d0_dat).digest() != hashlib.sha256(ptbxl_dat).digest():
        raise ValueError(f"D0 signal of ECG {ecg_id} differs from PTB-XL's 500 Hz record: not the same ECG")


def prepare_capture(raw: bytes, size: tuple[int, int] = IMAGE_SIZES["full"]) -> bytes:
    """The JPEG the model reads for a D0 capture (``RESIZE_RULE``)."""
    with Image.open(io.BytesIO(raw)) as opened:
        page = ImageOps.exif_transpose(opened).convert("RGBA")
    flat = Image.new("RGB", page.size, "white")
    flat.paste(page, mask=page.getchannel("A"))
    (tw, th), (w, h) = size, flat.size
    padded = (w, round(w * th / tw)) if w * th > h * tw else (round(h * tw / th), h)
    canvas = Image.new("RGB", padded, "white")
    canvas.paste(flat, ((padded[0] - w) // 2, (padded[1] - h) // 2))
    if canvas.size != size:
        canvas = canvas.resize(size, Image.Resampling.LANCZOS)
    out = io.BytesIO()
    canvas.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def build_capture_row(clean_row: dict, capture: str, image: Path) -> dict:
    """``clean_row`` with its image swapped for the D0 ``capture`` at ``image``; labels, question and keys unchanged."""
    conversation = json.loads(clean_row["prompt"])
    conversation[0]["content"][0]["image"] = str(image)
    return {**clean_row, "prompt": json.dumps(conversation), "variant": f"d0-{capture}"}


def verify_our_rows(rows: list[dict]) -> None:
    """Raise SystemExit unless every row asks ``QUESTION``, carries PTB-XL rhythm labels and a ``rhythms_rate`` column,
    as the fold-9 gate rows do."""
    for row in rows:
        user = json.loads(row["prompt"])[0]["content"]
        if user[-1]["text"] != QUESTION:
            raise SystemExit(f"ECG {row['ecg_id']} ({row['variant']}) asks another question than the gate rows")
        if row.get("rhythm_labels") != "ptbxl" or "rhythms_rate" not in row:
            raise SystemExit(f"ECG {row['ecg_id']} ({row['variant']}) was not built with --rhythm-labels ptbxl and "
                             "--twelve-sl; rebuild our rows with OUR_FLAGS")


def explain_dropped(ecg_id: int, records: dict[int, EcgRecord], measurements: dict[int, dict]) -> str:
    """Why build_dataset wrote no row for ``ecg_id`` under ``OUR_FLAGS`` (its select_records and measurement filters)."""
    record = records.get(ecg_id)
    if record is None:
        return "not in ptbxl_database.csv"
    if not record.superclasses:
        return "no diagnostic superclass in PTB-XL"
    if record.heart_rate is None:
        return "no 12SL heart rate (HR_Ventr_Global)"
    if ecg_id not in measurements:
        return "no complete 12SL measurements (P waves, QRS duration, axis)"
    return "unexplained: build_dataset kept the record by every filter it applies"


def assemble_rows(ours: list[dict], ids: list[int], capture_image: Callable[[int, str], Path | None]) -> tuple[
        list[dict], list[int], dict[int, list[str]]]:
    """Rows for ``ids`` in ``VARIANTS`` order (each variant's records by id), records build_dataset dropped (no row of
    any variant), and records that lack only some variants, with the variants they lack. ``capture_image`` returns the
    prepared image of a capture, or None if there is none."""
    by_key = {(r["ecg_id"], r["variant"]): r for r in ours}
    stray = sorted({r["ecg_id"] for r in ours} - set(ids))
    if stray:
        raise SystemExit(f"our rows hold ECGs outside the id list, e.g. {stray[:5]}; they were built from another list")
    dropped = [i for i in ids if not any((i, v) in by_key for v in OUR_VARIANTS)]
    lacking, kept = {}, [i for i in ids if i not in dropped]
    rows = {v: [] for v in VARIANTS}
    for ecg_id in kept:
        missing = [v for v in OUR_VARIANTS if (ecg_id, v) not in by_key]
        for capture in CAPTURES:
            image = capture_image(ecg_id, capture)
            if image is None:
                missing.append(f"d0-{capture}")
            elif (ecg_id, "clean") in by_key:
                rows[f"d0-{capture}"].append(build_capture_row(by_key[(ecg_id, "clean")], capture, image))
        if missing:
            lacking[ecg_id] = missing
        for v in OUR_VARIANTS:
            if (ecg_id, v) in by_key:
                rows[v].append(by_key[(ecg_id, v)])
    return [row for v in VARIANTS for row in rows[v]], dropped, lacking


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    partial.write_bytes(data)
    partial.rename(dest)


def fetch_files(names: list[str], raw_dir: Path, budget_s: float) -> dict[str, str]:
    """Download every Kaggle file of ``names`` that is not yet under ``raw_dir`` (at its Kaggle path). Returns the files
    not fetched, with the reason; ``BUDGET_REASON`` marks those left when ``budget_s`` ran out. Reads KAGGLE_API_TOKEN.

    Kaggle limits downloads per token: once it says so, every worker waits (``RATE_LIMIT_PAUSE_S``, doubling while the
    limit holds), since a retry inside the limit only extends it."""
    from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: PLC0415  optional: only the Modal build downloads

    local, lock = threading.local(), threading.Lock()
    deadline = time.monotonic() + budget_s
    state = {"done": 0, "limited": 0, "pause_until": 0.0, "pause_s": RATE_LIMIT_PAUSE_S}

    def wait_for_limit() -> None:
        while (delay := state["pause_until"] - time.monotonic()) > 0:
            time.sleep(min(delay, 30))

    def limited() -> None:
        with lock:
            now = time.monotonic()
            state["limited"] += 1
            if state["pause_until"] <= now:
                state["pause_until"] = now + state["pause_s"]
                print(f"[fetch] {time.strftime('%H:%M:%S')} rate limited after {state['done']} downloads: all "  # noqa: T201
                      f"workers wait {state['pause_s']:.0f} s", flush=True)
                state["pause_s"] = min(RATE_LIMIT_PAUSE_MAX_S, 2 * state["pause_s"])

    def download(name: str, dest: Path) -> str | None:
        if not hasattr(local, "api"):
            local.api = KaggleApi()
            local.api.authenticate()
        errors = 0
        while time.monotonic() < deadline:
            wait_for_limit()
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    local.api.dataset_download_file(KAGGLE_DATASET, name, path=tmp, quiet=True)
                except Exception as exc:  # noqa: BLE001  the client raises requests' errors and its own
                    text = f"{type(exc).__name__}: {str(exc)[:160]}"
                    if "429" in text or "rate limit" in text.lower():
                        limited()
                        continue
                    errors += 1
                    if errors >= FETCH_ATTEMPTS:
                        return text
                    time.sleep(5 * errors)
                    continue
                got = [p for p in Path(tmp).rglob("*") if p.is_file()]
                if not got:  # the client prints "You have been rate limited" and returns without a file
                    limited()
                    continue
                data = got[0].read_bytes() if len(got) == 1 else b""
                if len(got) == 1 and got[0].suffix == ".zip":
                    with zipfile.ZipFile(io.BytesIO(data)) as archive:
                        inner = archive.namelist()
                        data = archive.read(inner[0]) if len(inner) == 1 else b""
                if not data:
                    return f"the download left {len(got)} files, or an empty file, or a zip of other than one file"
                _write_atomic(dest, data)
                with lock:
                    state["done"] += 1
                    state["pause_s"] = RATE_LIMIT_PAUSE_S
                    if state["done"] % 50 == 0:
                        print(f"[fetch] {time.strftime('%H:%M:%S')} {state['done']} downloaded, "  # noqa: T201
                              f"{state['limited']} rate-limited replies", flush=True)
                return None
        return BUDGET_REASON

    def one(name: str) -> tuple[str, str | None]:
        dest = raw_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            return name, None
        return name, download(name, dest)

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        return {name: error for name, error in pool.map(one, names) if error is not None}


def _prepare_one(job: tuple[Path, Path]) -> dict:
    """Prepare one capture (``prepare_capture``) into its row image; describe the original and the output."""
    raw_path, dest = job
    raw = raw_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as opened:
        info = {"sha256": _sha256(raw), "bytes": len(raw), "format": opened.format, "mode": opened.mode,
                "size": list(opened.size), "exif_orientation": opened.getexif().get(0x0112)}
    jpeg = prepare_capture(raw)
    _write_atomic(dest, jpeg)
    return info | {"image": str(dest), "image_sha256": _sha256(jpeg)}


def capture_image_path(out: Path, split: str, ecg_id: int, capture: str) -> Path:
    """Where a prepared capture goes, beside build_dataset's ``images/<split>/<size>/<variant>/<ecg_id>.jpg``."""
    return out.absolute() / "images" / split / "full" / f"d0-{capture}" / f"{ecg_id}.jpg"


def fetch_stage(split: str, out: Path, ptbxl: Path, workers: int, budget_s: float) -> None:
    """Download the D0 files of ``split``'s records, prove each id against PTB-XL's signal, prepare the captures and
    write ``<out>/raw/fetch.json``. Exits with ``EXIT_RETRY`` when ``budget_s`` runs out first (the files so far stay),
    and raises SystemExit, after writing fetch.json, on any file that is missing or wrong."""
    ids = sorted(read_ecg_ids(ID_FILES[split]))
    raw_dir = out / "raw"
    names = [name for i in ids for name in record_files(i)]
    failures = fetch_files(names, raw_dir, budget_s)
    if BUDGET_REASON in failures.values():
        left = sum(reason == BUDGET_REASON for reason in failures.values())
        print(f"[fetch] {time.strftime('%H:%M:%S')} budget spent: {len(names) - len(failures)} of {len(names)} files "  # noqa: T201
              f"here, {left} left; run the stage again", flush=True)
        raise SystemExit(EXIT_RETRY)
    records = {r.ecg_id: r for r in load_records(ptbxl)}
    mapping, wrong = {}, {}
    for i in ids:
        stem = raw_dir / f"D0/D0_{i:06d}/D0_{i:06d}"
        if any(n in failures for n in record_files(i)[:2]):
            continue
        header, d0_dat = stem.with_suffix(".hea").read_text(), stem.with_suffix(".dat").read_bytes()
        try:
            verify_record_id(i, header, d0_dat, (ptbxl / f"{records[i].record}.dat").read_bytes())
        except (ValueError, KeyError) as error:
            wrong[i] = str(error)
            continue
        mapping[i] = {"header": header.splitlines()[0], "dat_sha256": _sha256(d0_dat),
                      "ptbxl_record": records[i].record}
    jobs = [(raw_dir / capture_file(i, c), capture_image_path(out, split, i, c))
            for i in ids for c in CAPTURES if capture_file(i, c) not in failures]
    prepared, unreadable = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_prepare_one, job): job for job in jobs}
        for future, (raw_path, _) in futures.items():
            name = str(raw_path.relative_to(raw_dir))
            try:
                prepared[name] = future.result()
            except Exception as error:  # noqa: BLE001  PIL raises many types on a bad file; reported per file
                unreadable[name] = f"{type(error).__name__}: {error}"
    report = {"ids": ids, "files": len(names), "fetch_failures": failures, "id_mismatch": wrong, "mapping": mapping,
              "unreadable": unreadable, "captures": prepared}
    _write_atomic(raw_dir / "fetch.json", (json.dumps(report, indent=1) + "\n").encode())
    print(f"[fetch] {split}: {len(ids)} records, {len(names)} files, {len(failures)} not fetched, "  # noqa: T201
          f"{len(mapping)} ids proven by signal, {len(wrong)} wrong, {len(prepared)} captures prepared, "
          f"{len(unreadable)} unreadable", flush=True)
    problems = {**failures, **{str(i): e for i, e in wrong.items()}, **unreadable}
    if problems:
        raise SystemExit("D0 inputs missing or wrong:\n" + "\n".join(f"  {k}: {v}" for k, v in sorted(problems.items())))


def rows_stage(split: str, out: Path, ptbxl: Path, heart_rates: Path, listing: Path | None) -> None:
    """Write ``<out>/<split>.jsonl`` (our clean and photo rows, then the nine D0 captures) and ``manifest.json``.
    Raises SystemExit, after writing the manifest, when a record that has rows lacks a variant."""
    ids = sorted(read_ecg_ids(ID_FILES[split]))
    fetched = json.loads((out / "raw" / "fetch.json").read_text())
    if fetched["ids"] != ids:
        raise SystemExit(f"{out}/raw/fetch.json was written for another id list; run --stage fetch again")
    listing_check = "not run: no listing given"
    listing_info = None
    if listing is not None:
        listing_bytes = listing.read_bytes()
        names = [name for name, _ in json.loads(listing_bytes)]
        listed = select_ids(names, read_folds(ptbxl / "ptbxl_database.csv"), split, resolve_excluded(split))
        if listed != ids:
            raise SystemExit(f"{ID_FILES[split].name} holds {len(ids)} ids, the listing gives {len(listed)}")
        listing_check = "equal"
        listing_info = {"path": str(listing), "sha256": _sha256(listing_bytes), "files": len(names)}
    ours_path = out / OURS / f"{split}.jsonl"
    if not ours_path.exists():
        raise SystemExit(f"{ours_path} is missing: run ecg_pipeline.py::build --name {out.name}/{OURS} first "
                         f"(real_paper launch --split {split})")
    ours_bytes = ours_path.read_bytes()
    ours = [json.loads(line) for line in ours_bytes.decode().splitlines() if line.strip()]
    verify_our_rows(ours)
    prepared = fetched["captures"]

    def capture_image(ecg_id: int, capture: str) -> Path | None:
        entry = prepared.get(capture_file(ecg_id, capture))
        return Path(entry["image"]) if entry and Path(entry["image"]).exists() else None

    rows, dropped, lacking = assemble_rows(ours, ids, capture_image)
    hr = load_heart_rates(heart_rates, HEART_RATE_COLUMN)
    records = {r.ecg_id: r for r in load_records(ptbxl, hr)}
    measurements = load_measurements(heart_rates)
    reasons = {i: explain_dropped(i, records, measurements) for i in dropped}
    rows_bytes = "".join(json.dumps(r) + "\n" for r in rows).encode()
    per_variant = {v: sum(r["variant"] == v for r in rows) for v in VARIANTS}
    manifest = {
        "status": "failed: records lack variants" if lacking else "ok",
        "split": split, "fold": sorted(SPLIT_FOLDS[split])[0],
        "embargo": "fold 10: no answer on these rows is read before the Dec 11 09:00 decision" if split == "test"
        else None,
        "source": {"kaggle": KAGGLE_DATASET, "part": "D0", "licence": "CC BY-ND 4.0: images stay on the Volume",
                   "listing": listing_info, "captures": CAPTURES},
        "ids": {"file": ID_FILES[split].name, "sha256": _sha256(ID_FILES[split].read_bytes()), "count": len(ids),
                "rule": f"D0 records in PTB-XL fold {sorted(SPLIT_FOLDS[split])[0]}"
                        + (", without fold10-excluded.tsv" if split == "test" else ""),
                "listing_check": listing_check},
        "id_mapping": {"rule": "D0_<ecg_id, 6 digits>: the .hea names that record and the .dat is byte-identical to "
                               "PTB-XL 1.0.3's records500 <ecg_id>_hr.dat",
                       "proven": len(fetched["mapping"]), "records": fetched["mapping"]},
        "resize": {"rule": RESIZE_RULE, "size": list(IMAGE_SIZES["full"]), "jpeg_quality": JPEG_QUALITY},
        "our_rows": {"path": str(ours_path), "sha256": _sha256(ours_bytes), "flags": OUR_FLAGS,
                     "question_sha256": _sha256(QUESTION.encode())},
        "inputs": prepared,
        "rows": {"path": str(out / f"{split}.jsonl"), "sha256": _sha256(rows_bytes), "count": len(rows),
                 "records": len(ids) - len(dropped) - len(lacking), "per_variant": per_variant},
        "dropped_by_build_dataset": {str(i): reasons[i] for i in dropped},
        "lacking": {str(i): v for i, v in lacking.items()},
    }
    if not lacking:
        _write_atomic(out / f"{split}.jsonl", rows_bytes)
    _write_atomic(out / "manifest.json", (json.dumps(manifest, indent=1) + "\n").encode())
    sizes = sorted({(v["size"][0], v["size"][1]) for v in prepared.values()})
    print(f"[rows] {split}: {len(ids)} records listed, {manifest['rows']['records']} with all {len(VARIANTS)} "  # noqa: T201
          f"variants, {len(rows)} rows; per variant {per_variant}; dropped by build_dataset "
          f"{manifest['dropped_by_build_dataset'] or 'none'}; ids proven by signal {len(fetched['mapping'])}; "
          f"listing check {listing_check}; original sizes {sizes}; rows sha256 {manifest['rows']['sha256'][:16]}",
          flush=True)
    if lacking:
        raise SystemExit("records lack variants, no rows written:\n" + "\n".join(
            f"  ECG {i}: {', '.join(v)}" for i, v in sorted(lacking.items())))


def pass_name(model: str, variant: str) -> str:
    return f"{model}-{variant}"


def launch_commands(split: str = "val") -> str:
    """The two CPU builds, the predict_lora session and the read-out of ``split``, pasted from the repo root."""
    name, rows, preds = NAMES[split], f"/mnt/halo/ecg/{NAMES[split]}/{split}.jsonl", PREDS_DIRS[split]
    ids = f"/repo/inek3/ecg/splits/{ID_FILES[split].name}"
    passes = [f"{pass_name(m, v)}|{served}|--variant {v} --conditions image {ROUTE}"
              for m, served in MODELS.items() for v in VARIANTS]
    return "\n".join([
        f'modal run --detach inek3/modal/ecg_pipeline.py::build --name {name}/{OURS} --split {split} \\',
        f'  --extra "--only-ecg-ids {ids} {OUR_FLAGS}"',
        f"modal run --detach inek3/modal/real_paper_build.py::build_rows --split {split}",
        f"modal run --detach inek3/modal/ecg_pipeline.py::predict_lora --rows {rows} \\",
        f'  --out-dir {preds} --loras "C1640={CHECKPOINT}" --smoke-model C1640 \\',
        '  --passes "' + " ; ".join(passes) + '"',
        f"modal run inek3/modal/real_paper_build.py::readout --split {split}",
    ])


def readout(rows_path: Path, preds_dir: Path) -> dict:
    """Per model, every variant against our clean render of the same records, then ``EXTRA_PAIRS``, with
    robustness_probe's paired metrics (sweep_readout's patient bootstrap); then the trigger of note section 3."""
    rows = {v: load_rows(rows_path, v) for v in VARIANTS}
    out = {}
    for model in MODELS:
        preds = {}
        for v in VARIANTS:
            found = [preds_dir / f"{pass_name(model, v)}{s}" for s in (".jsonl", ".jsonl.gz")]
            found = [p for p in found if p.exists()]
            preds[v] = load_preds(found[0], v, "image")[0] if found else None
        pairs = [(v, "clean") for v in VARIANTS if v != "clean"] + list(EXTRA_PAIRS)
        entries = {}
        for probe, ref in pairs:
            key = f"{probe} vs {ref}"
            if preds[probe] is None or preds[ref] is None:
                entries[key] = {"status": "missing"}
                continue
            entries[key] = robustness_probe.read_pass(rows[ref], preds[ref], rows[probe], preds[probe])
        out[model] = entries
    phone = out["c1640"]["d0-06 vs d0-02"]
    if phone.get("status") != "ok":
        verdict = "cannot be read: a c1640 d0-06 or d0-02 pass is missing or incomplete"
    else:
        fires = -phone["sup_ba"]["diff"] >= 5 - robustness_probe.EPS or \
            phone["abstain"]["probe"] >= 0.05 - robustness_probe.EPS
        verdict = "fires" if fires else "does not fire"
    return {"passes": out, "trigger": verdict}


def format_report(out: dict) -> str:
    lines = []
    for model, entries in out["passes"].items():
        lines.append(f"== {model}")
        lines += [robustness_probe.format_pass(name, entry, width=18) for name, entry in entries.items()]
    lines += ["", "Differences: probe minus reference (clean, or the D0 02 page); BA, complete and abstain in points, "
              "hr_mae in bpm; 95% patient bootstrap. In each column 'clean' is the reference's value.", "",
              "Trigger (note 2026-12-10-egemertbalcik-real-paper-probe, section 3):", TRIGGER, f"-> {out['trigger']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch", help="print the builds, the predict_lora session and the read-out")
    launch.add_argument("--split", choices=sorted(NAMES), default="val")
    select = sub.add_parser("select", help="print the D0 ids of a split from a Kaggle file listing")
    select.add_argument("--listing", type=Path, required=True, help="JSON list of [name, bytes] from the Kaggle API")
    select.add_argument("--ptbxl-database", type=Path, required=True, help="PTB-XL's ptbxl_database.csv")
    select.add_argument("--split", choices=sorted(NAMES), required=True)
    select.add_argument("--check", action="store_true", help="fail unless the committed id list holds exactly these")
    b = sub.add_parser("build", help="fetch the D0 captures of a split and write its rows and manifest")
    b.add_argument("--split", choices=sorted(NAMES), required=True)
    b.add_argument("--out", type=Path, required=True, help="the build folder, e.g. /mnt/halo/ecg/real-paper")
    b.add_argument("--ptbxl", type=Path, required=True, help="PTB-XL 1.0.3 folder")
    b.add_argument("--heart-rates", type=Path, required=True, help="PTB-XL+ 12sl_features.csv")
    b.add_argument("--listing", type=Path, help="the Kaggle file listing (JSON [name, bytes]) to check the ids against")
    b.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    b.add_argument("--stage", choices=("fetch", "rows", "all"), default="all")
    b.add_argument("--fetch-budget-s", type=float, default=6 * 3600,
                   help=f"stop starting downloads after this many seconds and exit {EXIT_RETRY}")
    r = sub.add_parser("readout", help="score the passes against our clean render, paired by record")
    r.add_argument("--rows", type=Path, required=True)
    r.add_argument("--preds-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, help="also write the read-out as JSON")
    args = ap.parse_args(argv)
    if args.command == "launch":
        print(launch_commands(args.split))  # noqa: T201  the printed commands are the interface
    elif args.command == "build":
        if args.stage in ("fetch", "all"):
            fetch_stage(args.split, args.out, args.ptbxl, args.workers, args.fetch_budget_s)
        if args.stage in ("rows", "all"):
            rows_stage(args.split, args.out, args.ptbxl, args.heart_rates, args.listing)
    elif args.command == "select":
        names = [name for name, _ in json.loads(args.listing.read_text())]
        ids = select_ids(names, read_folds(args.ptbxl_database), args.split, resolve_excluded(args.split))
        if args.check and set(ids) != read_ecg_ids(ID_FILES[args.split]):
            raise SystemExit(f"{ID_FILES[args.split].name} differs from the {len(ids)} ids of the listing")
        print("\n".join(map(str, ids)))  # noqa: T201  the printed ids are the interface
    else:
        out = readout(args.rows, args.preds_dir)
        print(format_report(out))  # noqa: T201  the printed read-out is the interface
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rnd(out), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
