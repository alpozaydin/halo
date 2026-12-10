"""Fresh ECG eval items for the jury: a new seeded draw of held-out PTB-XL records, rendered and written exactly as
``build_dataset`` writes training and eval rows, so ``predict.py`` and ``evaluate.py`` score them unchanged.

Everything that decides what a row looks like is imported from ``build_dataset``, ``report``, ``labels`` and
``render``; this module only fetches inputs, checks them and writes a manifest. Usage (from the repo root):

    python -m inek3.ecg.fresh --seed 4242 --n 300 --out /tmp/ecg-fresh
    python -m inek3.ecg.predict --rows /tmp/ecg-fresh/items.jsonl --out /tmp/ecg-fresh/preds.jsonl --base-url ... --model ...
    python -m inek3.ecg.evaluate --rows /tmp/ecg-fresh/items.jsonl --preds /tmp/ecg-fresh/preds.jsonl --variant clean --out ...

Inputs come from public, pinned sources and are SHA-256 checked: PTB-XL 1.0.3 metadata and the drawn records from
PhysioNet (or ``--ptbxl`` for a local copy), the ecg-image-kit files at one commit from GitHub (or ``--kit``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inek3.ecg import render
from inek3.ecg.build_dataset import _ecg_id, _read_ecg_ids, build_jobs, build_row, select_records
from inek3.ecg.kit_files import KIT_COMMIT, KIT_FILES
from inek3.ecg.fold10_split import load_split
from inek3.ecg.labels import (
    RHYTHMS,
    SPLIT_FOLDS,
    SUPERCLASSES,
    load_12sl_statements,
    load_heart_rates,
    load_measurements,
    load_records,
    rate_consistent_rhythms,
)
from inek3.ecg.report import MEASUREMENT_PROMPT, build_question

logger = logging.getLogger(__name__)

VERSION = "fresh-0.2"
PTBXL_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
PTBXL_PLUS_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/"
PTBXL_PLUS_LABELS_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/labels/"
SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "fold10-v1.json"
KIT_URL = f"https://raw.githubusercontent.com/alphanumericslab/ecg-image-kit/{KIT_COMMIT}/codes/ecg-image-generator/"
PINNED = {  # file -> SHA-256, checked against PhysioNet's SHA256SUMS.txt on 8 Dec 2026
    "SHA256SUMS.txt": "b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d",
    "ptbxl_database.csv": "7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b",
    "scp_statements.csv": "ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f",
    "12sl_features.csv": "cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29",
    # PTB-XL+ 1.0.1 labels/12sl_statements.csv (its SHA256SUMS.txt, checked 9 Dec 2026): the rate-consistent rhythm
    # labels (rhythms_rate) that training uses and evaluate --truth-rhythms rhythms_rate reads.
    "12sl_statements.csv": "1199e5cf848d13b065cec716033b816cacce6f32631d34833a72d8d53ad60199",
}
# Seeds the team's own builds use; a fresh draw must not repeat them (build_dataset's default is 0).
TEAM_SEEDS = frozenset({0})
FETCH_WORKERS = 16
ATTEMPTS = 6

# Secondary slice only: the primary fresh items use the training prompt unchanged (report.build_question). These
# rewordings keep the answer protocol that report.parse_answer reads, so the same scorer applies.
PARAPHRASES = (
    "Look at the 12-lead ECG in the image. For every statement listed below, reply yes or no on its own line, written "
    "'<NAME>: yes' or '<NAME>: no', keeping the listed order. {rate}Finish with the diagnostic superclasses that are "
    "present, in the listed order, inside \\boxed{{...}}.\n",
    "Here is an ECG printout. Go through the statements below in order and mark each one, one line per statement, "
    "as '<NAME>: yes' or '<NAME>: no'. {rate}Close with \\boxed{{...}} holding the diagnostic superclasses you find, "
    "in the order they are listed.\n",
    "Interpret the 12-lead ECG shown. Keep the order of the list below and answer every item on a separate line as "
    "'<NAME>: yes' or '<NAME>: no'. {rate}End with the superclasses that apply, listed in order, in \\boxed{{...}}.\n",
)
PARAPHRASE_RATE = "After that, state the heart rate as 'Heart rate: <n> bpm'. "


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha256: str | None) -> Path:
    """Download ``url`` to ``dest`` unless a copy with the right hash is there; retry, follow redirects, check."""
    if dest.exists() and (sha256 is None or sha256_file(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for attempt in range(ATTEMPTS):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "inek3-fresh-items"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
                raise ValueError(f"SHA-256 mismatch for {url}")
            part = dest.with_suffix(dest.suffix + ".part")
            part.write_bytes(data)
            part.rename(dest)
            return dest
        except Exception as exc:  # network errors and 5xx: PhysioNet answers 502 now and then
            error = exc
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"could not fetch {url} after {ATTEMPTS} attempts: {error}")


def ensure_metadata(ptbxl: Path) -> dict[str, str]:
    """PTB-XL metadata fetched into ``ptbxl`` (a folder of our cache); returns the record checksums."""
    for name in ("SHA256SUMS.txt", "ptbxl_database.csv", "scp_statements.csv"):
        fetch(PTBXL_URL + name, ptbxl / name, PINNED[name])
    sums = {}
    for line in (ptbxl / "SHA256SUMS.txt").read_text().splitlines():
        digest, _, name = line.partition(" ")
        sums[name.strip()] = digest
    return sums


def check_local_metadata(ptbxl: Path, pinned: dict[str, str] = PINNED) -> None:
    """Verify a user-supplied PTB-XL folder (e.g. Alp's ``ptb-xl-1.0.3/``, possibly a read-only mount) without
    writing to it: the two metadata files must exist and match the pinned SHA-256."""
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        path = ptbxl / name
        if not path.is_file():
            raise FileNotFoundError(f"--ptbxl {ptbxl} has no {name}")
        if sha256_file(path) != pinned[name]:
            raise ValueError(f"{path} is not PTB-XL 1.0.3's {name} (SHA-256 differs from the pinned value)")


def resolve_heart_rate_table(path: Path | None, cache: Path, pinned: dict[str, str] = PINNED) -> Path:
    """The PTB-XL+ 12SL table: ``path`` if given (checked, never written), else fetched into the cache."""
    if path is not None:
        if sha256_file(path) != pinned["12sl_features.csv"]:
            raise ValueError(f"{path} is not PTB-XL+ 1.0.1's 12sl_features.csv (SHA-256 differs from the pinned value)")
        return path
    return fetch(PTBXL_PLUS_URL + "12sl_features.csv", cache / "ptb-xl-plus" / "12sl_features.csv",
                 pinned["12sl_features.csv"])


def resolve_statements_table(path: Path | None, cache: Path, pinned: dict[str, str] = PINNED) -> Path:
    """The PTB-XL+ 12SL statements: ``path`` if given (checked, never written), else fetched into the cache."""
    if path is not None:
        if sha256_file(path) != pinned["12sl_statements.csv"]:
            raise ValueError(f"{path} is not PTB-XL+ 1.0.1's 12sl_statements.csv "
                             "(SHA-256 differs from the pinned value)")
        return path
    return fetch(PTBXL_PLUS_LABELS_URL + "12sl_statements.csv", cache / "ptb-xl-plus" / "12sl_statements.csv",
                 pinned["12sl_statements.csv"])


def ensure_records(ptbxl: Path, record_paths: list[str], sums: dict[str, str], workers: int) -> None:
    """Fetch the .hea/.dat of each drawn record from PhysioNet in parallel, each checked against SHA256SUMS.txt."""
    files = [f"{rec}.{ext}" for rec in record_paths for ext in ("hea", "dat")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda name: fetch(PTBXL_URL + name, ptbxl / name, sums[name]), files))


def ensure_kit(kit: Path) -> Path:
    """The ecg-image-kit files the renderer reads, at the pinned commit, laid out as a checkout."""
    gen = kit / "codes" / "ecg-image-generator"
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda item: fetch(KIT_URL + item[0], gen / item[0], item[1]), KIT_FILES))
    return kit


def check_kit(kit: Path) -> list[str]:
    """Paths of the pinned kit files that are missing or differ in ``kit`` (a user-supplied checkout)."""
    gen = kit / "codes" / "ecg-image-generator"
    return [rel for rel, digest in KIT_FILES if not (gen / rel).exists() or sha256_file(gen / rel) != digest]


def dhash(path: Path, size: int = 16) -> str:
    """Difference hash (``size``**2 bits) of the image, for near-duplicate checks across renders."""
    from PIL import Image

    img = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())
    bits = [px[r * (size + 1) + c] > px[r * (size + 1) + c + 1] for r in range(size) for c in range(size)]
    return f"{int(''.join('1' if b else '0' for b in bits), 2):0{size * size // 4}x}"


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def overlap_report(rows: list[dict], train_paths: list[Path]) -> dict:
    """What a training-vs-fresh overlap check finds: shared records and patients, identical prompts and answers."""
    train_ids, train_patients, train_questions, train_answers = set(), set(), Counter(), Counter()
    for path in train_paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            train_ids.add(row["ecg_id"])
            train_patients.add(row["patient_id"])
            conv = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]
            train_questions[conv[0]["content"][1]["text"]] += 1
            train_answers[conv[1]["content"]] += 1
    fresh_q = [json.loads(r["prompt"])[0]["content"][1]["text"] for r in rows]
    fresh_a = [json.loads(r["prompt"])[1]["content"] for r in rows]
    train_grams = set().union(*(ngrams(q) for q in train_questions)) if train_questions else set()
    return {
        "train_files": [str(p) for p in train_paths],
        "train_rows": sum(train_answers.values()),
        "shared_ecg_ids": sorted({r["ecg_id"] for r in rows} & train_ids),
        "shared_patients": len({r["patient_id"] for r in rows} & train_patients),
        "question_identical_to_a_training_question": sum(q in train_questions for q in fresh_q),
        "question_8gram_share_max": max((len(ngrams(q) & train_grams) / max(len(ngrams(q)), 1) for q in fresh_q), default=0.0),
        "answer_identical_to_a_training_answer": sum(a in train_answers for a in fresh_a),
        "note": "The primary slice reuses the training prompt on purpose and answers come from a closed label set, so "
        "identical question and answer text is expected; freshness is the record, the patient and the render.",
    }


def package_versions() -> dict[str, str | None]:
    out = {}
    for name in ("numpy", "pillow", "opencv-python-headless", "opencv-python", "matplotlib", "scipy", "imgaug",
                 "scikit-image", "wfdb", "pandas"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def resolve_question(with_heart_rate: bool, variant: str, index: int, with_measurements: bool = False) -> str:
    """The question of a fresh row: the training question (``train``) or a paraphrase of it. With measurement lines
    (answer format (b)) the heart rate is one of the measurements, so the paraphrase asks for them first."""
    base = build_question(with_heart_rate, with_measurements=with_measurements)
    if variant == "train":
        return base
    statements = base.split("\n", 1)[1]
    rate = PARAPHRASE_RATE if with_heart_rate and not with_measurements else ""
    text = PARAPHRASES[index % len(PARAPHRASES)].format(rate=rate)
    if with_measurements:
        first, rest = text.split(". ", 1)
        text = f"{first}. {MEASUREMENT_PROMPT}{rest}"
    return text + statements


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True, help="draws the records and every render; not a team seed")
    ap.add_argument("--n", type=int, required=True, help="number of records (rows = n x variants)")
    ap.add_argument("--out", type=Path, required=True, help="output folder, outside the repo")
    ap.add_argument("--split", choices=("test", "val"), default="test", help="test = fold 10 (default), val = fold 9")
    ap.add_argument("--variants", default="clean,photo", help="comma list; every record is rendered in each")
    ap.add_argument("--photo-share", type=float, help="instead one image per record, photo with this chance")
    ap.add_argument("--size", choices=sorted(render.IMAGE_SIZES), default="full")
    ap.add_argument("--heart-rate-column", default="HR_Ventr_Global",
                    help="12SL column for the heart-rate line, as training has it (default HR_Ventr_Global)")
    ap.add_argument("--no-heart-rate", action="store_true",
                    help="leave out the heart-rate line and the rate-consistent labels (training never did)")
    ap.add_argument("--measurement-lines", action=argparse.BooleanOptionalAction, default=False,
                    help="ask for and answer with the measurement lines first (heart rate, P waves, QRS duration, QRS "
                    "axis from the 12SL table), as build_dataset --measurement-lines does; must match the format the "
                    "adapter was trained on (fresh.sh sets it, --no-measurement-lines turns it off)")
    ap.add_argument("--twelve-sl", type=Path, help="local PTB-XL+ 12sl_statements.csv (read only, SHA-256 checked); "
                    "otherwise fetched. Gives every row rhythms_rate, the label set training uses")
    ap.add_argument("--pool", choices=("fold", "fresh"), default="fold",
                    help="fold: any record of the split (default, excludes nothing); fresh: only the fresh half of "
                    "the frozen fold-10 split (splits/fold10-v1.json), never a patient of the final eval")
    ap.add_argument("--exclude-ecg-ids", type=Path, action="append", default=[],
                    help="drop these ECGs (JSONL with ecg_id or one id per line), e.g. the frozen eval rows; repeatable")
    ap.add_argument("--train-rows", type=Path, action="append", default=[],
                    help="training JSONL from build_dataset; the overlap check runs against it; repeatable")
    ap.add_argument("--prompt", choices=("train", "paraphrase"), default="train",
                    help="train = the exact training prompt (primary); paraphrase = robustness slice")
    ap.add_argument("--ptbxl", type=Path, help="local PTB-XL 1.0.3 folder holding every record that can be drawn; "
                    "read only, metadata SHA-256 checked; otherwise the draw is fetched into --cache")
    ap.add_argument("--heart-rates", type=Path, help="local PTB-XL+ 12sl_features.csv (read only, SHA-256 checked); "
                    "otherwise fetched into --cache when --heart-rate-column is set")
    ap.add_argument("--kit", type=Path, help="local ecg-image-kit checkout at the pinned commit; otherwise fetched")
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "inek3-fresh")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--allow-team-seed", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t0 = time.time()
    if args.seed in TEAM_SEEDS and not args.allow_team_seed:
        ap.error(f"seed {args.seed} is one the team's own builds use; pick another")
    variants = args.variants.split(",")
    if set(variants) - set(render.VARIANTS):
        ap.error(f"unknown variants; choose from {render.VARIANTS}")
    if "photo" in variants or args.photo_share:
        if "sorted-listdir" not in getattr(render, "RENDER_SEEDING", ()):
            ap.error("inek3/ecg/render.py lacks the seeding fix (patch 0001); photo renders would not be reproducible")
    out = args.out.resolve()
    if (out / "items.jsonl").exists():
        ap.error(f"{out}/items.jsonl exists; use a new --out")

    timings = {}
    if args.no_heart_rate:
        args.heart_rate_column = None
        if args.heart_rates is not None or args.twelve_sl is not None:
            ap.error("--no-heart-rate leaves no use for --heart-rates or --twelve-sl")
    if args.measurement_lines and args.heart_rate_column is None:
        ap.error("--measurement-lines reads the 12SL table and opens with the heart rate; drop --no-heart-rate")
    if args.pool == "fresh" and args.split != "test":
        ap.error("--pool fresh draws from fold 10 (--split test)")
    cache = args.cache.resolve()
    if args.ptbxl is None:
        ptbxl = cache / "ptb-xl-1.0.3"
        sums = ensure_metadata(ptbxl)
    else:  # never write into a user-supplied tree; its records must already be there (build_jobs checks)
        ptbxl = args.ptbxl.resolve()
        check_local_metadata(ptbxl)
        sums = None
    heart_rates = None
    if args.heart_rate_column:
        table = resolve_heart_rate_table(args.heart_rates and args.heart_rates.resolve(), cache)
        heart_rates = load_heart_rates(table, args.heart_rate_column)
    measurements = load_measurements(table) if args.measurement_lines else None
    records = load_records(ptbxl, heart_rates)
    rate = None
    if heart_rates is not None:
        statements = resolve_statements_table(args.twelve_sl and args.twelve_sl.resolve(), cache)
        twelve_sl = load_12sl_statements(statements)
        rate = {r.ecg_id: rate_consistent_rhythms(r, twelve_sl.get(r.ecg_id, frozenset())) for r in records}
    train_patients = {r.patient_id for r in records if r.fold in SPLIT_FOLDS["train"]}
    only = None
    frozen_patients: set[int] = set()
    if args.pool == "fresh":
        split = load_split(SPLIT_FILE)
        by_id_all = {r.ecg_id: r for r in records}
        # Only the final eval's patients are off limits. The excluded records (Dec 7 probe, demo) are left out by
        # record, as E0.3 sets it: 30 fresh-half patients also have an excluded record, which no model trained on.
        frozen_patients = {by_id_all[i].patient_id for i in split["frozen"]}
        only = out / "fresh_pool_ecg_ids.txt"
        out.mkdir(parents=True, exist_ok=True)
        only.write_text("".join(f"{i}\n" for i in sorted(split["fresh"])))
    if measurements is not None:  # as build_dataset: a record without all three 12SL measurements cannot be answered
        eligible = {r.ecg_id for r in records if r.ecg_id in measurements}
        if only is not None:
            eligible &= {int(x) for x in only.read_text().split()}
        out.mkdir(parents=True, exist_ok=True)
        only = out / "drawable_ecg_ids.txt"
        only.write_text("".join(f"{i}\n" for i in sorted(eligible)))
    exclude = None
    if args.exclude_ecg_ids:
        ids = set().union(*(_read_ecg_ids(p) for p in args.exclude_ecg_ids))
        exclude = out / "excluded_ecg_ids.txt"
        out.mkdir(parents=True, exist_ok=True)
        exclude.write_text("".join(f"{i}\n" for i in sorted(ids)))
    select_args = argparse.Namespace(split=args.split, only_ecg_ids=only, exclude_ecg_ids=exclude,
                                     heart_rates=args.heart_rate_column, limit=args.n, seed=args.seed)
    chosen = select_records(records, select_args)
    if len(chosen) < args.n:
        logger.warning(f"only {len(chosen)} records are eligible; writing that many")
    leaked = [r.ecg_id for r in chosen if r.patient_id in train_patients]
    if leaked:
        raise RuntimeError(f"{len(leaked)} drawn records share a patient with folds 1-8, e.g. {leaked[0]}")
    shared = [r.ecg_id for r in chosen if r.patient_id in frozen_patients]
    if shared:
        raise RuntimeError(f"{len(shared)} drawn records share a patient with the final eval, e.g. {shared[0]}")
    timings["metadata_and_draw_s"] = round(time.time() - t0, 1)

    t = time.time()
    if args.ptbxl is None:
        ensure_records(ptbxl, [r.record for r in chosen], sums, FETCH_WORKERS)
    timings["record_fetch_s"] = round(time.time() - t, 1)
    t = time.time()
    if args.kit is None:
        kit = ensure_kit(cache / f"ecg-image-kit-{KIT_COMMIT[:7]}")
        kit_check = "fetched and SHA-256 checked"
    else:
        kit = args.kit.resolve()
        bad = check_kit(kit)
        if bad:
            raise RuntimeError(f"--kit differs from commit {KIT_COMMIT[:7]} in {len(bad)} files, e.g. {bad[0]}")
        kit_check = "local checkout, SHA-256 checked"
    timings["kit_s"] = round(time.time() - t, 1)

    job_args = argparse.Namespace(out=out, split=args.split, seed=args.seed, photo_share=args.photo_share,
                                  variants=variants, ptbxl=ptbxl, size=args.size)
    jobs = build_jobs(chosen, job_args)
    by_id = {r.ecg_id: r for r in chosen}
    t = time.time()
    rows, image_hashes = [], {}
    for n, (job, path) in enumerate(zip(jobs, render.render_all(jobs, kit, args.workers), strict=True)):
        record = by_id[_ecg_id(job)]
        label_args = {} if rate is None else {"rate_rhythms": rate[record.ecg_id]}  # rhythms_rate, as eval rows carry
        if measurements is not None:
            label_args["measurements"] = measurements[record.ecg_id]
        row = build_row(record, job, heart_rates is not None, **label_args)
        if args.prompt != "train":
            conv = json.loads(row["prompt"])
            conv[0]["content"][1]["text"] = resolve_question(heart_rates is not None, args.prompt, n,
                                                              measurements is not None)
            row["prompt"] = json.dumps(conv)
        key = str(path.relative_to(out))
        # The image path is relative to --out, so the items file is the same bytes wherever it was written and
        # predict reads it under --image-root (default: the items' folder).
        conv = json.loads(row["prompt"])
        conv[0]["content"][0]["image"] = key
        row["prompt"] = json.dumps(conv)
        row["prompt_variant"] = args.prompt
        rows.append(row)
        image_hashes[key] = sha256_file(path)
        if (n + 1) % 100 == 0:
            logger.info(f"  {n + 1}/{len(jobs)} images")
    timings["render_s"] = round(time.time() - t, 1)

    items_path = out / "items.jsonl"
    with open(items_path.with_suffix(".part"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    items_path.with_suffix(".part").rename(items_path)
    (out / "images.sha256").write_text("".join(f"{h}  {k}\n" for k, h in sorted(image_hashes.items())))

    # Portable content hash: the rows with each absolute image path replaced by its path relative to --out, so two
    # runs in different folders or on different machines compare equal when they drew the same records, seeds, labels
    # and text, whatever the pixels. Pixel identity is images_sha256_list_sha256, kept separate on purpose.
    portable = hashlib.sha256()
    for row in rows:  # image paths are already relative to --out
        portable.update(json.dumps(row, sort_keys=True).encode())
    draw = hashlib.sha256(json.dumps([[j.record.name, j.variant, j.seed] for j in jobs]).encode()).hexdigest()

    hashes = [dhash(out / k) for k in sorted(image_hashes)]
    per_record = {r["ecg_id"]: r for r in rows}  # one count per record, whatever the variants or photo share
    present = Counter(c for r in per_record.values() for c in r["superclasses"] + r["rhythms"])
    manifest = {
        "generator": VERSION,
        "command": " ".join([Path(sys.executable).name, "-m", "inek3.ecg.fresh", *sys.argv[1:]]),
        "seed": args.seed,
        "split": args.split,
        "folds": sorted(SPLIT_FOLDS[args.split]),
        "n_records": len(chosen),
        "n_patients": len({r.patient_id for r in chosen}),
        "n_rows": len(rows),
        "variants": dict(Counter(r["variant"] for r in rows)),
        "prompt_variant": args.prompt,
        "training_prompt_sha256": hashlib.sha256(
            build_question(heart_rates is not None, with_measurements=measurements is not None).encode()).hexdigest(),
        "measurement_lines": measurements is not None,
        "with_heart_rate": heart_rates is not None,
        "heart_rate_column": args.heart_rate_column,
        "label_counts_per_record": {k: present.get(k, 0) for k in RHYTHMS + SUPERCLASSES},
        "draw_sha256": draw,
        "items_portable_sha256": portable.hexdigest(),
        "images_sha256_list_sha256": hashlib.sha256((out / "images.sha256").read_bytes()).hexdigest(),
        "excluded_ecg_ids": None if exclude is None else len(exclude.read_text().split()),
        "patients_shared_with_folds_1_8": 0,
        "pool": args.pool,
        "split_file_sha256": sha256_file(SPLIT_FILE) if args.pool == "fresh" else None,
        "patients_shared_with_final_eval": 0 if args.pool == "fresh" else None,
        "rhythms_rate": rate is not None,
        "overlap": overlap_report(rows, args.train_rows) if args.train_rows else None,
        "image_dhash16": dict(zip(sorted(image_hashes), hashes, strict=True)),
        "inputs": {
            "ptb-xl": "PTB-XL 1.0.3 (CC BY 4.0), " + ("--ptbxl local copy" if args.ptbxl else PTBXL_URL),
            "metadata_sha256": {k: v for k, v in PINNED.items()
                                if (k not in ("12sl_features.csv", "12sl_statements.csv") or heart_rates is not None)
                                and (k != "SHA256SUMS.txt" or args.ptbxl is None)},
            "heart_rate_table": None if heart_rates is None else ("--heart-rates local copy" if args.heart_rates
                                                                  else PTBXL_PLUS_URL + "12sl_features.csv"),
            "ecg-image-kit": f"{KIT_COMMIT} ({kit_check})",
            "render_seeding": list(getattr(render, "RENDER_SEEDING", ())),
        },
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "system": platform.system(), "packages": package_versions()},
        "timings": {**timings, "total_s": round(time.time() - t0, 1), "workers": args.workers},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info(f"wrote {len(rows)} rows from {len(chosen)} records to {items_path} in {manifest['timings']['total_s']} s")
    logger.info(f"items_portable_sha256 {manifest['items_portable_sha256']}")


if __name__ == "__main__":
    main()
