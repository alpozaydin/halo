"""The training rows of a run as one Hugging Face dataset with two configs, so a retrain needs no local file.

    python -m inek3.ecg.export_hf export --ecg /mnt/halo/ecg/full/train-la-meas.jsonl \
        --replay /mnt/halo/replay/replay-full/train-mix.jsonl --out /mnt/halo/hub-export/full-la-meas
    python -m inek3.ecg.export_hf push --folder /mnt/halo/hub-export/full-la-meas --repo <org>/<name>   # HF_TOKEN

A run trained on two JSONL files (``dataset: [ecg.jsonl, replay.jsonl]``) whose ECG rows name their picture by a
path inside the conversation. The export writes the same rows, in the same order, as Parquet:

    <out>/ecg/train-NNNNN-of-NNNNN.parquet      config "ecg": every ECG row; the picture's bytes are in ``images``
    <out>/replay/train-NNNNN-of-NNNNN.parquet   config "replay": every replay row; ``images`` is the empty list
    <out>/README.md                             the two configs for ``load_dataset(repo, "ecg" | "replay")``
    <out>/manifest.json                         row counts, file hashes, picture modes and sizes

The recipe then reads ``dataset: [<repo>:ecg, <repo>:replay]`` with ``images_field: images``.

Why this shape:

- **Two entries, as in the run.** Halo cuts ``test_size`` from each ``dataset`` entry on its own, with a fixed seed
  (``halo/data/sources/loading.py``, ``_load_dataset_from_path`` and ``split_train_test``). The held-out rows depend
  on an entry's row count and order only, so two configs holding the files' rows in the files' order give the same
  train and eval rows as the two files. One mixed config would cut another split.
- **``images`` on both configs, with one type.** Halo keeps a column only when every entry carries it with one
  feature type (``halo/data/sources/corpus.py``, ``_find_common_columns``). ``images`` on the ECG config alone would
  be dropped and the retrain would read text.
- **The picture's file bytes are stored as they are**, never decoded and saved again. Halo reads an image column as
  stored (``halo/data/pipeline/coordinated_map.py``, ``_undecoded_image_feature``) and decodes those bytes as it
  decodes the file a path names (``halo/data/vlm_render.py``, ``_decode_stored``). A path is also converted to RGB
  when its file is not RGB and a column value is not, so the export refuses a picture that is not RGB.
- **Nothing else in a row changes.** The image part ``{"type": "image", "image": "<path>"}`` becomes the placeholder
  ``{"type": "image"}``, which the ``images`` column fills in order (``halo/data/pipeline/vlm_rows.py``). The
  conversation is written back with the JSON settings that reproduce the row's own text, and a row whose text
  does not round-trip is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

IMAGES = "images"
SPLIT = "train"
ECG, REPLAY = "ecg", "replay"
# About 1.5 MB a picture at 2016x1568: 256 rows keep a shard under 500 MB and a row group near 100 MB.
ECG_ROWS_PER_SHARD = 256
ECG_ROWS_PER_GROUP = 64
REPLAY_ROWS_PER_SHARD = 10_000

README = """---
configs:
- config_name: {ecg}
  data_files:
  - split: {split}
    path: {ecg}/{split}-*.parquet
- config_name: {replay}
  data_files:
  - split: {split}
    path: {replay}/{split}-*.parquet
---

# Training rows

Two configs, read together as two entries of one Halo `dataset:` list, in this order:

- `{ecg}`: {n_ecg} rows. A conversation in `prompt` (JSON text) with one image placeholder, the picture's file
  bytes in `{images}`, and the record's metadata. {n_no_image} rows carry no picture.
- `{replay}`: {n_replay} text rows. `{images}` is the empty list on every row.

The rows and their order are those of the files the run trained on; `manifest.json` has their hashes.
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """Every non-empty line, in file order."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _dump_like(text: str, value: Any) -> str:
    """``value`` as JSON with the settings that wrote ``text``; raises when no setting reproduces ``text``."""
    parsed = json.loads(text)
    for kwargs in ({"ensure_ascii": False}, {"ensure_ascii": True}, {"ensure_ascii": False, "separators": (",", ":")},
                   {"ensure_ascii": True, "separators": (",", ":")}):
        if json.dumps(parsed, **kwargs) == text:
            return json.dumps(value, **kwargs)
    raise ValueError("the conversation's JSON text does not round-trip with json.dumps; the export would change it")


def _image_info(data: bytes) -> tuple[str, str, tuple[int, int]]:
    """``(format, mode, size)`` from the file's header; the pixels are not decoded."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        return image.format or "", image.mode, image.size


def ecg_record(row: dict, source_prefix: str = "", image_root: Path | None = None) -> dict:
    """An ECG row with its picture moved from a path in the conversation to ``images``.

    ``source_prefix`` is the folder the row's paths start with; ``image_root`` replaces it when the files are read
    from another place. ``image_file`` keeps the path below the prefix and ``image_sha256`` the file's hash."""
    if not isinstance(row["prompt"], str):
        raise ValueError(f"ECG row {row.get('ecg_id')}: 'prompt' must be JSON text, as the JSONL rows hold it")
    conversation = json.loads(row["prompt"])
    images, files, hashes = [], [], []
    for message in conversation:
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part.get("type") != "image":
                continue
            if set(part) != {"type", "image"} or not isinstance(part["image"], str):
                raise ValueError(f"ECG row {row.get('ecg_id')}: an image part must be a type and one path, got {sorted(part)}")
            path = part["image"]
            if source_prefix and not path.startswith(source_prefix):
                raise ValueError(f"ECG row {row.get('ecg_id')}: {path} is not under {source_prefix}")
            relative = path[len(source_prefix):].lstrip("/") if source_prefix else path
            data = (Path(image_root) / relative if image_root is not None else Path(path)).read_bytes()
            image_format, mode, _size = _image_info(data)
            if mode != "RGB":
                raise ValueError(
                    f"ECG row {row.get('ecg_id')}: {path} is {image_format} in mode {mode}. Halo converts a file a "
                    f"path names to RGB and reads a column value as stored, so only RGB files train the same pixels."
                )
            images.append({"bytes": data, "path": None})
            files.append(relative)
            hashes.append(sha256_bytes(data))
            del part["image"]
    if len(images) > 1:
        raise ValueError(f"ECG row {row.get('ecg_id')}: {len(images)} pictures in one row; the layout holds one")
    out = dict(row)
    out["prompt"] = _dump_like(row["prompt"], conversation)
    out[IMAGES] = images
    out["image_file"] = files[0] if files else None
    out["image_sha256"] = hashes[0] if hashes else None
    return out


def replay_record(row: dict) -> dict:
    """A replay row with the empty ``images`` list; every other field as it is."""
    if not isinstance(row["prompt"], str):
        raise ValueError(f"replay row {row.get('source_id')}: 'prompt' must be JSON text")
    tools = row.get("tools")
    if tools is not None and not isinstance(tools, str):
        raise ValueError(f"replay row {row.get('source_id')}: 'tools' must be JSON text or null, got {type(tools).__name__}")
    conversation = json.loads(row["prompt"])
    if any(isinstance(m.get("content"), list) and any(p.get("type") == "image" for p in m["content"]) for m in conversation):
        raise ValueError(f"replay row {row.get('source_id')}: an image part in a replay row")
    return {**row, IMAGES: []}


def ecg_features():
    from datasets import Features, Image, List, Value

    text = List(Value("string"))
    return Features({
        "prompt": Value("string"), IMAGES: List(Image()), "reasoning_effort": Value("string"),
        "ecg_id": Value("int64"), "patient_id": Value("int64"), "fold": Value("int64"), "variant": Value("string"),
        "copy": Value("int64"), "superclasses": text, "rhythms": text, "rhythms_ptbxl": text,
        "rhythm_labels": Value("string"), "heart_rate": Value("float64"), "age": Value("float64"),
        "sex": Value("int64"), "device": Value("string"), "noisy": Value("bool"), "pacemaker": Value("bool"),
        "rhythms_rate": text, "image_file": Value("string"), "image_sha256": Value("string"),
    })


def replay_features():
    from datasets import Features, Image, List, Value

    return Features({
        "prompt": Value("string"), IMAGES: List(Image()), "reasoning_effort": Value("string"),
        "tools": Value("string"), "source": Value("string"), "source_id": Value("string"),
        "replay_model": Value("string"), "prompt_tokens": Value("int64"), "completion_tokens": Value("int64"),
        "reasoning_tokens": Value("int64"),
    })


def _reject_unknown_fields(rows: Iterable[dict], features, what: str) -> None:
    """A field the schema does not name would be dropped without a word; a row lacking one is filled with null."""
    extra = Counter(key for row in rows for key in row if key not in features)
    if extra:
        raise ValueError(f"{what} rows carry fields the export's schema does not name: {dict(extra)}")


def _chunks(rows: list[dict], size: int) -> Iterator[list[dict]]:
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def write_config(records: Iterable[dict], n_rows: int, features, folder: Path, rows_per_shard: int,
                 rows_per_group: int) -> list[dict]:
    """``records`` as ``<folder>/train-NNNNN-of-NNNNN.parquet`` in order; one manifest entry per shard."""
    from datasets import Dataset

    folder.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, -(-n_rows // rows_per_shard))
    shards, batch, index = [], [], 0

    def flush() -> None:
        nonlocal batch, index
        path = folder / f"{SPLIT}-{index:05d}-of-{n_shards:05d}.parquet"
        table = Dataset.from_list([{key: row.get(key) for key in features} for row in batch], features=features)
        table.to_parquet(str(path), batch_size=rows_per_group)
        shards.append({"file": f"{folder.name}/{path.name}", "rows": len(batch), "bytes": path.stat().st_size,
                       "sha256": sha256_file(path)})
        batch, index = [], index + 1

    for record in records:
        batch.append(record)
        if len(batch) == rows_per_shard:
            flush()
    if batch or not shards:
        flush()
    if index != n_shards or sum(s["rows"] for s in shards) != n_rows:
        raise RuntimeError(f"{folder.name}: wrote {index} shards and {sum(s['rows'] for s in shards)} rows, "
                           f"expected {n_shards} and {n_rows}")
    return shards


def export(ecg_path: Path, replay_path: Path, out: Path, source_prefix: str = "", image_root: Path | None = None,
           workers: int = 8, ecg_rows_per_shard: int = ECG_ROWS_PER_SHARD,
           replay_rows_per_shard: int = REPLAY_ROWS_PER_SHARD) -> dict:
    """Write both configs, the README and the manifest under ``out``; returns the manifest."""
    from concurrent.futures import ThreadPoolExecutor

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; an export never writes over another one")
    ecg_rows, replay_rows = read_jsonl(ecg_path), read_jsonl(replay_path)
    _reject_unknown_fields(ecg_rows, ecg_features(), "ECG")
    _reject_unknown_fields(replay_rows, replay_features(), "replay")
    out.mkdir(parents=True, exist_ok=True)

    stats = {"formats": Counter(), "sizes": Counter(), "no_image": 0, "image_bytes": 0}
    row_digest = hashlib.sha256()

    def records() -> Iterator[dict]:
        # Files are read in parallel one shard ahead; rows leave in file order.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for chunk in _chunks(ecg_rows, ecg_rows_per_shard):
                for record in pool.map(lambda row: ecg_record(row, source_prefix, image_root), chunk):
                    if record[IMAGES]:
                        data = record[IMAGES][0]["bytes"]
                        image_format, _mode, size = _image_info(data)
                        stats["formats"][image_format] += 1
                        stats["sizes"][f"{size[0]}x{size[1]}"] += 1
                        stats["image_bytes"] += len(data)
                    else:
                        stats["no_image"] += 1
                    row_digest.update((record["image_sha256"] or "-").encode() + b"\n")
                    yield record

    ecg_shards = write_config(records(), len(ecg_rows), ecg_features(), out / ECG, ecg_rows_per_shard,
                              ECG_ROWS_PER_GROUP)
    replay_shards = write_config((replay_record(row) for row in replay_rows), len(replay_rows), replay_features(),
                                 out / REPLAY, replay_rows_per_shard, 1_000)
    manifest = {
        "layout": "two configs, read as dataset: [<repo>:ecg, <repo>:replay] with images_field: images",
        ECG: {
            "source": str(ecg_path), "source_sha256": sha256_file(ecg_path), "rows": len(ecg_rows),
            "rows_with_one_image": len(ecg_rows) - stats["no_image"], "rows_without_image": stats["no_image"],
            "image_formats": dict(stats["formats"]), "image_mode": "RGB", "image_sizes": dict(stats["sizes"]),
            "image_bytes": stats["image_bytes"],
            "image_sha256_list_sha256": row_digest.hexdigest(), "variants": dict(Counter(r.get("variant") for r in ecg_rows)),
            "shards": ecg_shards,
        },
        REPLAY: {
            "source": str(replay_path), "source_sha256": sha256_file(replay_path), "rows": len(replay_rows),
            "rows_with_tools": sum(1 for r in replay_rows if r.get("tools") is not None),
            "sources": dict(Counter(r.get("source") for r in replay_rows)), "shards": replay_shards,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    (out / "README.md").write_text(README.format(
        ecg=ECG, replay=REPLAY, split=SPLIT, images=IMAGES, n_ecg=len(ecg_rows), n_replay=len(replay_rows),
        n_no_image=stats["no_image"]))
    return manifest


def push(folder: Path, repo: str, private: bool = True, workers: int = 8) -> str:
    """Upload ``folder`` to the dataset repo ``repo``, creating it (private unless told otherwise). The token is read
    from ``HF_TOKEN``. Refuses a repo that already holds data files: a published id is never written twice."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set")
    for name in ("README.md", "manifest.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder / name} is missing: {folder} is not a finished export")
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    held = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
    local = sorted(str(p.relative_to(folder)) for p in folder.rglob("*.parquet"))
    if held and sorted(held) != local and not set(held) < set(local):
        raise RuntimeError(f"{repo} already holds other data files ({held[:3]}...); refusing to write over them")
    api.upload_large_folder(repo_id=repo, folder_path=str(folder), repo_type="dataset", num_workers=workers,
                            ignore_patterns=[".cache/**"])
    info = api.dataset_info(repo)
    return f"{repo}@{info.sha}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="write the two configs, the README and the manifest")
    ex.add_argument("--ecg", type=Path, required=True, help="the ECG rows the run trained on (JSONL)")
    ex.add_argument("--replay", type=Path, required=True, help="the replay rows the run trained on (JSONL)")
    ex.add_argument("--out", type=Path, required=True, help="an empty folder")
    ex.add_argument("--source-prefix", default="", help="the folder every image path in the rows starts with")
    ex.add_argument("--image-root", type=Path, default=None, help="read the files from here instead of the prefix")
    ex.add_argument("--workers", type=int, default=8)
    pu = sub.add_parser("push", help="upload an export to a dataset repo (HF_TOKEN)")
    pu.add_argument("--folder", type=Path, required=True)
    pu.add_argument("--repo", required=True, help="<org>/<name>")
    pu.add_argument("--public", action="store_true", help="create the repo public; the default is private")
    pu.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.command == "export":
        manifest = export(a.ecg, a.replay, a.out, a.source_prefix, a.image_root, a.workers)
        e, r = manifest[ECG], manifest[REPLAY]
        print(f"wrote {a.out}: {ECG} {e['rows']} rows in {len(e['shards'])} shards "
              f"({e['rows_with_one_image']} with a picture, {e['image_bytes'] / 1e9:.2f} GB of pictures); "
              f"{REPLAY} {r['rows']} rows in {len(r['shards'])} shards")
    else:
        print(f"uploaded {a.folder} to {push(a.folder, a.repo, private=not a.public, workers=a.workers)}")


if __name__ == "__main__":
    main()
