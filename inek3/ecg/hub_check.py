"""Does Halo train the same rows from the Hub form of a dataset as from the JSONL files it was exported from?

    python -m inek3.ecg.hub_check --files /mnt/halo/ecg/full/train-la-meas.jsonl /mnt/halo/replay/replay-full/train-mix.jsonl \
        --hub <org>/<name>:ecg <org>/<name>:replay --test-size 0.01

Runs inside the Halo image, on CPU. Both forms go through Halo's own code:

1. ``halo.data.sources.loading.load_datasets`` with the recipe's ``test_size``, conversation column and template
   columns: the per-entry held-out split, the column intersection and the concatenation.
2. ``halo.data.pipeline.vlm_rows.build_vlm_row_processor``, the function the training map applies to every row, with
   ``images_field`` unset for the files and set for the Hub form. The Hub form's image column is read as stored,
   as ``coordinated_map`` reads it.

The two outputs of step 2 are compared row by row, in order, on both splits: the history, the stored picture
bytes, the tools and the reasoning level. ``--hub`` also takes Parquet globs (``<export>/ecg/train-*.parquet``), which
Halo reads with the same builder, so an export can be checked before it is uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time

IMAGES = "images"
_STATE: dict = {}


def _load(paths: list[str], test_size: float, conversation_field: str, tools_field: str, effort_field: str):
    from halo.data.sources.loading import load_datasets

    return load_datasets(
        paths, test_size, None, conversation_field=conversation_field, seed=42,
        template_columns={"tools_field": tools_field, "reasoning_effort_field": effort_field},
    )


def _as_stored(split):
    """The split with its image column read as ``{"bytes", "path"}``, as Halo's map reads it."""
    from datasets import Features

    from halo.data.pipeline.coordinated_map import _undecoded_image_feature

    stored = Features({name: _undecoded_image_feature(feature) for name, feature in split.features.items()})
    for name, feature in stored.items():
        if str(feature) != str(split.features[name]):
            split = split.cast_column(name, feature)  # the same Arrow storage: nothing is rewritten
    return split


def _canonical(output: dict) -> tuple[str, list[str]]:
    """A row processor's output as comparable text and the hashes of its pictures' stored bytes."""
    pictures = []
    for image in output[IMAGES]:
        data = image["bytes"]
        if data is None:  # a file kept by reference: compare what the collator would read
            with open(image["path"], "rb") as f:
                data = f.read()
        pictures.append(hashlib.sha256(data).hexdigest())
    text = json.dumps({k: output[k] for k in ("history", "tools_json", "reasoning_effort")}, sort_keys=True,
                      ensure_ascii=False, default=str)
    return text, pictures


def _compare_range(job: tuple[str, int, int]) -> dict:
    split, start, stop = job
    files, hub = _STATE["files"][split], _STATE["hub"][split]
    from_files, from_hub = _STATE["process_files"], _STATE["process_hub"]
    digest_files, digest_hub = hashlib.sha256(), hashlib.sha256()
    result = {"split": split, "start": start, "rows": 0, "pictures": 0, "text_differs": [], "pixels_differ": []}
    for index in range(start, stop):
        text_a, pictures_a = _canonical(from_files(files[index]))
        text_b, pictures_b = _canonical(from_hub(hub[index]))
        digest_files.update((text_a + "|" + ",".join(pictures_a) + "\n").encode())
        digest_hub.update((text_b + "|" + ",".join(pictures_b) + "\n").encode())
        result["rows"] += 1
        result["pictures"] += len(pictures_a)
        if text_a != text_b and len(result["text_differs"]) < 3:
            result["text_differs"].append({"index": index, "files": text_a[:400], "hub": text_b[:400]})
        if pictures_a != pictures_b and len(result["pixels_differ"]) < 3:
            result["pixels_differ"].append({"index": index, "files": pictures_a, "hub": pictures_b})
    result["digest_files"], result["digest_hub"] = digest_files.hexdigest(), digest_hub.hexdigest()
    return result


def check(files: list[str], hub: list[str], test_size: float, workers: int = 8, limit: int = 0,
          conversation_field: str = "prompt", tools_field: str = "tools", effort_field: str = "reasoning_effort") -> dict:
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor

    started = time.monotonic()
    loaded_files = _load(files, test_size, conversation_field, tools_field, effort_field)
    loaded_hub = _load(hub, test_size, conversation_field, tools_field, effort_field)
    report: dict = {"files": files, "hub": hub, "test_size": test_size, "splits": {}}
    for split in ("train", "test"):
        a, b = loaded_files[split], loaded_hub[split]
        report["splits"][split] = {"rows_files": len(a), "rows_hub": len(b), "columns_files": a.column_names,
                                   "columns_hub": b.column_names}
        if len(a) != len(b):
            raise SystemExit(f"{split}: {len(a)} rows from the files, {len(b)} from the Hub form")
        if IMAGES not in b.column_names:
            raise SystemExit(f"{split}: the Hub form lost its '{IMAGES}' column in Halo's column intersection")
    _STATE["files"] = dict(loaded_files)
    _STATE["hub"] = {name: _as_stored(split) for name, split in loaded_hub.items()}
    _STATE["process_files"] = build_vlm_row_processor(conversation_field, tools_field=tools_field,
                                                     reasoning_effort_field=effort_field)
    _STATE["process_hub"] = build_vlm_row_processor(conversation_field, tools_field=tools_field,
                                                   reasoning_effort_field=effort_field, images_field=IMAGES)
    jobs = []
    for split in ("train", "test"):
        n = len(loaded_files[split]) if not limit else min(limit, len(loaded_files[split]))
        step = max(1, min(200, -(-n // (workers * 4))))
        jobs += [(split, start, min(n, start + step)) for start in range(0, n, step)]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        results = pool.map(_compare_range, jobs, chunksize=1)
    ok = True
    for split in ("train", "test"):
        parts = sorted((r for r in results if r["split"] == split), key=lambda r: r["start"])
        digest_files, digest_hub = hashlib.sha256(), hashlib.sha256()
        for part in parts:
            digest_files.update(part["digest_files"].encode())
            digest_hub.update(part["digest_hub"].encode())
        text_differs = [d for part in parts for d in part["text_differs"]]
        pixels_differ = [d for part in parts for d in part["pixels_differ"]]
        entry = report["splits"][split]
        entry.update({
            "rows_compared": sum(p["rows"] for p in parts), "pictures_compared": sum(p["pictures"] for p in parts),
            "digest_files": digest_files.hexdigest(), "digest_hub": digest_hub.hexdigest(),
            "rows_whose_text_differs_examples": text_differs[:3], "rows_whose_pictures_differ_examples": pixels_differ[:3],
            "same": digest_files.hexdigest() == digest_hub.hexdigest(),
        })
        ok = ok and entry["same"]
    report["same"] = ok
    report["seconds"] = round(time.monotonic() - started, 1)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True, help="the dataset entries the run trained on, in order")
    ap.add_argument("--hub", nargs="+", required=True, help="the Hub form's entries, in the same order")
    ap.add_argument("--test-size", type=float, required=True, help="the recipe's test_size")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="compare only the first N rows of each split (0: all)")
    ap.add_argument("--out", default="", help="also write the report here as JSON")
    a = ap.parse_args(argv)
    report = check(a.files, a.hub, a.test_size, a.workers, a.limit)
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
    for split, entry in report["splits"].items():
        print(f"[hub_check] {split}: {entry['rows_compared']} rows and {entry['pictures_compared']} pictures compared; "
              f"{'the same' if entry['same'] else 'DIFFERENT'} (digest {entry['digest_hub'][:16]})")
    print(f"[hub_check] {'PASS' if report['same'] else 'FAIL'} in {report['seconds']} s")
    if not report["same"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
