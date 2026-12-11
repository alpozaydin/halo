"""export_hf: the run's two JSONL files as two Hub configs, with the same rows, order, held-out split and pixels."""

from __future__ import annotations

import json

import pytest
from datasets import Image, load_dataset
from PIL import Image as PILImage

from inek3.ecg import export_hf

TOOLS = json.dumps([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}])
QUESTION = "Read this 12-lead ECG. Heart rate: 60 bpm? Ünicode stays as it is."


def _picture(path, color, mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new(mode, (32, 24), color).save(path, "JPEG")
    return path


def _ecg_row(ecg_id, image, variant="clean", **extra):
    content = [{"type": "text", "text": QUESTION}]
    if image is not None:
        content.insert(0, {"type": "image", "image": str(image)})
    conversation = [{"role": "user", "content": content}, {"role": "assistant", "content": f"SR: yes\n\\boxed{{{ecg_id}}}"}]
    row = {"prompt": json.dumps(conversation), "reasoning_effort": "low", "ecg_id": ecg_id, "patient_id": ecg_id + 100,
           "fold": 1, "variant": variant, "copy": 0, "superclasses": ["NORM"], "rhythms": ["SR"], "rhythms_ptbxl": [],
           "rhythm_labels": "rate", "heart_rate": 60.0, "age": 50.0, "sex": 1, "device": "x", "noisy": False,
           "pacemaker": False, "rhythms_rate": ["SR"]}
    row.update(extra)
    return row


def _replay_row(i, tools=None):
    conversation = [{"role": "user", "content": f"{i}+{i}? ünïcode"},
                    {"role": "assistant", "content": str(2 * i), "reasoning_content": "add"}]
    return {"prompt": json.dumps(conversation, ensure_ascii=False), "reasoning_effort": "high", "tools": tools,
            "source": "gsm8k", "source_id": f"r{i}", "replay_model": "base", "prompt_tokens": 9,
            "completion_tokens": 3, "reasoning_tokens": 1}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.fixture
def corpus(tmp_path):
    """Seven ECG rows (one without a picture, with nulls as an abstain row has) and five replay rows."""
    root = tmp_path / "volume" / "images"
    ecg = [_ecg_row(i, _picture(root / "clean" / f"{i}.jpg", (i * 30, 10, 200 - i * 20))) for i in range(1, 7)]
    ecg.insert(3, _ecg_row(-9, None, variant="abstain-no_image", heart_rate=None, age=None, sex=None,
                           superclasses=[], rhythms=[], rhythms_rate=None))
    replay = [_replay_row(i, TOOLS if i == 2 else None) for i in range(1, 6)]
    return {"root": root, "ecg_rows": ecg, "replay_rows": replay,
            "ecg": _write_jsonl(tmp_path / "ecg.jsonl", ecg), "replay": _write_jsonl(tmp_path / "replay.jsonl", replay)}


def _export(corpus, tmp_path, **kwargs):
    out = tmp_path / "export"
    manifest = export_hf.export(corpus["ecg"], corpus["replay"], out, source_prefix=str(corpus["root"]),
                                ecg_rows_per_shard=3, replay_rows_per_shard=2, **kwargs)
    return out, manifest


def test_layout_and_manifest(corpus, tmp_path):
    out, manifest = _export(corpus, tmp_path)
    assert sorted(p.name for p in (out / "ecg").iterdir()) == [f"train-0000{i}-of-00003.parquet" for i in range(3)]
    assert sorted(p.name for p in (out / "replay").iterdir()) == [f"train-0000{i}-of-00003.parquet" for i in range(3)]
    assert manifest["ecg"]["rows"] == 7 and manifest["ecg"]["rows_with_one_image"] == 6
    assert manifest["ecg"]["rows_without_image"] == 1 and manifest["ecg"]["image_formats"] == {"JPEG": 6}
    assert manifest["ecg"]["image_sizes"] == {"32x24": 6}
    assert manifest["replay"]["rows"] == 5 and manifest["replay"]["rows_with_tools"] == 1
    assert [s["rows"] for s in manifest["ecg"]["shards"]] == [3, 3, 1]
    assert manifest["ecg"]["source_sha256"] == export_hf.sha256_file(corpus["ecg"])
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert "config_name: ecg" in (out / "README.md").read_text()


def test_rows_order_and_pixels(corpus, tmp_path):
    out, _ = _export(corpus, tmp_path)
    ecg = load_dataset(str(out), "ecg", split="train")
    replay = load_dataset(str(out), "replay", split="train")
    assert [r["ecg_id"] for r in ecg] == [r["ecg_id"] for r in corpus["ecg_rows"]]
    assert [r["source_id"] for r in replay] == [r["source_id"] for r in corpus["replay_rows"]]

    stored = ecg.cast_column("images", export_hf.ecg_features()["images"].__class__(Image(decode=False)))
    for row, source in zip(stored, corpus["ecg_rows"], strict=True):
        before, after = json.loads(source["prompt"]), json.loads(row["prompt"])
        paths = [p["image"] for p in before[0]["content"] if p["type"] == "image"]
        # Only the image part changed: its path is gone and the placeholder is left.
        for part in before[0]["content"]:
            part.pop("image", None)
        assert after == before
        assert len(row["images"]) == len(paths)
        for image, path in zip(row["images"], paths, strict=True):
            with open(path, "rb") as f:
                data = f.read()
            assert image["bytes"] == data and image["path"] is None  # the file as it is, not a re-encode
            assert row["image_sha256"] == export_hf.sha256_bytes(data)
            assert row["image_file"] == path[len(str(corpus["root"])) + 1:]
        for key in ("reasoning_effort", "patient_id", "variant", "superclasses", "heart_rate", "sex", "rhythms_rate"):
            assert row[key] == source[key]
    assert ecg[0]["images"][0].size == (32, 24) and ecg[0]["images"][0].mode == "RGB"

    for row, source in zip(replay, corpus["replay_rows"], strict=True):
        assert row["images"] == []
        assert {k: row[k] for k in source} == source  # the prompt text and every other field as they were


def test_both_configs_type_the_shared_columns_alike(corpus, tmp_path):
    out, _ = _export(corpus, tmp_path)
    ecg = load_dataset(str(out), "ecg", split="train")
    replay = load_dataset(str(out), "replay", split="train")
    # Halo keeps a column only when str(feature) is equal on every entry (corpus.py, _find_common_columns).
    for column in ("prompt", "images", "reasoning_effort"):
        assert str(ecg.features[column]) == str(replay.features[column])
    assert isinstance(ecg.features["images"].feature, Image) and isinstance(replay.features["images"].feature, Image)
    assert str(replay.features["tools"]) == "Value('string')" and "tools" not in ecg.column_names


def test_same_held_out_rows_as_the_jsonl_files(corpus, tmp_path):
    """Halo cuts ``test_size`` from each entry with seed 42: the configs and the files must lose the same rows."""
    out, _ = _export(corpus, tmp_path)
    for config, path, key in (("ecg", corpus["ecg"], "ecg_id"), ("replay", corpus["replay"], "source_id")):
        from_file = load_dataset("json", data_files=str(path))["train"].train_test_split(0.3, seed=42)
        from_hub = load_dataset(str(out), config)["train"].train_test_split(0.3, seed=42)
        for split in ("train", "test"):
            assert from_hub[split][key] == from_file[split][key]
        assert len(from_file["test"]) >= 2


def test_refusals(corpus, tmp_path):
    out, _ = _export(corpus, tmp_path)
    with pytest.raises(FileExistsError, match="not empty"):
        export_hf.export(corpus["ecg"], corpus["replay"], out, source_prefix=str(corpus["root"]))

    gray = _picture(corpus["root"] / "clean" / "gray.jpg", 128, mode="L")
    with pytest.raises(ValueError, match="mode L"):
        export_hf.ecg_record(_ecg_row(50, gray))

    with pytest.raises(ValueError, match="not under"):
        export_hf.ecg_record(corpus["ecg_rows"][0], source_prefix="/elsewhere")

    extra = _write_jsonl(tmp_path / "extra.jsonl", [_ecg_row(1, None, new_field=1)])
    with pytest.raises(ValueError, match="new_field"):
        export_hf.export(extra, corpus["replay"], tmp_path / "other")

    with pytest.raises(ValueError, match="JSON text or null"):
        export_hf.replay_record({**_replay_row(1), "tools": [{"type": "function"}]})

    spaced = dict(corpus["ecg_rows"][0])
    spaced["prompt"] = json.dumps(json.loads(spaced["prompt"]), indent=2)
    with pytest.raises(ValueError, match="round-trip"):
        export_hf.ecg_record(spaced)


def test_image_root_reads_the_files_from_another_place(corpus, tmp_path):
    moved = tmp_path / "moved"
    corpus["root"].rename(moved)
    record = export_hf.ecg_record(corpus["ecg_rows"][0], source_prefix=str(corpus["root"]), image_root=moved)
    assert record["image_file"] == "clean/1.jpg" and len(record["images"][0]["bytes"]) > 100


def test_push_needs_a_token_and_a_finished_export(corpus, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        export_hf.push(tmp_path, "org/name")
    monkeypatch.setenv("HF_TOKEN", "not-a-token")
    with pytest.raises(FileNotFoundError, match="not a finished export"):
        export_hf.push(tmp_path, "org/name")
