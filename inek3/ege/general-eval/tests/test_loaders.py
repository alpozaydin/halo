"""Loader tests on real rows at the pinned revisions. The network tests need huggingface.co and are skipped unless
GENEVAL_NET=1. The vision sets are not downloaded whole: a few rows come from the HF datasets-server API (images as
URLs), which exercises the same row -> Item code.

    GENEVAL_NET=1 HF_HOME=/tmp/hf python -m pytest -q tests/test_loaders.py
"""

import hashlib
import json
import os
import subprocess
import urllib.parse

import pytest

from geneval.config import BENCHES
from geneval.data import ROW_TO_ITEM, Item, gpqa_item, load_bfcl, load_items, select_subset

net = pytest.mark.skipif(os.environ.get("GENEVAL_NET") != "1", reason="set GENEVAL_NET=1 for network tests")


@net
@pytest.mark.parametrize("name,n_expected", [("ifeval", 300), ("gsm8k", 400), ("math500", 250),
                                             ("mmlu_pro", 420), ("ifbench", 300), ("aime2026", 30)])
def test_text_loaders(name, n_expected):
    b = BENCHES[name]
    items = load_items(b, "quick")
    assert len(items) == n_expected
    again = load_items(b, "quick")
    assert [i.id for i in items] == [i.id for i in again], "subset must be deterministic"
    it = items[0]
    assert it.messages[0]["role"] == "user" and isinstance(it.messages[0]["content"], str)
    assert it.gold not in (None, "", [])
    if name == "mmlu_pro":
        cats = {i.meta["category"] for i in items}
        assert len(cats) == 14 and all(sum(i.meta["category"] == c for i in items) == 30 for c in cats)
        assert "Answer: X" in it.messages[0]["content"] and "J)" in "".join(i.messages[0]["content"] for i in items)
    if name in ("ifeval", "ifbench"):
        assert len(it.gold["instruction_id_list"]) == len(it.gold["kwargs"])
    if name in ("gsm8k", "math500", "aime2026"):
        assert "\\boxed{}" in it.messages[0]["content"]


@net
def test_quick_is_subset_of_full():
    for name in ("gsm8k", "mmlu_pro"):
        b = BENCHES[name]
        q = [i.id for i in load_items(b, "quick")]
        f = [i.id for i in load_items(b, "full")]
        assert set(q) <= set(f)


@net
def test_bfcl_loader():
    b = BENCHES["bfcl"]
    items = load_bfcl(b, "quick")
    assert len(items) == 400
    cats = {}
    for it in items:
        cats[it.meta["category"]] = cats.get(it.meta["category"], 0) + 1
        # a few live_irrelevance rows offer no function at all; the right behaviour there is still no call
        assert it.tools or it.meta["category"] == "live_irrelevance"
        assert all("." not in t["function"]["name"] for t in it.tools)
        assert all(t["function"]["parameters"]["type"] == "object" for t in it.tools)
    assert set(cats.values()) == {50} and len(cats) == 8
    rel = [i for i in items if i.gold["relevant"]]
    assert all(i.gold["ground_truth"] for i in rel)


def _server_rows(dataset, config, split, n=3):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": 0, "length": n})
    out = subprocess.run(["curl", "-s", f"https://datasets-server.huggingface.co/rows?{q}"], capture_output=True)
    rows = [r["row"] for r in json.loads(out.stdout)["rows"]]
    assert len(rows) == n
    return rows


@net
@pytest.mark.parametrize("name", ["mmmu_pro", "chartqa", "docvqa", "global_mmlu_tr"])
def test_vision_and_tr_rows(name):
    b = BENCHES[name]
    rows = _server_rows(b.hf_id, b.config or "default", b.split)
    items = [ROW_TO_ITEM[name](r, i) for i, r in enumerate(rows)]
    for it in items:
        content = it.messages[0]["content"]
        if name == "global_mmlu_tr":
            assert "Cevap: X" in content and it.gold in "ABCD"
            continue
        imgs = [p for p in content if p["type"] == "image_url"]
        texts = [p for p in content if p["type"] == "text"]
        assert imgs and imgs[0]["image_url"]["url"].startswith("http") and len(texts) == 1
        if name == "mmmu_pro":
            assert it.gold in "ABCDEFGHIJ" and it.meta["n_images"] == len(imgs) and it.meta["n_options"] >= 4
        else:
            assert isinstance(it.gold, list) and it.gold[0]


def test_gpqa_row_shape_offline():
    """GPQA is gated (no login here); check the shuffle on a synthetic row with the real column names."""
    row = {"Record ID": "rec1", "Question": "Q?", "Correct Answer": "right", "Incorrect Answer 1": "w1",
           "Incorrect Answer 2": "w2", "Incorrect Answer 3": "w3", "High-level domain": "Physics"}
    a, b = gpqa_item(row, 0), gpqa_item(row, 0)
    assert a.gold == b.gold and f"{a.gold}) right" in a.messages[0]["content"]


def test_select_subset_strata():
    items = [Item("x", str(i), [], None, meta={"c": "small" if i < 3 else "big"}) for i in range(100)]
    sub = select_subset(items, 20, stratum=lambda it: it.meta["c"])
    assert len(sub) == 20 and sum(it.meta["c"] == "small" for it in sub) == 3


slow = pytest.mark.skipif(os.environ.get("GENEVAL_NET_SLOW") != "1",
                          reason="streams rows of a 0.7-1 GB optional set; set GENEVAL_NET_SLOW=1")


@net
@pytest.mark.parametrize("name,n_quick,n_full", [("mmlu", 285, 1140), ("chartqa", 300, 1000), ("mmmu_val", 300, 847)])
def test_r2_parquet_loaders(name, n_quick, n_full):
    """r2: pinned parquet read with pyarrow (no Arrow cache copy); images keep their stored bytes."""
    import base64

    import pyarrow.parquet as pq

    from geneval.data import _parquet_files

    b = BENCHES[name]
    q, f = load_items(b, "quick"), load_items(b, "full")
    assert len(q) == n_quick and len(f) == n_full and {i.id for i in q} <= {i.id for i in f}
    assert [i.id for i in q] == [i.id for i in load_items(b, "quick")]
    if name == "mmlu":
        subj = {}
        for i in f:
            subj[i.meta["subject"]] = subj.get(i.meta["subject"], 0) + 1
        assert len(subj) == 57 and set(subj.values()) == {20}
        return
    it = q[0]
    url = next(p for p in it.messages[0]["content"] if p["type"] == "image_url")["image_url"]["url"]
    raw = base64.b64decode(url.split(",", 1)[1])
    stored = set()
    for path in _parquet_files(b):
        t = pq.read_table(path)
        col = "image" if "image" in t.column_names else "image_1"
        for v in t.column(col).to_pylist():
            if v and v.get("bytes"):
                stored.add(hashlib.sha256(v["bytes"]).hexdigest())
    assert hashlib.sha256(raw).hexdigest() in stored  # sent exactly as stored, no re-encoding
    if name == "mmmu_val":
        assert all(i.gold in "ABCDEFGHI" and i.meta["n_images"] >= 1 for i in f)


@net
@slow
@pytest.mark.parametrize("name", ["chartqa", "docvqa", "mmmu_pro"])
def test_image_bytes_path(name):
    """The production image path: Image columns cast to decode=False, original bytes sent as a data URL.
    Streams a few rows instead of downloading the whole split."""
    import base64

    import datasets

    b = BENCHES[name]
    ds = datasets.load_dataset(b.hf_id, b.config, split=b.split, revision=b.revision, streaming=True)
    for col, feat in ds.features.items():
        if isinstance(feat, datasets.Image):
            ds = ds.cast_column(col, datasets.Image(decode=False))
    rows = list(ds.take(2))
    for i, row in enumerate(rows):
        it = ROW_TO_ITEM[name](row, i)
        imgs = [p for p in it.messages[0]["content"] if p["type"] == "image_url"]
        assert imgs
        url = imgs[0]["image_url"]["url"]
        assert url.startswith("data:image/"), url[:40]
        raw = base64.b64decode(url.split(",", 1)[1])
        first_col = next(c for c in row if c.startswith("image") and row[c])
        assert raw == row[first_col]["bytes"]  # sent exactly as stored, no re-encoding
