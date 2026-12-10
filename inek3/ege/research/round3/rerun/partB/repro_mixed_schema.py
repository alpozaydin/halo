"""CPU repro: does Halo's corpus concatenation (halo/data/sources/corpus.py at work@524a49a6) keep `images` when an
ECG image dataset is mixed with a text-only replay dataset?

Runs Halo's real corpus.py, column_retyping.py and render_columns.py on CPU without torch: `halo/__init__.py` (which
imports torch + transformers) is bypassed by registering `halo` as a bare namespace package over the snapshot folder;
the few torch-only helpers corpus.py imports (`is_global_main_process`, `info_logger`, VLM detection) are stubbed.
Only the concatenation logic is exercised: no tokenizer, no collator, no model.

    PYTHONPATH= <venv with datasets 5.x + pillow>/bin/python -I repro_mixed_schema.py <snapshot dir>
"""
import logging
import sys
import types
from pathlib import Path

SNAP = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SNAP))


def _pkg(name, path=None):
    m = types.ModuleType(name)
    if path is not None:
        m.__path__ = [str(path)]
    sys.modules[name] = m
    return m


# Bare packages so real submodules load without running halo/__init__.py (torch, transformers).
for name in ("halo", "halo.data", "halo.data.sources", "halo.data.pipeline", "halo.runtime"):
    _pkg(name, SNAP / name.replace(".", "/"))
# Stubs for the torch-bound helpers corpus.py imports at module level.
log = _pkg("halo.log")
log.info_logger = lambda n: logging.getLogger(n)
log.warn_once = lambda logger, msg, *a, **k: logging.getLogger("halo").warning(msg)
# map_cache_key.py imports transformers.ProcessorMixin only for isinstance checks on tokenizers; none occur here.
tf = types.ModuleType("transformers")
tf.ProcessorMixin = type("ProcessorMixin", (), {})
tf.PreTrainedTokenizerBase = type("PreTrainedTokenizerBase", (), {})  # datasets._dill probes it when transformers is imported
sys.modules["transformers"] = tf
import importlib.metadata as _md  # noqa: E402

_real_version = _md.version
_md.version = lambda name: "0.0-stub" if name in ("transformers", "trl") else _real_version(name)  # cache-key text only
ranks = _pkg("halo.runtime.ranks")
ranks.is_global_main_process = lambda: True
vd = _pkg("halo.data.vlm_detection")
vd.VLM_IMAGE_COLUMNS = ("images", "image", "pixel_values")  # = halo/data/vlm_detection.py:24,27
vd.VLM_RAW_IMAGE_COLUMNS = ("images", "image")
# coordinated_map/filter (halo/data/pipeline/coordinated_map.py) wrap datasets' map/filter with cross-rank barriers and
# cache keys (they import trl); on one process they reduce to the plain call.
cm = _pkg("halo.data.pipeline.coordinated_map")


def _cmap(ds, fn, *, desc=None, num_proc=None, cache_key_extras=None, **kw):
    return ds.map(fn, desc=desc, num_proc=num_proc, **kw)


def _cfilter(ds, fn, *, desc=None, num_proc=None, cache_key_extras=None, **kw):
    return ds.filter(fn, desc=desc, num_proc=num_proc, **kw)


cm.coordinated_map, cm.coordinated_filter = _cmap, _cfilter
cons = _pkg("halo.runtime.consensus")
from contextlib import nullcontext  # noqa: E402
cons.barrier_on_exit = lambda *a, **k: nullcontext()

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

try:
    from halo.data.sources import corpus  # real file
except Exception as e:  # noqa: BLE001
    print(f"IMPORT FAILED: {e!r}")
    raise

import json  # noqa: E402

from datasets import Dataset, DatasetDict, Sequence, Value  # noqa: E402
from datasets import Image as HFImage  # noqa: E402
from PIL import Image  # noqa: E402

png = Image.new("RGB", (8, 8), "white")
ecg_conv = json.dumps([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read this ECG."}]},
                       {"role": "assistant", "content": "SR: yes"}])
txt_conv = json.dumps([{"role": "user", "content": "What is 2+2?"},
                       {"role": "assistant", "content": "4", "reasoning_content": "2 plus 2 is 4."}])
TOOLS = json.dumps([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])


def dd(rows, cast_images=True):
    ds = Dataset.from_list(rows)
    if cast_images and "images" in ds.column_names:
        ds = ds.cast_column("images", Sequence(HFImage()))
    return DatasetDict({"train": ds, "test": ds})


def run(label, entries, template_columns):
    paths = [f"entry{i}" for i in range(len(entries))]
    loaded = [(e, False) for e in entries]
    try:
        out = corpus.build_corpus(paths, loaded, [1.0] * len(entries), 0, conversation_field="prompt",
                                  conversation_declared=True, conversation_knob="conversation_field",
                                  template_columns=template_columns)
        tr = out["train"]
        imgs = [len(r["images"]) for r in tr] if "images" in tr.column_names else None
        print(f"[{label}] columns={tr.column_names} images_per_row={imgs} "
              f"images_feature={tr.features.get('images')}")
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] RAISED {type(e).__name__}: {str(e)[:300]}")


TC = {"tools_field": "tools", "reasoning_effort_field": "reasoning_effort"}
ecg = [{"prompt": ecg_conv, "images": [png], "reasoning_effort": "low", "tools": None}]
txt = [{"prompt": txt_conv, "reasoning_effort": "high", "tools": TOOLS}]

# A: two entries, the replay entry has no images column (what a text-only replay file looks like today).
run("A two entries, replay lacks images", [dd(ecg), dd(txt)], TC)
# B: two entries, replay carries images=[] but typed by inference (empty lists -> List(null)).
run("B two entries, replay images=[] untyped", [dd(ecg), dd([{**txt[0], "images": []}], cast_images=False)], TC)
# C: two entries, replay images=[] cast to Sequence(Image).
run("C two entries, replay images=[] as Sequence(Image)", [dd(ecg), dd([{**txt[0], "images": []}])], TC)
# D: ONE entry, mixed rows, images Sequence(Image) with [img] / [] (the single-schema recipe).
run("D one dataset, mixed rows", [dd(ecg + [{**txt[0], "images": []}])], TC)
# E: two entries, tools typed differently (JSON string vs list of dicts).
txt_list_tools = [{"prompt": txt_conv, "images": [], "reasoning_effort": "high",
                   "tools": [{"type": "function", "function": {"name": "f"}}]}]
run("E two entries, tools str vs list", [dd(ecg), dd(txt_list_tools)], TC)
# F: two entries, ECG rows lack a tools column entirely (pinned by _pin_declared_columns?).
run("F two entries, ECG lacks tools", [dd([{k: v for k, v in ecg[0].items() if k != 'tools'}]),
                                       dd([{**txt[0], "images": []}])], TC)
# G: tools as a JSON string in one entry and a list of dicts in the other.
run("G two entries, tools JSON str vs list of dicts",
    [dd([{**ecg[0], "tools": TOOLS}]), dd(txt_list_tools)], TC)
# H: today's pilot format: image path inside the JSON conversation, no images column anywhere.
ecg_path_conv = json.dumps([{"role": "user", "content": [{"type": "image", "image": "/mnt/halo/ecg/x.jpg"},
                                                         {"type": "text", "text": "Read this ECG."}]},
                            {"role": "assistant", "content": "SR: yes"}])
run("H path-in-conversation ECG + text replay (pilot format)",
    [dd([{"prompt": ecg_path_conv, "reasoning_effort": "low"}]), dd(txt)], TC)
# I: reasoning_effort null on the replay entry (default effort = template default "high").
run("I reasoning_effort null on replay", [dd(ecg), dd([{**txt[0], "images": [], "reasoning_effort": None}])], TC)
# J/K: the proposed exporter (patches/B4-single-schema-export.patch, inek3/ecg/export_hf.py), when its folder is given.
if len(sys.argv) > 2:
    import tempfile

    sys.path.insert(0, sys.argv[2])
    from inek3.ecg import export_hf

    tmp = Path(tempfile.mkdtemp())
    img = tmp / "1.jpg"
    png.save(img, "JPEG")
    ecg_rows = [{"prompt": json.dumps([{"role": "user", "content": [{"type": "image", "image": str(img)},
                                                                     {"type": "text", "text": "Read."}]},
                                       {"role": "assistant", "content": "SR: yes"}]),
                 "reasoning_effort": "low", "ecg_id": 1, "patient_id": 1, "fold": 1, "variant": "clean"}]
    rep_rows = [{"prompt": txt_conv, "reasoning_effort": "high", "tools": TOOLS, "source": "tool"}]
    mixed = export_hf.build(ecg_rows, rep_rows)
    run("J export_hf, one mixed dataset", [DatasetDict({"train": mixed, "test": mixed})], TC)
    e_only, r_only = export_hf.build(ecg_rows, []), export_hf.build([], rep_rows)
    run("K export_hf, ECG-only + replay-only entries",
        [DatasetDict({"train": e_only, "test": e_only}), DatasetDict({"train": r_only, "test": r_only})], TC)
