"""Build the demo's stored answers from the answers our fold-10 test run already recorded. No GPU.

The fold-10 test run (A3.1, card exp/ecg-final/results/2026-12-11-a31-fold10-c1640.md in the team repo) asked base
Glimmer and checkpoint-1640 the eval's own request, seed 0, for every clean fold-10 page and every control image. The
demo's request is the same request (tests/test_eval_request.py). So the stored answer for a gallery item is the line
that run wrote for the same image, read with the demo's own parsers (report.parse_answer, the stored P(yes) from
predict.resolve_statement_probs, ecg_demo_core.parse_measurements and abstain_line).

Inputs, all from the Modal Volume halo-runs:
  --preds   eval/fold10/{base,ecg}/seed0/preds.jsonl and controls-preds.jsonl (four files, in one folder, named
            base-seed0.jsonl, ecg-seed0.jsonl, base-controls-seed0.jsonl, ecg-controls-seed0.jsonl)
  --images  the model inputs, ecg/final/images/test/full/<clean|controls>/<name>.jpg, saved as <clean|controls>-<name>.jpg

Writes gallery/display, gallery/thumb, gallery/recorded.json (what each item is, with the sha256 of the image the
model read) and contract/stored_outputs.json (what the page loads).

    python tools/build_recorded_gallery.py --preds <dir> --images <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

DEMO = Path(__file__).resolve().parents[1]
REPO = DEMO.parents[2]
sys.path[:0] = [str(DEMO / "backend"), str(REPO)]

import ecg_demo_core as core  # noqa: E402
from inek3.ecg.report import STATEMENTS, parse_answer  # noqa: E402

DISPLAY = (1008, 784)  # as tools/build_gallery.py
THUMB = (336, 261)
REF_SOURCE = ("PTB-XL 1.0.3 statements, sinus rhythms set by heart rate where 12SL agrees (the eval rate labels), "
              "heart rate PTB-XL+ 1.0.1 12SL")
STORED = {
    "generated_at": "11 Dec 2026 in our fold-10 test run (seed 0)",
    "adapter": "checkpoint-1640",
    "gpu": "one B200",
    "source": "team repo exp/ecg-final/results/2026-12-11-a31-fold10-c1640.md",
}

SELECT_SEED = 20261212
# Six kinds of record, as in the earlier gallery. Each is drawn at random (SELECT_SEED) from the 1,000 scored fold-10
# records by its labels only, before any answer is read. Rhythm labels are the eval's (rhythms_rate).
STRATA = [
    ("norm", "Normal ECG, sinus rhythm", lambda s, r: s == {"NORM"} and r == {"SR"}),
    ("afib", "Atrial fibrillation", lambda s, r: "AFIB" in r),
    ("multi", "Several diagnostic classes", lambda s, r: {"CD", "MI"} <= s),
    ("tachy", "Sinus tachycardia", lambda s, r: "STACH" in r),
    ("brady", "Sinus bradycardia", lambda s, r: "SBRAD" in r),
    ("mi", "Myocardial infarction", lambda s, r: s == {"MI"} and r == {"SR"}),
]
CONTROLS = [
    ("hard-20893", "Shrunk and blurred page", "hard", "controls-c0086-destroyed.jpg", ("ctl-destroyed", "image", "20893")),
    ("blank", "Plain page, no ECG", "blank", "controls-c0002-blank.jpg", ("abstain-blank", "image", "-2")),
]


def lst(v) -> list:
    return v if isinstance(v, list) else json.loads(str(v).replace("'", '"'))


def select(rows_path: Path, scored: set) -> list:
    """(id, title, kind, image, key, row) for the six drawn records. Labels only, no answers."""
    import random
    rows = [json.loads(line) for line in rows_path.open()]
    rows = [r for r in rows if r["variant"] == "clean" and str(r["ecg_id"]) in scored and not r.get("pacemaker")]
    rows.sort(key=lambda r: int(r["ecg_id"]))
    rng = random.Random(SELECT_SEED)
    taken, out = set(), []
    for name, title, test in STRATA:
        pool = [r for r in rows if test(set(lst(r["superclasses"])), set(lst(r["rhythms_rate"] or [])))
                and str(r["ecg_id"]) not in taken]
        r = rng.choice(pool)
        eid = str(r["ecg_id"])
        taken.add(eid)
        out.append((f"{name}-{eid}", title, "clean", f"clean-{eid}.jpg", ("clean", "image", eid), r))
    return out


def load(path: Path) -> dict:
    out = {}
    for line in path.open():
        r = json.loads(line)
        out[(r["variant"], r["condition"], str(r["ecg_id"]))] = r
    return out


def model_read(key: str, row: dict) -> dict:
    """ecg_demo_core.model_read for a stored line: the same parsers, with P(yes) as predict stored it."""
    text = row["content"]
    parsed = parse_answer(text)
    probs = row.get("statement_probs") or {}
    return {
        "served_name": core.MODELS[key],
        "latency_ms": None,  # not recorded per request by the eval
        "finish_reason": row["finish_reason"],
        "truncated": row["finish_reason"] == "length",
        "complete": parsed.complete,
        "abstained": parsed.abstained,
        "abstain_line": core.abstain_line(text) if parsed.abstained else None,
        "statements": {n: {"answer": parsed.statements[n],
                           "p_yes": None if probs.get(n) is None else round(probs[n], 4)} for n in STATEMENTS},
        "heart_rate": parsed.heart_rate,
        "measurements": core.parse_measurements(text, parsed.heart_rate),
        "boxed": None if parsed.boxed is None else [c for c in STATEMENTS if c in parsed.boxed],
        "content": text,
        "reasoning": row.get("reasoning"),
        "usage": row.get("usage"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--rows", required=True, type=Path, help="ecg/final/test.jsonl (labels of the fold-10 rows)")
    ap.add_argument("--select-only", action="store_true", help="print the drawn ecg_ids and stop")
    a = ap.parse_args()

    preds = {}
    for m in ("base", "ecg"):
        preds[m] = {**load(a.preds / f"{m}-seed0.jsonl"), **load(a.preds / f"{m}-controls-seed0.jsonl")}
    scored = {k[2] for k in preds["ecg"] if k[0] == "clean" and k[1] == "image"}
    picked = select(a.rows, scored)
    if a.select_only:
        print(" ".join(p[4][2] for p in picked))
        return
    items = picked + [(*c, None) for c in CONTROLS]
    cfg = core.DemoConfig(with_heart_rate=True, with_measurements=True, adapter_id="HUmutI/inek3-ecg-glimmer-lora")

    gallery, recorded = [], []
    for item_id, title, kind, image, key, row in items:
        src = a.images / image
        raw = src.read_bytes()
        img = Image.open(src).convert("RGB")
        if img.size != (2016, 1568):
            raise SystemExit(f"{image}: {img.size}, expected the eval's 2016x1568")
        stem = item_id
        disp, thumb = DEMO / "gallery" / "display" / f"{stem}.jpg", DEMO / "gallery" / "thumb" / f"{stem}.jpg"
        disp.parent.mkdir(parents=True, exist_ok=True)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        img.resize(DISPLAY, Image.Resampling.LANCZOS).save(disp, "JPEG", quality=85, optimize=True, progressive=True)
        img.resize(THUMB, Image.Resampling.LANCZOS).save(thumb, "JPEG", quality=80, optimize=True)
        reads = {}
        for m in ("base", "ecg"):
            ans = preds[m].get(key)
            if ans is None:
                raise SystemExit(f"{item_id}: no {m} answer for {key}")
            if ans.get("seed") not in (0, "0"):
                raise SystemExit(f"{item_id}: {m} answer is not seed 0")
            reads[m] = model_read(m, ans)
        reference = None
        if row is not None:
            reference = {"rhythms": lst(row["rhythms_rate"] or []),
                         "superclasses": [c for c in STATEMENTS if c in lst(row["superclasses"])],
                         "heart_rate": None if row.get("heart_rate") is None else round(float(row["heart_rate"])),
                         "source": REF_SOURCE, "measurements": None,
                         "ecg_id": int(row["ecg_id"]), "variant": "clean"}
        sha = hashlib.sha256(raw).hexdigest()
        ecg_id = key[2] if not key[2].startswith("-") else None
        gallery.append({
            "id": item_id, "title": title, "kind": kind, "ecg_id": ecg_id,
            "display": f"gallery/display/{stem}.jpg", "thumb": f"gallery/thumb/{stem}.jpg", "sha256": sha,
            "response": core.response(reads, cfg, mock=False, stored=STORED, reference=reference),
        })
        recorded.append({"id": item_id, "model_input": f"halo-runs:ecg/final/images/test/full/{image.replace('-', '/', 1)}",
                         "sha256": sha, "select_seed": SELECT_SEED if row is not None else None, "answers": {"variant": key[0], "condition": key[1], "ecg_id": key[2],
                                                    "seed": 0, "run": "eval/fold10/{base,ecg}/seed0"}})

    note = ("Real answers. Each one is the answer our fold-10 test run recorded for this exact image (seed 0, the "
            "eval's request), read with the demo's parsers. Not picked for being right: see the result card.")
    out = DEMO / "contract" / "stored_outputs.json"
    out.write_text(json.dumps({"note": note, "gallery": gallery}, indent=1, ensure_ascii=False) + "\n")
    (DEMO / "gallery" / "recorded.json").write_text(json.dumps({"stored": STORED, "items": recorded}, indent=1) + "\n")
    for g in gallery:
        e, b = g["response"]["models"]["ecg"], g["response"]["models"]["base"]
        print(f"{g['id']:20s} ecg abst={e['abstained']} hr={e['heart_rate']} box={e['boxed']} | "
              f"base abst={b['abstained']} hr={b['heart_rate']} box={b['boxed']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
