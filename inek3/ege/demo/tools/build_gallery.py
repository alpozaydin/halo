"""Build the demo gallery from real PTB-XL fold-10 renders, in the team's row format.

What it does (all seeded, all recorded in gallery/gallery.json):
1. Draws one record per stratum from the fold-10 records available locally, with a fixed seed (no hand-picking,
   EVAL-PLAN.md section 7). The local pool is a convenience subset (66 records downloaded by other agents), which the
   writeup must say if these images are shown there.
2. Renders them with the team's inek3/ecg/render.py (pass INEK3_ROOT pointing at r2-generator's patched copy, which
   seeds random + numpy + imgaug; Alp's unpatched file is not reproducible for the photo variant). Size "full"
   (2016x1568, render.py:26), seed = seed*1_000_000 + ecg_id as build_dataset.py:68.
3. Adds two cases the training data never shows: a "hard to read" image (a photo render degraded by this script:
   blur, dim light, partial crop; seeded) and the eval's own "blank" control (a white page, predict.py:52-55).
4. Writes Halo SFT rows with the team's build_row (build_dataset.py:79), so predict.py can read them unchanged,
   plus display-size and thumbnail copies for the page.

Run (venv with the ecg-image-kit deps, e.g. scratchpad/venv-eik):
  INEK3_ROOT=<patched checkout> python -I -B build_gallery.py --ptbxl <dir> --kit <ecg-image-kit> \
      --hr-csv <ptb-xl-plus 12sl_features.csv> --out ../gallery

The reference also carries the 12SL measurements the answer's format (b) lines state (P waves, QRS duration, QRS
axis; labels.load_measurements, rounded as report.measurement_lines rounds them). To add them to an existing
gallery.json without rendering again (R10, Dec 11):
  python -I -B build_gallery.py --add-measurements <12sl_features.csv> --out ../gallery
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("INEK3_ROOT", "/Users/egemert/Developer/halo-competition/team-repos/halo-private"))
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402

from inek3.ecg.build_dataset import build_row  # noqa: E402
from inek3.ecg.labels import load_heart_rates, load_measurements, load_records  # noqa: E402
from inek3.ecg.render import IMAGE_SIZES, JPEG_QUALITY, RenderJob, render_all  # noqa: E402

SELECT_SEED = 20261208
RENDER_SEED = 0  # build_dataset.py --seed default
HR_COLUMN = "HR_Ventr_Global"  # PTB-XL+ 12SL ventricular rate (EVAL-PLAN.md D11: HR MAE against the 12SL ventricular rate)
DISPLAY = (1008, 784)
THUMB = (336, 261)

# (id, title, variant, predicate). Order is the gallery order. Each predicate picks one record from the pool.
STRATA = [
    ("norm", "Normal ECG, sinus rhythm", "clean", lambda r: r.superclasses == {"NORM"} and r.rhythms == {"SR"}),
    ("afib", "Atrial fibrillation", "clean", lambda r: "AFIB" in r.rhythms),
    ("multi", "Several diagnostic classes", "clean", lambda r: len(r.superclasses) >= 2 and "NORM" not in r.superclasses),
    ("tachy", "Sinus tachycardia", "photo", lambda r: "STACH" in r.rhythms),
    ("brady", "Sinus bradycardia", "photo", lambda r: "SBRAD" in r.rhythms),
    ("mi", "Myocardial infarction", "photo", lambda r: "MI" in r.superclasses and r.rhythms == {"SR"}),
]
HARD_FROM = "mi"  # the degraded image starts from this stratum's photo render


def measurement_ref(m: dict[str, float] | None) -> dict | None:
    """The 12SL values of report.measurement_lines, rounded as it rounds them: P waves, QRS duration, QRS axis."""
    if m is None:
        return None
    return {"p_waves": "present" if m["p_found"] else "absent", "qrs_duration_ms": round(m["qrs_ms"]),
            "qrs_axis_deg": round(m["axis_deg"])}


SOURCE = "PTB-XL 1.0.3 statements; heart rate and measurements PTB-XL+ 1.0.1 12SL"


def add_measurements(csv: Path, out: Path) -> None:
    """Add reference measurements to every gallery item with a reference; nothing else changes."""
    meas = load_measurements(csv)
    path = out / "gallery.json"
    gallery = json.loads(path.read_text())
    for it in gallery["items"]:
        if it.get("reference") is not None:
            it["reference"]["measurements"] = measurement_ref(meas.get(it["ecg_id"]))
            it["reference"]["source"] = SOURCE
            print(it["id"], it["reference"]["heart_rate"], it["reference"]["measurements"])
    path.write_text(json.dumps(gallery, indent=1))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def degrade(src: Path, dest: Path, seed: int) -> dict:
    """A photo the model should not be trusted on: strong blur, dim light, a corner cropped away. Seeded."""
    rng = random.Random(seed)
    img = Image.open(src).convert("RGB")
    w, h = img.size
    blur = 5 + rng.random() * 2
    light = 0.42 + rng.random() * 0.08
    crop = (int(w * 0.18), int(h * 0.12), w, h)  # top-left 18% x 12% outside the frame
    img = img.crop(crop).resize((w, h), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.GaussianBlur(blur))
    img = ImageEnhance.Brightness(img).enhance(light)
    img = ImageEnhance.Contrast(img).enhance(0.7)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=JPEG_QUALITY)
    return {"blur_radius_px": round(blur, 2), "brightness": round(light, 3), "contrast": 0.7, "crop_box": list(crop), "seed": seed}


def web_copies(src: Path, out: Path, stem: str) -> dict:
    img = Image.open(src).convert("RGB")
    disp, thumb = out / "display" / f"{stem}.jpg", out / "thumb" / f"{stem}.jpg"
    disp.parent.mkdir(parents=True, exist_ok=True)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    img.resize(DISPLAY, Image.Resampling.LANCZOS).save(disp, "JPEG", quality=85, optimize=True, progressive=True)
    img.resize(THUMB, Image.Resampling.LANCZOS).save(thumb, "JPEG", quality=80, optimize=True)
    return {"display": f"gallery/display/{stem}.jpg", "thumb": f"gallery/thumb/{stem}.jpg"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptbxl", type=Path)
    ap.add_argument("--kit", type=Path)
    ap.add_argument("--hr-csv", type=Path)
    ap.add_argument("--add-measurements", type=Path, metavar="CSV", help="only add 12SL measurements to gallery.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.add_measurements:
        add_measurements(args.add_measurements, out)
        return
    if not (args.ptbxl and args.kit and args.hr_csv):
        ap.error("--ptbxl, --kit and --hr-csv are required to build the gallery")

    hr = load_heart_rates(args.hr_csv, HR_COLUMN)
    meas = load_measurements(args.hr_csv)
    pool = [r for r in load_records(args.ptbxl, hr)
            if r.fold == 10 and r.superclasses and r.heart_rate is not None
            and (args.ptbxl / f"{r.record}.hea").exists()]
    pool.sort(key=lambda r: r.ecg_id)
    rng = random.Random(SELECT_SEED)
    chosen, used = [], set()
    for sid, title, variant, pred in STRATA:
        cands = [r for r in pool if pred(r) and r.ecg_id not in used]
        if not cands:
            raise SystemExit(f"no local fold-10 record for stratum {sid}")
        rec = rng.choice(cands)
        used.add(rec.ecg_id)
        chosen.append((sid, title, variant, rec, len(cands)))

    jobs = [RenderJob(record=(args.ptbxl / rec.record).resolve(), variant=variant,
                      seed=RENDER_SEED * 1_000_000 + rec.ecg_id, dest=out / "model" / variant / f"{rec.ecg_id}.jpg",
                      size=IMAGE_SIZES["full"]) for _, _, variant, rec, _ in chosen]
    hard_rec = next(rec for sid, _, _, rec, _ in chosen if sid == HARD_FROM)
    hard_src_job = RenderJob(record=(args.ptbxl / hard_rec.record).resolve(), variant="photo",
                             seed=RENDER_SEED * 1_000_000 + hard_rec.ecg_id,
                             dest=out / "model" / "photo" / f"{hard_rec.ecg_id}.jpg", size=IMAGE_SIZES["full"])
    if hard_src_job not in jobs:
        jobs.append(hard_src_job)
    cwd = os.getcwd()
    list(render_all(jobs, args.kit, args.workers))  # workers chdir into the kit; the parent process does not
    os.chdir(cwd)

    items, rows = [], []
    for sid, title, variant, rec, n_cands in chosen:
        job = next(j for j in jobs if j.dest.stem == str(rec.ecg_id) and j.variant == variant)
        rows.append(build_row(rec, job, with_heart_rate=True))
        items.append({
            "id": f"{sid}-{rec.ecg_id}-{variant}", "title": title, "kind": variant, "ecg_id": rec.ecg_id,
            "fold": rec.fold, "model_input": str(job.dest.relative_to(out.parent)), "sha256": sha(job.dest),
            "render": {"script": "inek3/ecg/render.py (+ r2-generator seeding patch 0001)", "variant": variant,
                       "seed": job.seed, "size": list(job.size)},
            "selection": {"stratum": sid, "candidates": n_cands, "seed": SELECT_SEED},
            "reference": {"rhythms": sorted(rec.rhythms), "superclasses": sorted(rec.superclasses),
                          "heart_rate": round(rec.heart_rate), "measurements": measurement_ref(meas.get(rec.ecg_id)),
                          "source": SOURCE},
            **web_copies(job.dest, out, f"{rec.ecg_id}-{variant}"),
        })

    hard_dest = out / "model" / "hard" / f"{hard_rec.ecg_id}.jpg"
    params = degrade(hard_src_job.dest, hard_dest, seed=SELECT_SEED + hard_rec.ecg_id)
    rows.append({**build_row(hard_rec, RenderJob(hard_src_job.record, "photo", hard_src_job.seed, hard_dest, hard_src_job.size),
                             with_heart_rate=True), "variant": "hard"})
    items.append({
        "id": f"hard-{hard_rec.ecg_id}", "title": "Blurred, dim, cropped photo", "kind": "hard", "ecg_id": hard_rec.ecg_id,
        "fold": hard_rec.fold, "model_input": str(hard_dest.relative_to(out.parent)), "sha256": sha(hard_dest),
        "render": {"script": "photo render above, then tools/build_gallery.py degrade()", **params},
        "selection": {"stratum": f"degraded copy of {HARD_FROM}", "seed": SELECT_SEED},
        "reference": {"rhythms": sorted(hard_rec.rhythms), "superclasses": sorted(hard_rec.superclasses),
                      "heart_rate": round(hard_rec.heart_rate), "measurements": measurement_ref(meas.get(hard_rec.ecg_id)),
                      "source": SOURCE},
        **web_copies(hard_dest, out, f"{hard_rec.ecg_id}-hard"),
    })

    blank = out / "model" / "blank" / "blank.jpg"
    blank.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", IMAGE_SIZES["full"], "white").save(blank, "JPEG", quality=JPEG_QUALITY)  # predict.py:52-55
    items.append({
        "id": "blank", "title": "Blank page (no ECG)", "kind": "blank", "ecg_id": None, "fold": None,
        "model_input": str(blank.relative_to(out.parent)), "sha256": sha(blank),
        "render": {"script": "white 2016x1568 JPEG q92, as predict.py's blank control"},
        "selection": {"stratum": "eval control"}, "reference": None, **web_copies(blank, out, "blank"),
    })

    with open(out / "rows.jsonl", "w") as f:  # predict.py --rows input (absolute image paths, local only)
        for row in rows:
            f.write(json.dumps(row) + "\n")
    (out / "gallery.json").write_text(json.dumps({
        "note": "Real PTB-XL fold-10 renders. Selection, render seeds and file hashes recorded for reproduction.",
        "pool": f"{len(pool)} fold-10 records available locally (convenience subset)", "items": items}, indent=1))
    for it in items:
        print(it["id"], it["sha256"][:12], it["reference"] and it["reference"]["superclasses"])


if __name__ == "__main__":
    main()
