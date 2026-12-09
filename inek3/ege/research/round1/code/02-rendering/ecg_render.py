"""ECG sheet -> phone-photo renderer for the Glimmer ECG reader (prototype, research/02-rendering).

Wraps ecg-image-kit (github.com/alphanumericslab/ecg-image-kit, BSD-3, pinned at main 27b90f5) for the clean
sheet, then applies our own seeded photo pipeline with tracked geometry, so every output carries:
  * the image, already resized to the Glimmer token budget (same function for train, eval, generator, demo);
  * per-lead visibility after warp/crop/occlusion, and the effective px/mm and blur in mm;
  * abstain flags derived from what is measurably visible (not from the severity name).

Why a wrapper and not the kit CLI:
  * the CLI imports TensorFlow + spaCy at module top (HandwrittenText) even when --hw_text is off;
  * `-se` seeds Python `random` only; numpy/imgaug (bernoulli draws, noise) stay unseeded;
  * `--augment` crashes without `--store_config`; `-t`, `--deterministic_rot/crop/temp` are dead flags.

Usage (paths are arguments; nothing is hard-coded):
  python ecg_render.py --kit <ecg-image-generator dir> --record <dir>/00009_hr --out <dir> \
      --seed 7 --severity mild --max-tokens 1728
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from PIL import Image

LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DPI_MM = 25.4

# ----------------------------------------------------------------------------------------------------------------
# 1. Glimmer token budget. Copied from transformers 5.24.1 models/muse_glimmer/image_processing_muse_glimmer.py
#    (smart_resize). patch 14 x merge 2 = 28 px per merged token; the processor only DOWN-scales (never up).
# ----------------------------------------------------------------------------------------------------------------
def smart_resize(height: int, width: int, patch_size: int = 28, max_tokens: int = 4096) -> tuple[int, int]:
    ih, iw = height / patch_size, width / patch_size
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    cands = [(h, w) for h, w in set(itertools.product([math.floor(ih), math.ceil(ih)], [math.floor(iw), math.ceil(iw)]))
             if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not cands:
        cands = [(max(1, round(ih)), max(1, round(iw)))]
    ph, pw = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def resize_for_glimmer(img: Image.Image, max_tokens: int) -> tuple[Image.Image, int]:
    """Bake the resize the processor would do, so the file on disk == what the tower sees. Returns (img, tokens)."""
    h, w = smart_resize(img.height, img.width, 28, max_tokens)
    if (w, h) != img.size:
        img = img.resize((w, h), Image.LANCZOS)
    return img, (h // 28) * (w // 28)


# ----------------------------------------------------------------------------------------------------------------
# 2. Clean sheet via ecg-image-kit (no header text, no QR, no handwriting).
# ----------------------------------------------------------------------------------------------------------------
LAYOUTS = {  # name -> (columns, rhythm lead or 'None')
    "3x4+II": (4, "II"),      # standard; columns shifted 2.5 s each (extract_leads.py)
    "3x4+I": (4, "None"),     # 'None' cannot remove the strip on main: falls back to lead I (measured)
    "6x2+II": (2, "II"),      # NOTE kit uses leadNames_12 order + no time shift for 2 columns -> non-standard 6x2
    "12x1+I": (1, "None"),    # NOTE row height 21.6 mV/15 -> overlap of tall QRS; labels sit under each trace
}


@contextlib.contextmanager
def _in_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def render_clean(kit_dir: str, record_base: str, seed: int, layout: str = "3x4+II", dpi: int = 200,
                 calib: bool = True, grid: str = "red", lead_names: bool = True, wrinkles: bool = False):
    """Return (RGB PIL image, meta). meta['leads'] holds per-lead boxes [y0,x0,y1,x1] in pixels and plotted pixels."""
    if kit_dir not in sys.path:
        sys.path.insert(0, kit_dir)
    from scipy.stats import bernoulli  # noqa: E402  (kit dependency)
    from extract_leads import get_paper_ecg
    from helper_functions import read_config_file

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))  # the kit's bernoulli.rvs() and quilting draw from numpy's global RNG
    cols, rhythm = LAYOUTS[layout]
    colour = {"red": 5, "brown": 1, "pink": 2, "blue": 3, "green": 4, "random": -1, "bw": 5}[grid]
    with tempfile.TemporaryDirectory() as tmp, _in_dir(kit_dir):
        t0 = time.perf_counter()
        outs = get_paper_ecg(
            input_file=record_base + ".dat", header_file=record_base + ".hea", configs=read_config_file("config.yaml"),
            output_directory=tmp, seed=seed, add_dc_pulse=bernoulli(1.0 if calib else 0.0),
            add_bw=bernoulli(1.0 if grid == "bw" else 0.0), show_grid=bernoulli(1.0), add_print=bernoulli(0.0),
            resolution=dpi, pad_inches=0, standard_colours=colour, full_mode=rhythm, bbox=True,
            store_text_bbox=True, store_configs=2, add_lead_names=lead_names, columns=cols)
        t_plot = time.perf_counter() - t0
        png = outs[0]
        if wrinkles:
            from CreasesWrinkles.creases import get_creased
            get_creased(png, output_directory=tmp, ifWrinkles=True, ifCreases=True,
                        crease_angle=random.choice(range(0, 91)), num_creases_vertically=random.choice(range(1, 6)),
                        num_creases_horizontally=random.choice(range(1, 6)), bbox=True)
        t_wr = time.perf_counter() - t0 - t_plot
        img = Image.open(png).convert("RGB")
        meta = json.load(open(os.path.splitext(png)[0] + ".json"))
    leads = []
    n_leads = len(meta["leads"])
    for i, ld in enumerate(meta["leads"]):
        b = ld.get("lead_bounding_box")
        ys = [b[k][0] for k in b]; xs = [b[k][1] for k in b]
        name = ld["lead_name"]
        # main 27b90f5 ALWAYS adds a rhythm strip on 12-lead input: full_mode 'None' is not a lead name, so
        # extract_leads.py falls back to the first lead (I). The strip is the 13th entry.
        leads.append({"name": name, "rhythm": n_leads == 13 and i == 12,
                      "box": [min(ys), min(xs), max(ys), max(xs)], "start": ld["start_sample"], "end": ld["end_sample"],
                      "pixels": ld["plotted_pixels"]})
    m = {"dpi": dpi, "px_per_mm": dpi / DPI_MM, "layout": layout, "fs": meta["sampling_frequency"], "leads": leads,
         "timing": {"plot_s": t_plot, "wrinkles_s": t_wr}}
    return img, m


def crop_to_traces(img: Image.Image, meta: dict, margin_mm: float = 8.0):
    """Drop the empty band the kit leaves above the first row (~1/3 of a 3x4 sheet). Keeps grid around the traces."""
    m = margin_mm * meta["px_per_mm"]
    y0 = max(0, int(min(l["box"][0] for l in meta["leads"]) - m))
    y1 = min(img.height, int(max(l["box"][2] for l in meta["leads"]) + m))
    meta = dict(meta)
    meta["leads"] = [dict(l, box=[l["box"][0] - y0, l["box"][1], l["box"][2] - y0, l["box"][3]],
                          pixels=[[p[0] - y0, p[1]] for p in l["pixels"]]) for l in meta["leads"]]
    return img.crop((0, y0, img.width, y1)), meta


# ----------------------------------------------------------------------------------------------------------------
# 3. Photo pipeline (own code, OpenCV + numpy only, one np.random.Generator per image -> reproducible).
# ----------------------------------------------------------------------------------------------------------------
SEVERITY = {
    # keystone = max corner jitter (fraction of side); blur_mm = Gaussian sigma on paper in mm; jpeg = quality range
    "clean":  dict(keystone=0.00, rot=0, blur_mm=(0.0, 0.0), noise=(0, 0), jpeg=(95, 95), light=0.0, glare=0.0,
                   shadow=0.0, cast=0.0, occl=0.0, cutoff=0.0, moire=0.0, fax=0.0, lowlight=0.0),
    "mild":   dict(keystone=0.04, rot=4, blur_mm=(0.0, 0.15), noise=(1, 5), jpeg=(70, 95), light=0.25, glare=0.15,
                   shadow=0.25, cast=0.08, occl=0.0, cutoff=0.0, moire=0.05, fax=0.05, lowlight=0.1),
    # v2 (after review): blur ranges straddle the 0.5 / 1.2 mm thresholds so abstention follows the measurement,
    # not the tier; hard occlusion/cut-off lowered from 0.25 to 0.10 (abstain share target 10-15 %).
    "hard":   dict(keystone=0.10, rot=10, blur_mm=(0.1, 0.65), noise=(4, 12), jpeg=(35, 75), light=0.5, glare=0.4,
                   shadow=0.5, cast=0.15, occl=0.10, cutoff=0.10, moire=0.15, fax=0.15, lowlight=0.3),
    "unreadable": dict(keystone=0.15, rot=20, blur_mm=(0.35, 1.6), noise=(10, 25), jpeg=(10, 35), light=0.7,
                       glare=0.6, shadow=0.6, cast=0.25, occl=0.6, cutoff=0.6, moire=0.2, fax=0.1, lowlight=0.6),
}


@dataclass
class PhotoLog:
    ops: list = field(default_factory=list)
    blur_mm: float = 0.0
    occluders: list = field(default_factory=list)  # polygons in output pixel coords
    glare: list = field(default_factory=list)       # (x, y, r) saturated regions in output coords


def _homography_for(w, h, rng, keystone, rot_deg, out_scale=1.15):
    """Paper (w x h) -> canvas homography: in-plane rotation + random corner jitter (keystone), centred on a canvas."""
    W, H = int(w * out_scale), int(h * out_scale)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    c = np.float32([W / 2, H / 2])
    a = math.radians(rng.uniform(-rot_deg, rot_deg))
    R = np.float32([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = (src - np.float32([w / 2, h / 2])) @ R.T + c
    dst += rng.uniform(-keystone, keystone, size=(4, 2)).astype(np.float32) * np.float32([w, h])
    return cv2.getPerspectiveTransform(src, dst), (W, H)


def _background(W, H, rng):
    # desk / bed-sheet like: one luminance, mild chroma, low-frequency luminance texture (no rainbow noise)
    base = rng.uniform(30, 210) * (1 + rng.uniform(-0.15, 0.15, size=3))
    bg = np.ones((H, W, 3), np.float32) * base
    noise = cv2.resize(rng.normal(0, 18, size=(H // 48 + 1, W // 48 + 1, 1)).astype(np.float32), (W, H),
                       interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(bg + noise, 0, 255)


def photo_augment(img: Image.Image, meta: dict, severity: str, rng: np.random.Generator):
    """Return (RGB uint8 array, H paper->output, PhotoLog). Geometry is tracked so visibility can be computed."""
    p = SEVERITY[severity]
    log = PhotoLog()
    paper = np.asarray(img).astype(np.float32)
    h, w = paper.shape[:2]
    pxmm = meta["px_per_mm"]

    # fax / scan look (before warp: it is a property of the paper copy)
    if rng.random() < p["fax"]:
        g = cv2.cvtColor(paper.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        thr = rng.uniform(150, 215)
        g = np.where(g < thr, 0, 255).astype(np.uint8)
        sp = rng.random(g.shape)
        g[sp < 0.003] = 0
        g[sp > 0.997] = 255
        paper = np.repeat(g[..., None], 3, 2).astype(np.float32)
        log.ops.append(f"fax(thr={thr:.0f})")

    # optical blur in paper mm (applied on the paper so sigma is physically meaningful)
    bmm = rng.uniform(*p["blur_mm"])
    if bmm > 0.02:
        paper = cv2.GaussianBlur(paper, (0, 0), sigmaX=bmm * pxmm)
        log.blur_mm = bmm
        log.ops.append(f"blur({bmm:.2f}mm)")

    # geometry: rotation + keystone onto a background canvas
    if p["keystone"] > 0 or p["rot"] > 0:
        Hm, (W, Hc) = _homography_for(w, h, rng, p["keystone"], p["rot"])
        bg = _background(W, Hc, rng)
        warped = cv2.warpPerspective(paper, Hm, (W, Hc), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.ones((h, w), np.float32), Hm, (W, Hc))[..., None]
        out = warped * mask + bg * (1 - mask)
        log.ops.append("perspective")
    else:
        Hm = np.eye(3, dtype=np.float32)
        out = paper
    Hc, W = out.shape[:2]

    # cut-off crop: shift the frame so part of the sheet leaves the photo
    if rng.random() < p["cutoff"]:
        side = rng.choice(["left", "right", "top", "bottom"])
        frac = rng.uniform(0.15, 0.45)
        x0, y0, x1, y1 = 0, 0, W, Hc
        if side == "left": x0 = int(W * frac)
        if side == "right": x1 = int(W * (1 - frac))
        if side == "top": y0 = int(Hc * frac)
        if side == "bottom": y1 = int(Hc * (1 - frac))
        out = out[y0:y1, x0:x1]
        Hm = np.float32([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ Hm
        log.ops.append(f"cutoff({side},{frac:.2f})")
    Hc, W = out.shape[:2]
    yy, xx = np.mgrid[0:Hc, 0:W].astype(np.float32)

    # illumination gradient + soft shadow polygon
    if rng.random() < p["light"]:
        ang = rng.uniform(0, 2 * math.pi)
        grad = (np.cos(ang) * xx / W + np.sin(ang) * yy / Hc)
        grad = 1 - rng.uniform(0.1, 0.45) * (grad - grad.min()) / (np.ptp(grad) + 1e-6)
        out = out * grad[..., None]
        log.ops.append("gradient")
    if rng.random() < p["shadow"]:
        pts = (rng.random((rng.integers(3, 6), 2)) * [W, Hc]).astype(np.int32)
        sh = np.zeros((Hc, W), np.float32)
        cv2.fillPoly(sh, [cv2.convexHull(pts)], 1.0)
        sh = cv2.GaussianBlur(sh, (0, 0), sigmaX=max(W, Hc) * 0.02)
        out = out * (1 - rng.uniform(0.25, 0.6) * sh[..., None])
        log.ops.append("shadow")
    if rng.random() < p["glare"]:
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, Hc), rng.uniform(0.05, 0.2) * max(W, Hc)
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))
        amp = rng.uniform(120, 255)
        out = out + amp * blob[..., None]
        # washed-out disc: where the added light >= 180 a dark trace (~40) ends above ~220 on white paper [inf]
        wash = (r / 2) * math.sqrt(2 * math.log(amp / 180)) if amp > 180 else 0.0
        if wash > 0:
            log.glare.append((float(cx), float(cy), float(wash)))
        log.ops.append("glare")

    # occluder: thumb-like ellipse or a sheet edge (opaque)
    if rng.random() < p["occl"]:
        poly = cv2.ellipse2Poly((int(rng.uniform(0, W)), int(rng.uniform(0, Hc))),
                                (int(rng.uniform(0.06, 0.2) * W), int(rng.uniform(0.1, 0.3) * Hc)),
                                int(rng.uniform(0, 180)), 0, 360, 10)
        colour = rng.choice([[200, 150, 120], [240, 240, 235], [30, 30, 30]])
        cv2.fillPoly(out, [poly], [float(c) for c in colour])
        log.occluders.append(poly.tolist())
        log.ops.append("occluder")

    # colour cast / white balance, low light
    if rng.random() < max(p["cast"] * 4, 0):
        gains = 1 + rng.uniform(-p["cast"], p["cast"], size=3)
        out = out * gains
        log.ops.append("cast")
    if rng.random() < p["lowlight"]:
        k = rng.uniform(0.35, 0.7)
        out = 255 * (np.clip(out, 0, 255) / 255) ** rng.uniform(1.2, 1.8) * k
        log.ops.append(f"lowlight({k:.2f})")

    # screen moire (monitor photographed): sinusoidal interference at a random angle/period
    if rng.random() < p["moire"]:
        ang, per = rng.uniform(0, math.pi), rng.uniform(3, 9)
        mo = np.sin((np.cos(ang) * xx + np.sin(ang) * yy) * 2 * math.pi / per)
        out = out * (1 + rng.uniform(0.04, 0.12) * mo[..., None])
        log.ops.append("moire")

    # sensor noise + JPEG
    sd = rng.uniform(*p["noise"])
    if sd > 0:
        out = out + rng.normal(0, sd, size=out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    q = int(rng.uniform(*p["jpeg"]))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    log.ops.append(f"jpeg({q})")
    return out, Hm, log


# ----------------------------------------------------------------------------------------------------------------
# 4. Visibility and abstain labels (computed from geometry, not from the severity name).
# ----------------------------------------------------------------------------------------------------------------
def lead_visibility(meta, Hm, out_shape, log: PhotoLog, final_scale: float):
    """Fraction of each lead's plotted samples that land inside the frame and outside occluders/glare."""
    Hc, W = out_shape[:2]
    occ = np.zeros((Hc, W), np.uint8)
    for poly in log.occluders:
        cv2.fillPoly(occ, [np.int32(poly)], 1)
    for cx, cy, r in log.glare:
        cv2.circle(occ, (int(cx), int(cy)), int(r), 1, -1)
    res = []
    for ld in meta["leads"]:
        pts = np.float32([[p[1], p[0]] for p in ld["pixels"][::5]])  # (x, y) in paper px
        pts = cv2.perspectiveTransform(pts[None], Hm)[0]
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < Hc)
        ok = inside.copy()
        ii = np.where(inside)[0]
        ok[ii] = occ[pts[ii, 1].astype(int), pts[ii, 0].astype(int)] == 0
        frac = float(ok.mean())
        secs = (ld["end"] - ld["start"]) / meta["fs"] * frac
        res.append({"lead": ld["name"], "rhythm_strip": ld["rhythm"], "visible_frac": round(frac, 3),
                    "visible_s": round(secs, 2)})
    # effective scale: paper mm -> final px, from the homography Jacobian at the sheet centre
    J = _jacobian(Hm, meta["px_w"] / 2, meta["px_h"] / 2)
    eff_pxmm = meta["px_per_mm"] * math.sqrt(abs(np.linalg.det(J))) * final_scale
    return res, eff_pxmm


def _jacobian(Hm, x, y, d=1.0):
    p = cv2.perspectiveTransform(np.float32([[[x, y], [x + d, y], [x, y + d]]]), Hm)[0]
    return np.array([[p[1, 0] - p[0, 0], p[2, 0] - p[0, 0]], [p[1, 1] - p[0, 1], p[2, 1] - p[0, 1]]])


# Thresholds are [inf] starting points; calibrate on the pilot (see report section 4).
MIN_PXMM = 3.0          # below ~3 px per 1-mm box the minor grid and P waves are gone after LANCZOS
MAX_BLUR_MM_MORPH = 0.5  # QRS width / ST shape need sigma < ~0.5 mm (QRS ~2-3 mm wide at 25 mm/s)
MAX_BLUR_MM_RATE = 1.2   # R peaks (10+ mm tall, sharp) survive longer than morphology
MIN_RATE_SECONDS = 6.0   # >= 6 s of one continuous lead to call rhythm / rate


def abstain_labels(vis, eff_pxmm, blur_mm):
    by = {v["lead"] + ("*" if v["rhythm_strip"] else ""): v for v in vis}
    strip = [v for v in vis if v["rhythm_strip"]]
    best_rate_s = max([v["visible_s"] for v in strip] + [0.0])
    # in 3x4, I->aVR->V1->V4 (etc.) are 4 consecutive 2.5 s windows: a fully visible row is 10 s of time, but of
    # different leads; rate is still countable from QRS timing across the row [inf], rhythm (P waves) less so.
    rows = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    row_s = max(sum(by[n]["visible_s"] for n in r if n in by) for r in rows)
    missing = [n for n in LEAD_ORDER if n in by and by[n]["visible_frac"] < 0.8]
    reasons = {}
    if eff_pxmm < MIN_PXMM:
        reasons["all"] = f"image resolution too low ({eff_pxmm:.1f} px per mm)"
    if blur_mm > MAX_BLUR_MM_RATE:
        reasons["all"] = "image too blurred to see individual beats"
    rate_ok = "all" not in reasons and (best_rate_s >= MIN_RATE_SECONDS or row_s >= 7.5)
    rhythm_ok = rate_ok and blur_mm <= MAX_BLUR_MM_MORPH and best_rate_s >= MIN_RATE_SECONDS
    diag_ok = "all" not in reasons and blur_mm <= MAX_BLUR_MM_MORPH and len(missing) == 0
    if not rate_ok and "all" not in reasons:
        reasons["rate"] = "not enough continuous trace visible (rhythm strip cut off or covered)"
    if not rhythm_ok and rate_ok:
        reasons["rhythm"] = ("rhythm strip (lead II) not fully visible" if best_rate_s < MIN_RATE_SECONDS
                             else "too blurred to judge P waves")
    if not diag_ok and "all" not in reasons:
        reasons["diagnosis"] = (f"leads not visible: {', '.join(missing)}" if missing else
                                "too blurred to judge QRS/ST morphology")
    return {"rate_ok": rate_ok, "rhythm_ok": rhythm_ok, "diagnosis_ok": diag_ok, "missing_leads": missing,
            "eff_px_per_mm": round(eff_pxmm, 2), "blur_mm": round(blur_mm, 2), "reasons": reasons}


# ----------------------------------------------------------------------------------------------------------------
# 5. One call = one training/eval image.
# ----------------------------------------------------------------------------------------------------------------
def make_item(kit_dir, record_base, seed, severity="mild", max_tokens=1728, layout="3x4+II", dpi=200,
              crop=True, grid="red", wrinkles=False):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    img, meta = render_clean(kit_dir, record_base, seed, layout=layout, dpi=dpi, grid=grid, wrinkles=wrinkles)
    t1 = time.perf_counter()
    if crop:
        img, meta = crop_to_traces(img, meta)
    meta["px_w"], meta["px_h"] = img.width, img.height
    arr, Hm, log = photo_augment(img, meta, severity, rng)
    t2 = time.perf_counter()
    out, tokens = resize_for_glimmer(Image.fromarray(arr), max_tokens)
    scale = out.width / arr.shape[1]
    vis, eff = lead_visibility(meta, Hm, arr.shape, log, scale)
    labels = abstain_labels(vis, eff, log.blur_mm)
    t3 = time.perf_counter()
    info = {"record": os.path.basename(record_base), "seed": seed, "severity": severity, "layout": layout,
            "size": list(out.size), "tokens": tokens, "ops": log.ops, "visibility": vis, **labels,
            "timing_s": {"kit": round(t1 - t0, 3), "photo": round(t2 - t1, 3), "resize+vis": round(t3 - t2, 3),
                         **{k: round(v, 3) for k, v in meta["timing"].items()}}}
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True, help="path to ecg-image-kit codes/ecg-image-generator")
    ap.add_argument("--record", required=True, nargs="+", help="WFDB record base path(s), without extension")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--severity", default="mild", choices=list(SEVERITY))
    ap.add_argument("--max-tokens", type=int, default=1728)
    ap.add_argument("--layout", default="3x4+II", choices=list(LAYOUTS))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--grid", default="red")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--wrinkles", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for rec in a.record:
        img, info = make_item(a.kit, rec, a.seed, a.severity, a.max_tokens, a.layout, a.dpi, not a.no_crop, a.grid,
                              a.wrinkles)
        stem = f"{os.path.basename(rec)}_s{a.seed}_{a.severity}"
        img.save(os.path.join(a.out, stem + ".png"))
        json.dump(info, open(os.path.join(a.out, stem + ".json"), "w"), indent=1)
        print(stem, info["tokens"], info["size"], info["timing_s"], info["reasons"])


if __name__ == "__main__":
    main()
