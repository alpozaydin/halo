"""Draw synthetic placeholder ECG sheets for the demo prototype.

These are NOT PTB-XL records and NOT ecg-image-kit renders. Beats are sums of
Gaussians with a chosen rate and rhythm, drawn on a standard 25 mm/s, 10 mm/mV
grid. They exist only so the prototype has something to show until real
fold-10 renders are available. No rate, interval, axis or diagnosis text is
printed on the sheets (same rule as the training data).

Usage: python3 make_placeholder_ecgs.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageEnhance

FS = 500
LEADS = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
LEAD_SCALE = {  # rough (P, QRS, T) scale per lead so the leads differ a little
    "I": (0.6, 0.8, 0.6), "II": (1.0, 1.0, 1.0), "III": (0.5, 0.5, 0.4),
    "aVR": (-0.7, -0.8, -0.7), "aVL": (0.3, 0.5, 0.3), "aVF": (0.7, 0.7, 0.6),
    "V1": (0.4, -0.9, -0.2), "V2": (0.5, -0.6, 0.9), "V3": (0.5, 0.4, 1.0),
    "V4": (0.5, 1.2, 0.9), "V5": (0.5, 1.3, 0.8), "V6": (0.5, 1.0, 0.6),
}


def beat_times(kind, rate, seconds, rng):
    mean_rr = 60.0 / rate
    t, out = rng.uniform(0.05, 0.4), []
    while t < seconds:
        out.append(t)
        t += mean_rr * (rng.uniform(0.6, 1.45) if kind == "afib" else rng.normal(1.0, 0.02))
    return np.array(out)


def gauss(t, mu, sd, a):
    return a * np.exp(-0.5 * ((t - mu) / sd) ** 2)


def lead_signal(lead, beats, kind, seconds, rng):
    p, q, tw = LEAD_SCALE[lead]
    t = np.arange(int(seconds * FS)) / FS
    y = np.zeros_like(t)
    for b in beats:
        if kind != "afib":
            y += gauss(t, b - 0.16, 0.022, 0.12 * p)
        y += gauss(t, b - 0.025, 0.008, -0.08 * abs(q))
        y += gauss(t, b, 0.011, 1.05 * q)
        y += gauss(t, b + 0.03, 0.01, -0.18 * abs(q))
        y += gauss(t, b + 0.28, 0.05, 0.28 * tw)
    if kind == "afib":
        y += 0.035 * np.sin(2 * np.pi * 6.3 * t + rng.uniform(0, 6)) * rng.uniform(0.5, 1.0)
    y += 0.01 * rng.standard_normal(len(t))
    y += 0.03 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6))
    return t, y


def draw_sheet(kind, rate, seed, path):
    rng = np.random.default_rng(seed)
    seconds = 10.0
    beats = beat_times(kind, rate, seconds, rng)
    W, H = 270, 150  # mm: 250 mm for 10 s at 25 mm/s, plus margins
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("#fffafa")
    for x in np.arange(0, W + 0.01, 1):
        major = abs(x % 5) < 1e-6
        ax.axvline(x, color="#e8a0a6" if major else "#f6d3d6", lw=0.55 if major else 0.25, zorder=0)
    for y in np.arange(0, H + 0.01, 1):
        major = abs(y % 5) < 1e-6
        ax.axhline(y, color="#e8a0a6" if major else "#f6d3d6", lw=0.55 if major else 0.25, zorder=0)
    x0, rows_y = 12, [120, 90, 60]
    for r, row in enumerate(LEADS):
        for c, lead in enumerate(row):
            t, y = lead_signal(lead, beats, kind, seconds, rng)
            seg = (t >= c * 2.5) & (t < (c + 1) * 2.5)
            ax.plot(x0 + t[seg] * 25, rows_y[r] + y[seg] * 10, color="#141414", lw=0.7, zorder=2)
            ax.text(x0 + c * 62.5 + 1.5, rows_y[r] + 8, lead, fontsize=6, color="#141414", zorder=3)
    t, y = lead_signal("II", beats, kind, seconds, rng)
    ax.plot(x0 + t * 25, 25 + y * 10, color="#141414", lw=0.7, zorder=2)
    ax.text(x0 + 1.5, 33, "II", fontsize=6, color="#141414")
    for yb in rows_y + [25]:  # 1 mV calibration pulses
        ax.plot([3, 4, 4, 9, 9, 10], [yb, yb, yb + 10, yb + 10, yb, yb], color="#141414", lw=0.7)
    ax.text(W - 60, 4, "25 mm/s   10 mm/mV", fontsize=5, color="#5a5a5a")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def phone_photo(src, dst, seed, harsh=False):
    rng = np.random.default_rng(seed)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    pad = int(0.08 * w)
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (92, 84, 74))  # desk
    canvas.paste(im, (pad, pad))
    W, H = canvas.size
    j = 0.09 if harsh else 0.05
    quad = [(rng.uniform(0, j) * W, rng.uniform(0, j) * H), (rng.uniform(0, j) * W, H - rng.uniform(0, j) * H),
            (W - rng.uniform(0, j) * W, H - rng.uniform(0, j) * H), (W - rng.uniform(0, j) * W, rng.uniform(0, j) * H)]
    out = canvas.transform((W, H), Image.QUAD, [c for p in quad for c in p], resample=Image.BICUBIC)
    out = out.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, fillcolor=(92, 84, 74))
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.1, 0.5) * H
    light = 1.08 - 0.35 * (np.hypot(xx - cx, yy - cy) / np.hypot(W, H))  # uneven lighting
    arr = np.asarray(out).astype(np.float32) * light[..., None]
    arr *= np.array([1.02, 0.99, 0.93])  # warm indoor cast
    if harsh:
        glare = np.exp(-(((xx - 0.62 * W) / (0.12 * W)) ** 2 + ((yy - 0.4 * H) / (0.2 * H)) ** 2))
        arr = arr + 160 * glare[..., None]
    arr += rng.normal(0, 9 if harsh else 4, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    out = out.filter(ImageFilter.GaussianBlur(3.2 if harsh else 0.8))
    if harsh:
        out = ImageEnhance.Contrast(out).enhance(0.6)
        out = out.crop((int(0.25 * W), int(0.1 * H), W, int(0.8 * H)))
    out.save(dst, quality=88)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = [
        ("sinus-72-clean", "sinus", 72, 11, None),
        ("sinus-tachy-118-clean", "sinus", 118, 12, None),
        ("afib-96-clean", "afib", 96, 13, None),
        ("sinus-brady-48-photo", "sinus", 48, 14, "photo"),
        ("afib-110-photo", "afib", 110, 15, "photo"),
        ("sinus-80-glare", "sinus", 80, 16, "harsh"),
    ]
    manifest = []
    for name, kind, rate, seed, style in items:
        clean = out / f"{name}.png"
        draw_sheet(kind, rate, seed, clean)
        if style:
            dst = out / f"{name}.jpg"
            phone_photo(clean, dst, seed, harsh=(style == "harsh"))
            clean.unlink()
            fname = dst.name
        else:
            fname = clean.name
        manifest.append({"file": fname, "generator": {"rhythm": kind, "rate_bpm": rate, "seed": seed, "style": style or "clean"}})
    (out / "placeholder_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} sheets to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gallery")
