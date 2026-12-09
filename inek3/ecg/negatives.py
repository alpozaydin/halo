"""Images that hold no readable 12-lead ECG, for the abstention rows and the abstention controls.

Everything is drawn here with Pillow and numpy from one seeded generator per image, so the same seed gives the same
pixels and there is nothing to download or license: every image is our own work. Each image leaves through the same
resize and JPEG path as an ECG row (``finish``), at the row's size, so image size and compression cannot tell a
refusal from a read.

Kinds (``KINDS``), each with the cause its answer gives (``report.ABSTAIN_REASONS``):

- ``blank``: plain, tinted or shaded paper, sometimes photographed on a desk.

Shortcut guards: ``photo_p`` sets how often a negative is photographed on a desk; training sets it to 0 unless ECG rows
are photographed on a desk too (the ``phone`` variant), or "desk in frame" would mean "refuse". Grid colours follow
``grid``. Sizes and JPEG follow ``finish``.
- ``grid``: ECG paper (1 mm and 5 mm grid at the page's px/mm) with no traces, sometimes with lead labels.
- ``document``: a text page or a table.
- ``chart``: a line or bar chart with axes, sometimes with gridlines.
- ``scene``: a procedural photo-like scene (sky, ground, blurred objects, vignette, noise).
- ``destroyed``: one of our own ECG renders taken far past reading: blur of 2.5 mm or more on paper, 0.5 px per mm
  or less, near black or washed out with the trace contrast under the noise, or 80% or more covered. Thresholds sit at least twice past the round-1 limits
  (3 px/mm, 1.2 mm blur; ``research/02-rendering.md``) so no training refusal sits near a readable image.
- ``trace_other``: several wavy non-ECG channels (EEG-like) on plain paper. Controls only, never trained: it tests
  whether the model refuses for the right reason.

``degrade_readable`` makes the borderline positives of the controls: mild blur, low light, JPEG, a small edge crop or
a lower resolution, all inside the readable side of the same limits. ``rotate`` gives the rotated and upside-down
ECGs, which are reported but neither trained nor gated.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

KINDS = ("blank", "grid", "document", "chart", "scene", "destroyed", "trace_other")
CAUSES = {"blank": "no_ecg", "grid": "no_traces", "document": "no_ecg", "chart": "no_ecg", "scene": "no_ecg",
          "trace_other": "no_ecg", "no_image": "no_image"}
DESTROY_MODES = ("blur", "lowres", "dark", "washed", "hidden")
DESTROY_CAUSES = {"blur": "too_degraded", "lowres": "too_degraded", "dark": "too_degraded", "washed": "too_degraded",
                  "hidden": "hidden"}
PAGE_WIDTH_MM = 279.4  # ecg-image-kit prints on US letter, landscape; the page fills the image width
JPEG_QUALITY = 92      # render.JPEG_QUALITY: the same encoder setting as every ECG row
GRID_COLOURS = {  # (minor, major) line colours, close to the kit's standard grid colours
    "red": ((250, 200, 200), (235, 120, 120)),
    "pink": ((252, 215, 225), (240, 150, 175)),
    "blue": ((205, 220, 250), (130, 160, 230)),
    "green": ((205, 240, 210), (120, 200, 135)),
    "grey": ((215, 215, 215), (150, 150, 150)),
}
TRAIN_GRID_COLOURS = ("red", "pink")  # the kit's default red print; see grid()
LEAD_ROWS = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"), ("II",))


def finish(image: Image.Image, size: tuple[int, int]) -> bytes:
    """RGB, resized to ``size`` with LANCZOS and saved as JPEG at the ECG rows' quality, as ``render._render`` does."""
    out = io.BytesIO()
    image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1: a scalable built-in font
    except TypeError:
        return ImageFont.load_default()


def _paper(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Off-white to light grey paper with a soft illumination slope."""
    w, h = size
    tone = rng.uniform(225, 255) * (1 + rng.uniform(-0.03, 0.03, size=3))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    slope = 1 - rng.uniform(0, 0.12) * ((np.cos(ang) * xx / w + np.sin(ang) * yy / h) + 1) / 2
    return np.clip(tone[None, None, :] * slope[..., None], 0, 255)


def _low_freq(size: tuple[int, int], rng: np.random.Generator, cells: int, sd: float) -> np.ndarray:
    """Smooth noise: a coarse random field upsampled bicubically, one channel."""
    w, h = size
    coarse = rng.normal(0, sd, size=(max(2, cells * h // w), cells)).astype(np.float32)
    return np.asarray(Image.fromarray(coarse, mode="F").resize((w, h), Image.Resampling.BICUBIC))


def _perspective_coeffs(src: np.ndarray, dst: np.ndarray) -> list[float]:
    """Pillow's PERSPECTIVE coefficients mapping output points ``dst`` back to input points ``src``."""
    a = []
    for (x, y), (u, v) in zip(dst, src, strict=True):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    return np.linalg.solve(np.array(a, dtype=np.float64), src.reshape(8).astype(np.float64)).tolist()


def photograph(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """The sheet photographed on a desk: tilt and keystone onto a textured background, uneven light, sensor noise."""
    w, h = image.size
    canvas = (int(w * 1.15), int(h * 1.15))
    base = rng.uniform(40, 200) * (1 + rng.uniform(-0.15, 0.15, size=3))
    desk = np.clip(base[None, None, :] + _low_freq(canvas, rng, 24, 18)[..., None], 0, 255)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    a = math.radians(rng.uniform(-8, 8))
    rot = np.float32([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = (src - [w / 2, h / 2]) @ rot.T + [canvas[0] / 2, canvas[1] / 2]
    dst += rng.uniform(-0.06, 0.06, size=(4, 2)) * [w, h]
    coeffs = _perspective_coeffs(src, dst)
    sheet = image.convert("RGB").transform(canvas, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR)
    mask = Image.new("L", image.size, 255).transform(canvas, Image.Transform.PERSPECTIVE, coeffs,
                                                     Image.Resampling.BILINEAR)
    m = np.asarray(mask, dtype=np.float32)[..., None] / 255
    out = np.asarray(sheet, dtype=np.float32) * m + desk * (1 - m)
    yy, xx = np.mgrid[0:canvas[1], 0:canvas[0]].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = np.cos(ang) * xx / canvas[0] + np.sin(ang) * yy / canvas[1]
    out *= (1 - rng.uniform(0.05, 0.35) * (grad - grad.min()) / (np.ptp(grad) + 1e-6))[..., None]
    out += rng.normal(0, rng.uniform(1, 6), size=out.shape)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def blank(size: tuple[int, int], rng: np.random.Generator, photo_p: float = 0.4) -> Image.Image:
    arr = _paper(size, rng)
    choice = rng.random()
    if choice < 0.2:
        arr = np.full_like(arr, rng.uniform(0, 255))  # flat grey, from black to white
    elif choice < 0.35:
        arr = arr * (1 + rng.uniform(-0.12, 0.05, size=3))  # tinted paper
    arr = arr + _low_freq(size, rng, 16, rng.uniform(0, 4))[..., None] + rng.normal(0, rng.uniform(0, 3), arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return photograph(image, rng) if rng.random() < photo_p else image


def grid(size: tuple[int, int], rng: np.random.Generator, photo_p: float = 0.4,
         colours: tuple[str, ...] = TRAIN_GRID_COLOURS) -> Image.Image:
    """ECG paper at the kit's scale (1 mm minor, 5 mm major), with no traces. Training draws only the grid colours
    our ECG rows are printed in, so a grid's colour cannot stand in for "no trace"; the controls draw them all."""
    w, h = size
    pxmm = w / PAGE_WIDTH_MM
    minor, major = GRID_COLOURS[str(rng.choice(list(colours)))]
    image = Image.fromarray(np.clip(_paper(size, rng), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    width = max(1, round(pxmm / 5))
    for axis_len, horizontal in ((w, False), (h, True)):
        for i in range(int(axis_len / pxmm) + 1):
            pos = round(i * pxmm)
            colour, lw = (major, 2 * width) if i % 5 == 0 else (minor, width)
            line = [(0, pos), (w, pos)] if horizontal else [(pos, 0), (pos, h)]
            draw.line(line, fill=colour, width=lw)
    if rng.random() < 0.5:  # lead labels where a 3x4 + rhythm print puts them, still with no trace
        font = _font(max(10, round(4 * pxmm)))
        top = h * rng.uniform(0.25, 0.4)
        for r, names in enumerate(LEAD_ROWS):
            y = top + r * (h - top) / len(LEAD_ROWS)
            for c, name in enumerate(names):
                draw.text((w * (0.02 + 0.245 * c), y), name, fill=(20, 20, 20), font=font)
    return photograph(image, rng) if rng.random() < photo_p else image


def _word(rng: np.random.Generator) -> str:
    return "".join(chr(int(c)) for c in rng.integers(97, 123, size=int(rng.integers(2, 10))))


def document(size: tuple[int, int], rng: np.random.Generator, photo_p: float = 0.4) -> Image.Image:
    """A page of nonsense words in paragraphs, or a ruled table of numbers."""
    w, h = size
    image = Image.fromarray(np.clip(_paper(size, rng), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    pt = int(rng.integers(max(10, h // 70), max(12, h // 30)))
    font = _font(pt)
    ink = tuple(int(v) for v in rng.integers(0, 70, size=3))
    margin = int(w * rng.uniform(0.06, 0.12))
    y = int(h * rng.uniform(0.05, 0.1))
    if rng.random() < 0.35:  # table
        cols = int(rng.integers(3, 8))
        col_w = (w - 2 * margin) / cols
        while y < h - margin:
            draw.line([(margin, y), (w - margin, y)], fill=(120, 120, 120), width=1)
            for c in range(cols):
                draw.text((margin + c * col_w + 4, y + 3), f"{rng.uniform(0, 999):.1f}", fill=ink, font=font)
            y += int(pt * 1.8)
        for c in range(cols + 1):
            draw.line([(margin + c * col_w, int(h * 0.05)), (margin + c * col_w, y)], fill=(120, 120, 120), width=1)
    else:
        while y < h - margin:
            if rng.random() < 0.12:
                y += pt  # paragraph break
            x = margin
            while True:
                word = _word(rng) + " "
                step = draw.textlength(word, font=font)
                if x + step > w - margin:
                    break
                draw.text((x, y), word, fill=ink, font=font)
                x += step
            y += int(pt * 1.5)
    return photograph(image, rng) if rng.random() < photo_p else image


def chart(size: tuple[int, int], rng: np.random.Generator, photo_p: float = 0.3) -> Image.Image:
    """A line or bar chart of a random series, with axes, ticks and sometimes gridlines."""
    w, h = size
    image = Image.new("RGB", size, tuple(int(v) for v in rng.integers(235, 256, size=3)))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = int(w * 0.1), int(h * 0.1), int(w * 0.95), int(h * 0.88)
    if rng.random() < 0.5:
        for i in range(1, 10):
            gx = x0 + i * (x1 - x0) / 10
            gy = y0 + i * (y1 - y0) / 10
            draw.line([(gx, y0), (gx, y1)], fill=(220, 220, 220), width=1)
            draw.line([(x0, gy), (x1, gy)], fill=(220, 220, 220), width=1)
    draw.line([(x0, y1), (x1, y1)], fill=(0, 0, 0), width=2)
    draw.line([(x0, y0), (x0, y1)], fill=(0, 0, 0), width=2)
    font = _font(max(10, h // 60))
    for i in range(6):
        draw.text((x0 + i * (x1 - x0) / 5 - 10, y1 + 8), str(int(i * rng.integers(1, 50))), fill=(0, 0, 0), font=font)
    if rng.random() < 0.6:
        for _ in range(int(rng.integers(1, 5))):
            n = int(rng.integers(20, 300))
            series = np.cumsum(rng.normal(0, 1, n))
            series = (series - series.min()) / (np.ptp(series) + 1e-6)
            pts = [(x0 + i * (x1 - x0) / (n - 1), y1 - s * (y1 - y0) * 0.9) for i, s in enumerate(series)]
            draw.line(pts, fill=tuple(int(v) for v in rng.integers(0, 200, size=3)), width=int(rng.integers(1, 5)))
    else:
        n = int(rng.integers(3, 15))
        bw = (x1 - x0) / n
        for i in range(n):
            top = y1 - rng.uniform(0.1, 0.9) * (y1 - y0)
            draw.rectangle([x0 + i * bw + bw * 0.15, top, x0 + (i + 1) * bw - bw * 0.15, y1],
                           fill=tuple(int(v) for v in rng.integers(0, 220, size=3)))
    return photograph(image, rng) if rng.random() < photo_p else image


def scene(size: tuple[int, int], rng: np.random.Generator, photo_p: float = 0.0) -> Image.Image:
    """A procedural photo-like scene: a sky or wall above a floor or ground, blurred objects, vignette, noise."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    horizon = h * rng.uniform(0.3, 0.7)
    top, bottom = rng.uniform(0, 255, size=3), rng.uniform(0, 255, size=3)
    t = np.clip((yy - horizon) / (h * 0.05) + 0.5, 0, 1)[..., None]
    arr = top * (1 - t) + bottom * t
    arr = arr + _low_freq(size, rng, int(rng.integers(8, 40)), rng.uniform(5, 30))[..., None]
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for _ in range(int(rng.integers(2, 12))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rx, ry = rng.uniform(0.03, 0.25) * w, rng.uniform(0.03, 0.25) * h
        colour = tuple(int(v) for v in rng.integers(0, 256, size=3))
        if rng.random() < 0.5:
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=colour)
        else:
            draw.rectangle([cx - rx, cy - ry, cx + rx, cy + ry], fill=colour)
    image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1, 12)))
    arr = np.asarray(image, dtype=np.float32)
    vignette = 1 - rng.uniform(0, 0.5) * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2
    arr = arr * vignette[..., None] + rng.normal(0, rng.uniform(1, 8), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def trace_other(size: tuple[int, int], rng: np.random.Generator, photo_p: float = 0.4) -> Image.Image:
    """Eight to twenty wavy channels (1/f-like noise plus alpha-band waves), as an EEG print: not an ECG."""
    w, h = size
    image = Image.fromarray(np.clip(_paper(size, rng), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    channels = int(rng.integers(8, 21))
    n = w // 2
    t = np.arange(n) / n * rng.uniform(8, 12)  # seconds across the page
    font = _font(max(10, h // 70))
    for c in range(channels):
        y = h * (c + 1) / (channels + 1)
        walk = np.cumsum(rng.normal(0, 1, n))
        walk -= np.convolve(walk, np.ones(51) / 51, mode="same")
        wave = walk / (np.abs(walk).max() + 1e-6) + 0.6 * np.sin(2 * math.pi * rng.uniform(8, 12) * t + rng.uniform(0, 6))
        amp = h / (channels + 1) * 0.35
        draw.line([(int(w * 0.06) + i * (w * 0.92) / n, y - amp * v / 1.6) for i, v in enumerate(wave)],
                  fill=(20, 20, 20), width=max(1, w // 1000))
        draw.text((int(w * 0.01), y - 8), f"C{c + 1}", fill=(20, 20, 20), font=font)
    return photograph(image, rng) if rng.random() < photo_p else image


DRAW = {"blank": blank, "grid": grid, "document": document, "chart": chart, "scene": scene,
        "trace_other": trace_other}


def destroy(ecg: Image.Image, mode: str, rng: np.random.Generator) -> Image.Image:
    """One of our ECG renders taken far past reading (module docstring), at its own size."""
    image = ecg.convert("RGB")
    w, h = image.size
    pxmm = w / PAGE_WIDTH_MM
    if mode == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.5, 4.0) * pxmm))  # radius is the sigma
    if mode == "lowres":
        scale = rng.uniform(0.25, 0.5) / pxmm  # 0.25 to 0.5 px per mm: a QRS is under a pixel wide, R peaks blobs
        small = image.resize((max(8, round(w * scale)), max(6, round(h * scale))), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(image, dtype=np.float32)
    if mode == "dark":
        arr = arr * rng.uniform(0.01, 0.025) + rng.normal(0, 6, arr.shape)  # trace contrast under the noise
    elif mode == "washed":
        arr = 255 - (255 - arr) * rng.uniform(0.01, 0.025) + rng.normal(0, 6, arr.shape)
    elif mode == "hidden":
        keep_w, keep_h = math.sqrt(rng.uniform(0.08, 0.2)) * w, math.sqrt(rng.uniform(0.08, 0.2)) * h
        x, y = rng.uniform(0, w - keep_w), rng.uniform(0, h - keep_h)
        cover = rng.choice([[235, 235, 230], [200, 150, 120], [40, 40, 40], [120, 100, 80]])
        visible = arr[int(y):int(y + keep_h), int(x):int(x + keep_w)].copy()
        arr[:] = np.asarray(cover, dtype=np.float32) + rng.normal(0, 3, arr.shape)
        arr[int(y):int(y + keep_h), int(x):int(x + keep_w)] = visible
    else:
        raise ValueError(f"unknown destroy mode {mode!r}; choose from {DESTROY_MODES}")
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def degrade_readable(ecg: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, str]:
    """A borderline but readable version of an ECG render, for the over-abstention controls: one mild degradation,
    inside the readable side of the limits (blur under 0.45 mm, at least 3.5 px/mm, at most 8% cut from one edge)."""
    image = ecg.convert("RGB")
    w, h = image.size
    pxmm = w / PAGE_WIDTH_MM
    mode = str(rng.choice(["blur", "lowres", "dim", "jpeg", "edge_crop", "photo"]))
    if mode == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.45) * pxmm)), mode
    if mode == "lowres":
        scale = min(1.0, rng.uniform(3.5, 4.5) / pxmm)
        small = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BICUBIC), mode
    if mode == "dim":
        arr = 255 * (np.asarray(image, dtype=np.float32) / 255) ** rng.uniform(1.3, 1.8) * rng.uniform(0.45, 0.7)
        return Image.fromarray(np.clip(arr + rng.normal(0, 3, arr.shape), 0, 255).astype(np.uint8)), mode
    if mode == "jpeg":
        out = io.BytesIO()
        image.save(out, "JPEG", quality=int(rng.integers(20, 40)))
        return Image.open(io.BytesIO(out.getvalue())).convert("RGB"), mode
    if mode == "edge_crop":
        cut = rng.uniform(0.03, 0.08)
        side = str(rng.choice(["left", "right", "top", "bottom"]))
        box = {"left": (cut * w, 0, w, h), "right": (0, 0, w * (1 - cut), h), "top": (0, cut * h, w, h),
               "bottom": (0, 0, w, h * (1 - cut))}[side]
        return image.crop(tuple(round(v) for v in box)).resize((w, h), Image.Resampling.LANCZOS), mode
    return photograph(image, rng), mode


def rotate(ecg: Image.Image, quarter_turns: int) -> Image.Image:
    """The ECG turned by 90, 180 or 270 degrees, back at its own size (a 90-degree turn is letterboxed)."""
    turned = ecg.convert("RGB").rotate(90 * quarter_turns, expand=True)
    if turned.size == ecg.size:
        return turned
    w, h = ecg.size
    scale = min(w / turned.width, h / turned.height)
    small = turned.resize((round(turned.width * scale), round(turned.height * scale)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h), (235, 235, 235))
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    return canvas


def partial(ecg: Image.Image, rng: np.random.Generator) -> Image.Image:
    """The ECG with 40 to 60% of the sheet cut off one side and the gap filled with desk: reported, never trained."""
    image = ecg.convert("RGB")
    w, h = image.size
    arr = np.asarray(image, dtype=np.float32).copy()
    cut = rng.uniform(0.4, 0.6)
    side = str(rng.choice(["left", "right", "top", "bottom"]))
    fill = rng.uniform(40, 200) + rng.normal(0, 3, arr.shape)
    if side == "left":
        arr[:, : round(cut * w)] = fill[:, : round(cut * w)]
    elif side == "right":
        arr[:, w - round(cut * w):] = fill[:, w - round(cut * w):]
    elif side == "top":
        arr[: round(cut * h)] = fill[: round(cut * h)]
    else:
        arr[h - round(cut * h):] = fill[h - round(cut * h):]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
