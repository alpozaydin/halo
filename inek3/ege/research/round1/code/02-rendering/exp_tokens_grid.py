"""Token cost vs px/mm for Glimmer (smart_resize copy) + raster check of the grid period after the baked resize.
Usage: python -I exp_tokens_grid.py <raw kit png 2200x1700 at 200 dpi> <out_dir>"""
import sys, os, json, math
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecg_render import smart_resize
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
DPI = 200; PXMM = DPI / 25.4
caps = [576, 1024, 1240, 1536, 2048, 3072, 4096]
sheets = {"full sheet 279x216 mm (2200x1700)": (2200, 1700),
          "traces-only crop 279x~132 mm (2200x1040)": (2200, 1040),
          "rhythm strip crop 279x40 mm (2200x315)": (2200, 315),
          "one 3x4 row incl. margins 279x45 mm": (2200, 354)}
rows = []
for name, (w, h) in sheets.items():
    for cap in caps:
        rh, rw = smart_resize(h, w, 28, cap)
        pxmm = PXMM * rw / w
        rows.append(dict(sheet=name, cap=cap, out=f"{rw}x{rh}", tokens=(rw // 28) * (rh // 28),
                         px_per_mm=round(pxmm, 2), px_per_40ms=round(pxmm, 2), px_per_10ms=round(pxmm / 4, 2)))
# raster check: grid period from the red-minus-green profile, via FFT peak search near expected periods
im = Image.open(src).convert("RGB")
a = np.asarray(im).astype(np.float32)
def grid_period(arr, expect):
    red = arr[..., 0] - arr[..., 1]          # grid lines are red, trace is grey -> ~0
    prof = red[: arr.shape[0] // 3].mean(0)  # top third has no trace on the kit's 3x4 layout
    prof = prof - prof.mean()
    n = len(prof) * 8
    f = np.abs(np.fft.rfft(prof, n)); fr = np.fft.rfftfreq(n)
    best = {}
    for label, p in expect.items():
        m = (fr > 1 / (p * 1.25)) & (fr < 1 / (p * 0.8))
        k = np.argmax(f * m)
        snr = f[k] / np.median(f[m]) if m.any() else 0
        best[label] = dict(expected_px=round(p, 3), measured_px=round(1 / fr[k], 3), peak_over_median=round(float(snr), 1))
    return best
checks = {}
for cap in [None] + caps:
    if cap is None:
        r, s = a, 1.0
    else:
        rh, rw = smart_resize(a.shape[0], a.shape[1], 28, cap)
        r = np.asarray(im.resize((rw, rh), Image.LANCZOS)).astype(np.float32); s = rw / a.shape[1]
        Image.fromarray(r.astype(np.uint8)).crop((0, int(rh * 0.78), int(rw * 0.3), rh)).save(f"{out}/grid_zoom_cap{cap}.png")
    checks[str(cap)] = grid_period(r, {"major 5 mm": 5 * PXMM * s, "minor 1 mm": PXMM * s})
print(json.dumps({"table": rows, "raster_grid": checks}, indent=1))
