"""Measured checks on ecg-image-kit main 27b90f5: failure modes, seeding, layouts, faithfulness, warm timing.
Usage: python -I exp_kit_checks.py <kit_dir> <record_dir> <out_dir>"""
import os, sys, json, time, random, hashlib, tempfile, traceback
import numpy as np
KIT, REC, OUT = sys.argv[1:4]
sys.path.insert(0, KIT); os.chdir(KIT)
from scipy.stats import bernoulli
from extract_leads import get_paper_ecg
from helper_functions import read_config_file
from PIL import Image
cfg = read_config_file('config.yaml')
os.makedirs(OUT, exist_ok=True)
R = lambda r: (f'{REC}/{r}_hr.dat', f'{REC}/{r}_hr.hea')

def plot(rec, tmp, seed=0, cols=-1, full='II', dpi=200, cal=1.0, bw=0.0, store=2, np_seed=True, grid_col=5):
    random.seed(seed)
    if np_seed: np.random.seed(seed)
    d, h = R(rec)
    return get_paper_ecg(input_file=d, header_file=h, configs=cfg, output_directory=tmp, seed=seed,
        add_dc_pulse=bernoulli(cal), add_bw=bernoulli(bw), show_grid=bernoulli(1), add_print=bernoulli(0),
        resolution=dpi, pad_inches=0, standard_colours=grid_col, full_mode=full, bbox=True, store_text_bbox=True,
        store_configs=store, columns=cols)
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()[:10]
res = {}

# 1. --augment without --store_config (json_dict None)
from ImageAugmentation.augment import get_augment
with tempfile.TemporaryDirectory() as t:
    out = plot('00009', t, store=0)[0]
    try:
        get_augment(out, output_directory=t, rotate=5, noise=20, crop=0.01, temperature=3000, json_dict=None)
        res['augment_without_store_config'] = 'ok'
    except Exception as e:
        res['augment_without_store_config'] = f'{type(e).__name__}: {e}'

# 2. seeding: same python seed, numpy unseeded, calibration pulse p=0.5 and bw p=0.5 (CLI behaviour)
hs = []
for k in range(4):
    with tempfile.TemporaryDirectory() as t:
        np.random.seed(None)
        hs.append(md5(plot('00009', t, seed=3, cal=0.5, bw=0.5, np_seed=False)[0]))
res['cli_like_same_seed_hashes'] = hs
hs = []
for k in range(2):
    with tempfile.TemporaryDirectory() as t:
        hs.append(md5(plot('00009', t, seed=3, cal=0.5, bw=0.5, np_seed=True)[0]))
res['wrapper_seeded_hashes'] = hs
# imgaug augment reproducibility with same python seed
hs = []
for k in range(2):
    with tempfile.TemporaryDirectory() as t:
        out = plot('00009', t, seed=3)[0]
        random.seed(3)
        js = json.load(open(out[:-4] + '.json'))
        get_augment(out, output_directory=t, rotate=5, noise=20, crop=0.01, temperature=3000, json_dict=js)
        hs.append(md5(out))
res['kit_augment_same_python_seed_hashes'] = hs

# 3. layouts: save samples + row overlap
for name, cols, full in [('6x2', 2, 'II'), ('12x1', 1, 'None'), ('3x4+II_lvh', 4, 'II')]:
    rec = '00271' if 'lvh' in name else '00009'
    with tempfile.TemporaryDirectory() as t:
        out = plot(rec, t, cols=cols, full=full)[0]
        js = json.load(open(out[:-4] + '.json'))
        Image.open(out).convert('RGB').save(f'{OUT}/kit_layout_{name}_{rec}.png')
        boxes = [(l['lead_name'], l['lead_bounding_box']) for l in js['leads']]
        order = [b[0] for b in boxes]
        spans = {}
        for l in js['leads']:
            ys = [v[0] for v in l['lead_bounding_box'].values()]
            spans[l['lead_name'] + ('*' if l is js['leads'][-1] and full != 'None' else '')] = (min(ys), max(ys), l['start_sample'], l['end_sample'])
        res[f'layout_{name}'] = {'lead_order_bottom_to_top': order, 'y_span_and_samples': spans}

# 4. faithfulness from plotted_pixels: x vs sample index, y vs mV (record 00009, 200 dpi)
import wfdb
sig, _ = wfdb.rdsamp(f'{REC}/00009_hr')
with tempfile.TemporaryDirectory() as t:
    out = plot('00009', t, dpi=200)[0]
    js = json.load(open(out[:-4] + '.json'))
fits = {}
names = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
for l in js['leads']:
    px = np.array(l['plotted_pixels']); n = len(px)
    idx = np.arange(l['start_sample'], l['start_sample'] + n)
    lead = l['lead_name']
    mv = sig[idx, names.index(lead)]
    sx = np.polyfit(idx, px[:, 1], 1)[0]
    sy, b = np.polyfit(mv, px[:, 0], 1)
    resid = px[:, 0] - (sy * mv + b)
    fits[lead + ('*' if l is js['leads'][-1] else '')] = dict(px_per_s=round(sx * 500, 3), px_per_mV=round(-sy, 3),
                                                            max_resid_px=round(float(np.abs(resid).max()), 3))
res['faithfulness_200dpi_expected'] = dict(px_per_s=round(200 / 25.4 * 25, 3), px_per_mV=round(200 / 25.4 * 10, 3))
res['faithfulness_200dpi'] = fits

# 5. warm timing per setting (5 images each, after a warm-up)
from CreasesWrinkles.creases import get_creased
recs = ['00009', '00318', '00892', '00240', '00271', '00180']
with tempfile.TemporaryDirectory() as t:
    plot('00009', t)
timing = {}
def timeit(label, fn, n=5):
    ts = []
    for i in range(n):
        with tempfile.TemporaryDirectory() as t:
            t0 = time.perf_counter(); fn(recs[i % len(recs)], t, i); ts.append(time.perf_counter() - t0)
    timing[label] = dict(mean=round(float(np.mean(ts)), 3), min=round(float(np.min(ts)), 3), max=round(float(np.max(ts)), 3))
timeit('kit plot 200dpi store_config=2 (bbox+pixels)', lambda r, t, i: plot(r, t, seed=i))
timeit('kit plot 200dpi store_config=0 no bbox', lambda r, t, i: plot(r, t, seed=i, store=0))
timeit('kit plot 100dpi store_config=2', lambda r, t, i: plot(r, t, seed=i, dpi=100))
timeit('kit plot 300dpi store_config=2', lambda r, t, i: plot(r, t, seed=i, dpi=300))
def wr(r, t, i):
    out = plot(r, t, seed=i)[0]
    t1 = time.perf_counter()
    get_creased(out, output_directory=t, ifWrinkles=True, ifCreases=True, crease_angle=30, num_creases_vertically=3, num_creases_horizontally=3)
    timing.setdefault('_wrinkles_only', []).append(round(time.perf_counter() - t1, 3))
timeit('kit plot + wrinkles/creases', wr)
def au(r, t, i):
    out = plot(r, t, seed=i)[0]
    js = json.load(open(out[:-4] + '.json'))
    t1 = time.perf_counter()
    get_augment(out, output_directory=t, rotate=10, noise=30, crop=0.01, temperature=3000, bbox=True, json_dict=js)
    timing.setdefault('_augment_only', []).append(round(time.perf_counter() - t1, 3))
    if i == 0:
        Image.open(out).convert('RGB').save(f'{OUT}/kit_augment_rot10_noise30.png')
timeit('kit plot + augment (rot10,noise30)', au)
res['timing_s'] = timing
json_size = os.path.getsize(out[:-4] + '.json') if os.path.exists(out[:-4] + '.json') else None
print(json.dumps(res, indent=1, default=str))
