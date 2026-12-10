"""v2 checks: end-to-end reproducibility, overlay of tracked geometry on the photo, tier outcomes at the 1,728 cap.
Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -I exp_v2.py <kit> <rec_dir> <out_dir>"""
import os, sys, glob, json, hashlib
import numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_render as er
from PIL import Image
KIT, REC, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
recs = sorted(p[:-4] for p in glob.glob(f"{REC}/*_hr.hea"))
CAP = 1728

def one(a):
    cv2.setNumThreads(1)
    rec, seed, sev = a
    return er.make_item(KIT, rec, seed, sev, CAP)[1]

def overlay(rec, seed, sev, name):
    rng = np.random.default_rng(seed)
    img, meta = er.render_clean(KIT, rec, seed)
    img, meta = er.crop_to_traces(img, meta)
    meta["px_w"], meta["px_h"] = img.width, img.height
    arr, Hm, log = er.photo_augment(img, meta, sev, rng)
    out, _ = er.resize_for_glimmer(Image.fromarray(arr), CAP)
    s = out.width / arr.shape[1]
    vis, eff = er.lead_visibility(meta, Hm, arr.shape, log, s)
    o = np.asarray(out).copy()
    occ = np.zeros(arr.shape[:2], np.uint8)
    for poly in log.occluders: cv2.fillPoly(occ, [np.int32(poly)], 1)
    for cx, cy, r in log.glare: cv2.circle(occ, (int(cx), int(cy)), int(r), 1, -1)
    for ld in meta["leads"]:
        pts = cv2.perspectiveTransform(np.float32([[p[1], p[0]] for p in ld["pixels"][::3]])[None], Hm)[0]
        for x, y in pts:
            inside = 0 <= x < arr.shape[1] and 0 <= y < arr.shape[0]
            ok = inside and occ[int(y), int(x)] == 0
            if inside:
                cv2.circle(o, (int(x * s), int(y * s)), 1, (0, 200, 0) if ok else (255, 0, 0), -1)
    im = Image.fromarray(o); im.thumbnail((1100, 1100)); im.save(f"{OUT}/{name}.jpg", quality=85)
    return {"ops": log.ops, "visibility": [(v["lead"] + ("*" if v["rhythm_strip"] else ""), v["visible_frac"]) for v in vis]}

if __name__ == "__main__":
    res = {}
    # (a) end-to-end reproducibility
    h = []
    for k in range(2):
        img, _ = er.make_item(KIT, recs[0], 77, "mild", CAP, wrinkles=True)
        h.append(hashlib.md5(img.tobytes()).hexdigest()[:10])
    img, _ = er.make_item(KIT, recs[0], 77, "hard", CAP)
    h2 = hashlib.md5(img.tobytes()).hexdigest()[:10]
    img, _ = er.make_item(KIT, recs[0], 77, "hard", CAP)
    res["repro_mild_wrinkles_same_seed"] = h
    res["repro_hard_same_seed"] = [h2, hashlib.md5(img.tobytes()).hexdigest()[:10]]
    # (b) overlay: find hard/unreadable seeds with a cut-off and an occluder
    found = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        info = one((recs[1], seed, "unreadable"))
        if any(o.startswith("cutoff") for o in info["ops"]) and "occluder" in info["ops"]:
            res[f"overlay_seed{seed}"] = overlay(recs[1], seed, "unreadable", f"overlay_unreadable_s{seed}")
            res[f"overlay_seed{seed}_labels"] = {k: info[k] for k in ("rate_ok", "rhythm_ok", "diagnosis_ok", "reasons")}
            found += 1
            if found == 2: break
    # (c) tier outcomes at the 1,728 cap, 240 items each
    dist = {}
    with Pool(4) as p:
        for sev in er.SEVERITY:
            infos = p.map(one, [(recs[k % len(recs)], 9000 + k, sev) for k in range(240)])
            n = len(infos)
            dist[sev] = dict(n=n, rate_ok=round(sum(i["rate_ok"] for i in infos) / n, 3),
                             rhythm_ok=round(sum(i["rhythm_ok"] for i in infos) / n, 3),
                             diagnosis_ok=round(sum(i["diagnosis_ok"] for i in infos) / n, 3),
                             all_unreadable=round(sum("all" in i["reasons"] for i in infos) / n, 3),
                             tokens_median=int(np.median([i["tokens"] for i in infos])),
                             eff_px_per_mm_p10_p50_p90=[round(float(np.percentile([i["eff_px_per_mm"] for i in infos], q)), 2) for q in (10, 50, 90)],
                             blur_mm_range=[round(min(i["blur_mm"] for i in infos), 2), round(max(i["blur_mm"] for i in infos), 2)])
    res["tier_outcomes_cap1728"] = dist
    print(json.dumps(res, indent=1))
