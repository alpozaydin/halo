"""L1: does "HR first" help for free? Derive STACH / SBRAD from each model's own heart-rate line and compare with the
model's own STACH / SBRAD yes/no lines, on fold-9 (n=500), clean and photo, under two label sets:
  (a) PTB-XL as is (the eval's labels), (b) rate-consistent relabel (the patched labels.rate_consistent_rhythms in patch/).
Also: HR shrinkage (OLS slope), per-band MAE, and split-half fitted HR cuts (fit on one patient half, score the other).
All cut choices on fold 9 are POST HOC. Usage: python3 -I l1_hr_derived.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common4 as c  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("patched_labels", Path(__file__).parent / "patch/inek3/ecg/labels.py")
PL = importlib.util.module_from_spec(_spec)
sys.modules["patched_labels"] = PL
_spec.loader.exec_module(PL)  # the patched rule (review 23 S1: was Q's r3 relabel, which kept ecg 19210, SBRAD at 83 bpm)
_recs, _codes, _sl = c.records_by_id(), c.scp_codes(), c.twelve_sl()


def relabel(eid):
    r = _recs[eid]
    rr = PL.EcgRecord(**{**{k: getattr(r, k) for k in r.__dataclass_fields__}, "scp_codes": frozenset(_codes[eid])})
    return PL.rate_consistent_rhythms(rr, frozenset(_sl.get(eid, set())))


def ss(t, d):
    tp, fn, tn, fp = (t & d).sum(), (t & ~d).sum(), (~t & ~d).sum(), (~t & d).sum()
    lo, hi = c.wilson(tp, tp + fn)
    return f"sens {tp}/{tp + fn}={tp / max(tp + fn, 1):.2f} [{lo:.2f},{hi:.2f}] spec={tn / max(tn + fp, 1):.3f} (FP {fp})"


def shrink(model, variant):
    pairs = c.joined(model, "image", variant)
    t = np.array([a["heart_rate"] for a, _ in pairs], float)
    p = np.array([np.nan if q["heart_rate"] is None else q["heart_rate"] for _, q in pairs], float)
    ok = ~np.isnan(p)
    slope, icpt = np.polyfit(t[ok], p[ok], 1)
    s = f"{model:5s} {variant:5s} HR n={ok.sum()} MAE={np.nanmean(np.abs(p - t)):.2f} pred={icpt:.1f}+{slope:.3f}*true"
    for lo, hi in ((0, 60), (60, 100), (100, 400)):
        m = ok & (t >= lo) & (t < hi)
        s += f" | [{lo},{hi}) n={m.sum()} MAE={np.mean(np.abs(p[m] - t[m])):.1f} bias={np.mean(p[m] - t[m]):+.1f}"
    print(s)
    # tails
    hi_t = ok & (t > 100)
    lo_t = ok & (t < 60)
    print(f"      true HR>100: n={hi_t.sum()} read >100: {(p[hi_t] > 100).sum()}; true HR<60: n={lo_t.sum()} read <60: "
          f"{(p[lo_t] < 60).sum()}; true HR<50: n={(ok & (t < 50)).sum()} read <50: {(p[ok & (t < 50)] < 50).sum()}")


def run(model, variant, labelset):
    pairs = c.joined(model, "image", variant)
    if labelset == "ptbxl":
        rows = [(set(a["rhythms"]), a, p) for a, p in pairs]
    else:
        rows = [(relabel(a["ecg_id"]), a, p) for a, p in pairs]
        rows = [x for x in rows if x[0] is not None]
    hr = np.array([x[2]["heart_rate"] if x[2]["heart_rate"] is not None else np.nan for x in rows], float)
    afib = np.array([bool(x[2]["statements"]["AFIB"]) for x in rows])
    pids = [x[1]["patient_id"] for x in rows]
    print(f"\n== {model} {variant} labels={labelset} n={len(rows)}")
    for cls, own_key, rules in (
        ("STACH", "STACH", [("HR>100", hr > 100), ("HR>=100", hr >= 100), ("HR>100 & AFIB line no", (hr > 100) & ~afib),
                            ("HR>95", hr > 95), ("HR>97", hr > 97)]),
        ("SBRAD", "SBRAD", [("HR<60", hr < 60), ("HR<=60", hr <= 60), ("HR<60 & AFIB line no", (hr < 60) & ~afib),
                            ("HR<55", hr < 55), ("HR<52", hr < 52), ("HR<50 (PTB-XL effective cut)", hr < 50)]),
    ):
        t = np.array([cls in x[0] for x in rows])
        own = np.array([bool(x[2]["statements"][own_key]) for x in rows])
        print(f"  {cls} pos={t.sum()}  own line: {ss(t, own)}")
        for name, d in rules:
            print(f"    derived {name:30s} {ss(t, d)}")
        # split-half fitted cut (F1-optimal on half A, scored on half B; 10 patient splits x 2)
        cands = np.arange(45, 66) if cls == "SBRAD" else np.arange(88, 106)
        sens, spec, cuts = [], [], []
        for seed in range(10):
            A = c.halves(pids, seed)
            for fit, test in ((A, ~A), (~A, A)):
                def f1(cut, m):
                    d = (hr[m] < cut) if cls == "SBRAD" else (hr[m] > cut)
                    tp, fp, fn = (t[m] & d).sum(), (~t[m] & d).sum(), (t[m] & ~d).sum()
                    return 2 * tp / max(2 * tp + fp + fn, 1)
                best = max(cands, key=lambda k: f1(k, fit))
                cuts.append(best)
                d = (hr[test] < best) if cls == "SBRAD" else (hr[test] > best)
                tt = t[test]
                sens.append((tt & d).sum() / max(tt.sum(), 1))
                spec.append((~tt & ~d).sum() / max((~tt).sum(), 1))
        print(f"    POST HOC split-half F1 cut: cuts {min(cuts)}-{max(cuts)} (median {np.median(cuts):.0f}); held-out "
              f"sens mean {np.mean(sens):.2f} (min {np.min(sens):.2f}, max {np.max(sens):.2f}), spec {np.mean(spec):.3f}")


def main():
    print("== HR shrinkage ==")
    for m in ("pilot", "R", "M"):
        for v in ("clean", "photo"):
            shrink(m, v)
    for m in ("R", "pilot", "M"):
        for v in ("clean", "photo"):
            for ls in ("ptbxl", "relabel"):
                run(m, v, ls)


if __name__ == "__main__":
    main()
