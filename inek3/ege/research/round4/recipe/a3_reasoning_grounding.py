"""A3: are the measurement claims in base's (and M's) own reasoning right against 12SL / PTB-XL? fold 9 clean.

Claims are read with crude regexes (a claim counts if it appears anywhere in the reasoning; negated forms are
excluded where noted). Reference: 12SL global features (PTB-XL+) and PTB-XL labels.
Usage: python3 -I a3_reasoning_grounding.py
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rc_common as C  # noqa: E402


ECHO_Q = C.REP.build_question(True).split("\n")[0]
DESC = re.compile(r"^\s*[A-Z]+ \([a-zA-Z/ ]+\)\s*$", re.M)


def strip_echo(t):
    """Drop the echoed instruction and the echoed 'NAME (description)' list (both models echo the prompt)."""
    return DESC.sub("", t.replace(ECHO_Q, ""))


def last_rate(t):
    m = [(x.start(), float(x.group(1))) for x in re.finditer(r"(\d{2,3})\s*bpm", t)]
    return max(m)[1] if m else None


def claim(t, pat, neg=None):
    for m in re.finditer(pat, t, re.I):
        pre = t[max(0, m.start() - 12):m.start()].lower()
        if neg and re.search(neg, pre):
            continue
        return True
    return False


def report(name, pred, ref, mask=None):
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    if mask is not None:
        pred, ref = pred[mask], ref[mask]
    tp = (pred & ref).sum(); fp = (pred & ~ref).sum(); fn = (~pred & ref).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    print(f"  {name:48s} claims {pred.sum():4d} | ref-pos {ref.sum():4d} | precision {prec:.2f} recall {rec:.2f} "
          f"(base rate {ref.mean():.2f})")


def main():
    F = C.features(); rec = C.records()
    for model in ("base", "M"):
        for variant in ("clean",):
            P = C.load_preds(model, "image", variant)
            T = [strip_echo(p.get("reasoning") or "") for p in P]
            ids = [p["ecg_id"] for p in P]
            f = lambda k: np.array([np.nan if F[i][k] is None else F[i][k] for i in ids])  # noqa: E731
            hr, pr, qrs, ax, qtc = f("HR_Ventr_Global"), f("PR_Int_Global"), f("QRS_Dur_Global"), \
                f("R_AxisFrontal_Global"), f("QT_IntCorr_Global")
            lab = lambda c: np.array([c in C.truth(i) for i in ids])  # noqa: E731
            print(f"\n===== {model} reasoning, fold 9 {variant}, n={len(P)}")
            r = np.array([np.nan if last_rate(t) is None else last_rate(t) for t in T])
            v = ~np.isnan(r)
            print(f"  rate stated: {v.sum()}; MAE vs 12SL {np.nanmean(np.abs(r - hr)):.2f}; "
                  f"constant-72 MAE {np.nanmean(np.abs(72 - hr)):.2f}; corr {np.corrcoef(r[v & ~np.isnan(hr)], hr[v & ~np.isnan(hr)])[0,1]:.2f}; "
                  f"share stated==60 {np.mean(r[v] == 60):.2f}")
            fin = np.array([np.nan if p["heart_rate"] is None else p["heart_rate"] for p in P])
            print(f"  final HR MAE {np.nanmean(np.abs(fin - hr)):.2f}; final HR==0: {(fin == 0).sum()}")
            report("rate stated <60  vs 12SL HR<60", r < 60, hr < 60, v & ~np.isnan(hr))
            report("rate stated >100 vs 12SL HR>100", r > 100, hr > 100, v & ~np.isnan(hr))
            report("'irregular' vs AFIB label", [claim(t, r"irregular", r"\bnot |\bno ") for t in T], lab("AFIB"))
            report("'wide QRS'/'bundle branch' vs QRS>=120 ms", [claim(t, r"wide QRS|QRS (is )?(wide|broad)|bundle branch|RBBB|LBBB", r"\bnot |\bno ") for t in T], qrs >= 120, ~np.isnan(qrs))
            report("'PR prolonged'/'first-degree' vs PR>200 ms", [claim(t, r"PR (interval )?(is )?(prolonged|long)|first[- ]degree", r"\bnot |\bno ") for t in T], pr > 200, ~np.isnan(pr))
            report("'left axis deviation' vs axis < -30", [claim(t, r"left axis deviation|LAD\b", r"\bnot |\bno ") for t in T], ax < -30, ~np.isnan(ax))
            report("'LVH'/'hypertroph'/'high voltage' vs HYP label", [claim(t, r"LVH|hypertroph|high voltage", r"\bnot |\bno ") for t in T], lab("HYP"))
            report("'T inversion'/'ST depression' vs STTC label", [claim(t, r"T[- ]wave inversion|inverted T|T inversion|ST depression", r"\bnot |\bno ") for t in T], lab("STTC"))
            report("'Q wave' (pathologic) vs MI label", [claim(t, r"(pathologic|deep|significant) Q|Q waves? in", r"\bnot |\bno ") for t in T], lab("MI"))
            report("'QT prolonged' vs QTc>460", [claim(t, r"QTc? (is )?(prolonged|long)", r"\bnot |\bno ") for t in T], qtc > 460, ~np.isnan(qtc))


if __name__ == "__main__":
    main()
