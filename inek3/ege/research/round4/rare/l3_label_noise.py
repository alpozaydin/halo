"""L3: label noise for the rare classes. For PTB-XL positives of AFIB, STACH, SBRAD and HYP, how often does the GE
12SL machine read (PTB-XL+ 12sl_statements.csv) agree? Broken down by PTB-XL code, by the PTB-XL likelihood value,
for fold-9 val (500), fold 9 eligible, fold 10 eligible and folds 1-8 eligible. Then R's sensitivity on fold-9 val
positives split by 12SL agreement (does R miss mainly the positives the machine also does not see?).
Usage: python3 -I l3_label_noise.py
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common4 as c  # noqa: E402

AGREE = {
    "AFIB": {"AFIB"},
    "STACH": {"STACH"},
    "SBRAD": {"SBRAD", "MSBRAD"},
    # strict: statements that name ventricular hypertrophy or atrial enlargement; voltage-only criteria separately
    "HYP": {"LVH", "LVH2", "RVH", "BIVH", "RVE+", "LAE", "RAE", "BAE"},
}
HYP_VOLT = {"LVH3", "QRSV", "SOKOLYON", "CORNPROD"}
recs = c.records_by_id()
sl = c.twelve_sl()
codes = c.scp_codes()
with open(c.PTBXL_META / "scp_statements.csv", newline="") as f:
    rows = list(csv.DictReader(f))
DIAG = {r[""]: r["diagnostic_class"] for r in rows if r["diagnostic"] == "1.0"}
HYP_CODES = sorted(k for k, v in DIAG.items() if v == "HYP")
print("PTB-XL HYP codes:", HYP_CODES)


def pos(r, cls):
    return cls in (r.rhythms | r.superclasses)


def pools():
    el = [r for r in recs.values() if r.superclasses and r.heart_rate is not None]
    return {
        "fold-9 val 500": [recs[i] for i in c.VAL_IDS],
        "fold 9 eligible": [r for r in el if r.fold == 9],
        "fold 10 eligible": [r for r in el if r.fold == 10],
        "folds 1-8 eligible": [r for r in el if r.fold <= 8],
    }


def agree(r, cls, broad=False):
    s = sl.get(r.ecg_id, set())
    a = AGREE[cls] | (HYP_VOLT if broad and cls == "HYP" else set())
    return bool(s & a)


def main():
    for name, pool in pools().items():
        print(f"\n== {name} (n={len(pool)}, with 12SL: {sum(r.ecg_id in sl for r in pool)})")
        for cls in ("AFIB", "STACH", "SBRAD", "HYP"):
            P = [r for r in pool if pos(r, cls)]
            N = [r for r in pool if not pos(r, cls)]
            a = sum(agree(r, cls) for r in P)
            fpn = sum(agree(r, cls) for r in N)
            line = (f"  {cls:5s} PTB-XL pos {len(P):5d}; 12SL agrees {a} ({a / max(len(P), 1):.1%}); "
                    f"12SL says {cls} on PTB-XL negatives {fpn} ({fpn / max(len(N), 1):.1%})")
            if cls == "HYP":
                ab = sum(agree(r, cls, True) for r in P)
                fb = sum(agree(r, cls, True) for r in N)
                line += f" | incl. voltage-only criteria: agrees {ab} ({ab / max(len(P), 1):.1%}), on negatives {fb} ({fb / max(len(N), 1):.1%})"
            if cls == "SBRAD":
                line += f" | PTB-XL SBRAD with 12SL HR>=60: {sum(r.heart_rate >= 60 for r in P)}"
            if cls == "STACH":
                line += f" | PTB-XL STACH with 12SL HR<=100: {sum(r.heart_rate <= 100 for r in P)}"
            print(line)
        # HYP by PTB-XL code and likelihood
        hp = [r for r in pool if pos(r, "HYP")]
        byc = collections.Counter()
        byl = collections.Counter()
        for r in hp:
            for k, v in codes[r.ecg_id].items():
                if k in HYP_CODES:
                    byc[k] += 1
                    byl[(k, v)] += 1
        print(f"  HYP positives by PTB-XL code: {dict(byc.most_common())}")
        print(f"  HYP (code, likelihood): {sorted(byl.items())}")
        # max HYP likelihood per record
        mx = collections.Counter(max(v for k, v in codes[r.ecg_id].items() if k in HYP_CODES) for r in hp)
        print(f"  HYP records by max HYP-code likelihood: {sorted(mx.items())}")
        for cls in ("AFIB", "STACH", "SBRAD"):
            lk = collections.Counter(codes[r.ecg_id].get(cls) for r in pool if pos(r, cls))
            print(f"  {cls} likelihood values: {sorted(lk.items(), key=lambda x: str(x[0]))}")

    # R sensitivity split by 12SL agreement, fold-9 val
    for m in ("R", "pilot"):
        for v in ("clean", "photo"):
            pairs = c.joined(m, "image", v)
            print(f"\n== {m} {v}: sensitivity on PTB-XL positives split by 12SL agreement (own lines; STACH/SBRAD also from own HR)")
            for cls in ("AFIB", "STACH", "SBRAD", "HYP"):
                rr = [(recs[a["ecg_id"]], p) for a, p in pairs if pos(recs[a["ecg_id"]], cls)]
                for lab, sub in (("12SL agrees", [x for x in rr if agree(x[0], cls)]),
                                 ("12SL disagrees", [x for x in rr if not agree(x[0], cls)])):
                    k = sum(bool(p["statements"][cls]) for _, p in sub)
                    extra = ""
                    if cls == "STACH":
                        extra = f"; HR>100 {sum(p['heart_rate'] > 100 for _, p in sub)}"
                    if cls == "SBRAD":
                        extra = f"; HR<60 {sum(p['heart_rate'] < 60 for _, p in sub)}"
                    if cls == "HYP":
                        P = [p["statement_probs"]["HYP"] for _, p in sub]
                        extra = f"; median P(yes) {np.median(P) if P else float('nan'):.3f}"
                    print(f"  {cls:5s} {lab:15s} n={len(sub):3d} line yes {k}{extra}")
            # HYP specificity side: 12SL LVH on PTB-XL HYP-negatives and R's yes-rate there
            neg = [(recs[a["ecg_id"]], p) for a, p in pairs if not pos(recs[a["ecg_id"]], "HYP")]
            s_ag = [x for x in neg if agree(x[0], "HYP")]
            print(f"  HYP negatives where 12SL says HYP: n={len(s_ag)}, R yes {sum(bool(p['statements']['HYP']) for _, p in s_ag)}, "
                  f"median P {np.median([p['statement_probs']['HYP'] for _, p in s_ag]):.3f}; other negatives median P "
                  f"{np.median([p['statement_probs']['HYP'] for x, p in neg if not agree(x, 'HYP')]):.3f}")


if __name__ == "__main__":
    main()
