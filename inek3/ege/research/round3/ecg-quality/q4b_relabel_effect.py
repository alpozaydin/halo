"""Q4b (POST HOC, fold 9): how the rhythm scores of the tuned model change if the reference labels follow the rate
(SR & 12SL HR<60 & 12SL says SBRAD -> SBRAD, not SR) and if SARRH counts as SR / records with no rhythm statement
are masked. Also SR+SBRAD co-labelling in PTB-XL.

Usage: python3 -I q4b_relabel_effect.py
"""
from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import PTBXL_META, RHYTHMS, joined, records_by_id  # noqa: E402
from q3_rare import balanced  # noqa: E402
from q4_sr_labels import twelve_sl  # noqa: E402

recs = records_by_id()
sl = twelve_sl()
codes = {}
with open(PTBXL_META / "ptbxl_database.csv", newline="") as f:
    for row in csv.DictReader(f):
        codes[int(row["ecg_id"])] = set(ast.literal_eval(row["scp_codes"]))
print("PTB-XL records with SR and SBRAD together:", sum({"SR", "SBRAD"} <= c for c in codes.values()),
      "| SR and STACH:", sum({"SR", "STACH"} <= c for c in codes.values()),
      "| SR and AFIB:", sum({"SR", "AFIB"} <= c for c in codes.values()))


def relabel(eid):
    """Rate-consistent rhythm set. Returns None to mask (no rhythm statement at all)."""
    r = recs[eid]
    rh = set(r.rhythms)
    c = codes[eid]
    if "SR" in rh and r.heart_rate < 60 and sl.get(eid, set()) & {"SBRAD", "MSBRAD"}:
        rh = (rh - {"SR"}) | {"SBRAD"}
    if "SR" in rh and r.heart_rate > 100 and "STACH" in sl.get(eid, set()):
        rh = (rh - {"SR"}) | {"STACH"}
    if not rh:
        if "SARRH" in c:
            rh = {"SR"}
        elif not (c & {"SVARR", "SVTAC", "AFLT", "BIGU", "PSVT", "PACE", "TRIGU"}):
            return None
    return rh


for variant in ("clean", "photo"):
    pairs = joined("tuned", "image", variant)
    for label_name, lab in (("PTB-XL as is", lambda a: set(a["rhythms"])), ("rate-consistent + masked", lambda a: relabel(a["ecg_id"]))):
        rows = [(lab(a), a, p) for a, p in pairs]
        rows = [x for x in rows if x[0] is not None]
        # per-class sens/spec at model's own yes/no
        out = []
        for n in RHYTHMS:
            t = np.array([n in x[0] for x in rows]); d = np.array([bool(x[2]["statements"][n]) for x in rows])
            out.append(f"{n} pos={t.sum()} sens={(t & d).sum() / max(t.sum(), 1):.2f} spec={(~t & ~d).sum() / max((~t).sum(), 1):.2f}")
        print(f"\n{variant} / {label_name}: n={len(rows)} | " + "; ".join(out))
        single = [x for x in rows if len(x[0]) == 1]
        truth = [next(iter(x[0])) for x in single]
        def alp(p):
            s = [p["statement_probs"][n] for n in RHYTHMS]
            return RHYTHMS[int(np.argmax(s))]
        def hr(p):
            if p["statements"]["AFIB"]:
                return "AFIB"
            h = p["heart_rate"]
            return "STACH" if h > 100 else "SBRAD" if h < 60 else "SR"
        for name, fn in (("argmax P(yes) (Alp)", alp), ("POST HOC AFIB line + own HR", hr)):
            b, per = balanced([fn(x[2]) for x in single], truth)
            print(f"   D7 rhythm {name:28s} n={len(single)} balanced={b:.3f} " + " ".join(f"{c}={v:.2f}" for c, v in per.items())
                  + "  counts " + str({c: truth.count(c) for c in RHYTHMS}))
