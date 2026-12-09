"""L5: (1) gate-D7 rhythm balanced accuracy for R under Alp's argmax rule and the 'AFIB line, then own HR' rule
(PTB-XL labels and the patched rate-consistent labels); (2) what R answers on the AFIB positives it misses, and the
12SL rate / RVR of those; (3) per-class Gate-1 table for R: own lines vs HR-derived STACH/SBRAD.
Usage: python3 -I l5_gate_and_afib.py
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import common4 as c  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("patched_labels", HERE / "patch/inek3/ecg/labels.py")
PL = importlib.util.module_from_spec(_spec)
sys.modules["patched_labels"] = PL
_spec.loader.exec_module(PL)  # the patched labels.py (Q's loader already imported the snapshot's as inek3.ecg.labels)
rate_consistent_rhythms, EcgRecord = PL.rate_consistent_rhythms, PL.EcgRecord

recs = c.records_by_id()
codes = c.scp_codes()
sl = c.twelve_sl()


def rate_label(eid):
    r = recs[eid]
    rr = EcgRecord(**{**{k: getattr(r, k) for k in r.__dataclass_fields__}, "scp_codes": frozenset(codes[eid])})
    return rate_consistent_rhythms(rr, frozenset(sl.get(eid, set())))


def bal(pred, truth):
    cl = sorted(set(truth))
    per = {k: np.mean([p == k for p, t in zip(pred, truth) if t == k]) for k in cl}
    return np.mean(list(per.values())), per


def argmax_rule(p):
    s = [p["statement_probs"][n] for n in c.RHYTHMS]
    return c.RHYTHMS[int(np.argmax(s))]


def hr_rule(p, lo=60, hi=100):
    if p["statements"]["AFIB"]:
        return "AFIB"
    h = p["heart_rate"]
    return "STACH" if h > hi else "SBRAD" if h < lo else "SR"


for m in ("R", "pilot"):
    for v in ("clean", "photo"):
        pairs = c.joined(m, "image", v)
        for lname, lab in (("PTB-XL", lambda a: set(a["rhythms"])), ("rate-consistent", lambda a: rate_label(a["ecg_id"]))):
            rows = [(lab(a), p) for a, p in pairs]
            rows = [(t, p) for t, p in rows if t is not None and len(t) == 1]
            truth = [next(iter(t)) for t, _ in rows]
            out = [f"== {m} {v} {lname} single-rhythm n={len(rows)} {dict(collections.Counter(truth))}"]
            for name, fn in (("argmax P(yes)", argmax_rule), ("AFIB line, own HR >100/<60", hr_rule),
                             ("AFIB line, own HR >=100/<=60", lambda p: hr_rule(p, 60.5, 99.5))):
                b, per = bal([fn(p) for _, p in rows], truth)
                out.append(f"   {name:30s} balanced={b:.3f} " + " ".join(f"{k}={x:.2f}" for k, x in per.items()))
            print("\n".join(out))

print("\n== R clean: the true AFIB rows (PTB-XL), what R says ==")
pairs = c.joined("R", "image", "clean")
for a, p in pairs:
    if "AFIB" in a["rhythms"]:
        s = p["statements"]
        yes = [n for n in c.RHYTHMS if s[n]]
        print(f"  ecg {a['ecg_id']:5d} 12SL HR {a['heart_rate']:5.0f} read {p['heart_rate']:5.0f} R rhythm yes={yes} "
              f"P(AFIB)={p['statement_probs']['AFIB']:.3f} 12SL={sorted(sl.get(a['ecg_id'], set()) & {'AFIB', 'FLUT', 'RVR', 'SVR', 'NSR', 'SRTH', 'SAR', 'PAC', 'IRREG', 'ABER'})}")
