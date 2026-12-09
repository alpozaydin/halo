"""L8: does the rhythm line pull the HR line? R was trained on labels that are already nearly rate-consistent at the
100-bpm boundary (few SR > 100, few STACH <= 100). If the lines written BEFORE the HR line pull HR toward their own
range, rows near 100 bpm where R wrote SR should read <= 100, and rows where it wrote STACH should read > 100,
regardless of the true rate, with a pile-up at 99/100. Compare with the low boundary (60), where R's training labels
were NOT consistent (SR down to ~50). Also: base vs R under both label sets (D7-style per-class sensitivity).
Usage: python3 -I l8_boundary_pull.py
"""
import collections
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import common4 as c  # noqa: E402

for m in ("R", "pilot"):
    for v in ("clean", "photo"):
        pairs = c.joined(m, "image", v)
        print(f"\n== {m} {v}: rows with 12SL HR in [96, 110]")
        rows = [(a, p) for a, p in pairs if 96 <= a["heart_rate"] <= 110]
        by = collections.defaultdict(list)
        for a, p in rows:
            s = p["statements"]
            line = "AFIB" if s["AFIB"] else "STACH" if s["STACH"] else "SR" if s["SR"] else "other"
            by[line].append((a["heart_rate"], p["heart_rate"]))
        for line, xs in sorted(by.items()):
            t = np.array([x[0] for x in xs]); r = np.array([x[1] for x in xs])
            print(f"  wrote {line:5s} n={len(xs):2d} true mean {t.mean():6.1f} read mean {r.mean():6.1f} error {np.mean(r - t):+5.1f} | "
                  f"true>100: {(t > 100.5).sum()}, of them read <=100: {((t > 100.5) & (r <= 100)).sum()} | "
                  f"true<=100: {(t <= 100.5).sum()}, of them read >100: {((t <= 100.5) & (r > 100)).sum()}")
        reads = collections.Counter(int(p["heart_rate"]) for a, p in rows)
        print(f"  read values (all rows in band): {sorted(reads.items())}")
        # low boundary: rows with 12SL HR in [54, 66]
        lo = [(a, p) for a, p in pairs if 54 <= a["heart_rate"] <= 66]
        reads = collections.Counter(int(p["heart_rate"]) for a, p in lo)
        print(f"  low band [54,66] n={len(lo)} read values: {sorted(reads.items())}")
        err = np.array([p["heart_rate"] - a["heart_rate"] for a, p in lo])
        print(f"  low band error mean {err.mean():+.2f}; true<59.5 read >=60: "
              f"{sum(1 for a, p in lo if a['heart_rate'] < 59.5 and p['heart_rate'] >= 60)} of {sum(1 for a, p in lo if a['heart_rate'] < 59.5)}")

# base vs R under both label sets
spec = importlib.util.spec_from_file_location("patched_labels", HERE / "patch/inek3/ecg/labels.py")
PL = importlib.util.module_from_spec(spec); sys.modules["patched_labels"] = PL; spec.loader.exec_module(PL)
recs, codes, sl = c.records_by_id(), c.scp_codes(), c.twelve_sl()


def rate_label(eid):
    r = recs[eid]
    rr = PL.EcgRecord(**{**{k: getattr(r, k) for k in r.__dataclass_fields__}, "scp_codes": frozenset(codes[eid])})
    return PL.rate_consistent_rhythms(rr, frozenset(sl.get(eid, set())))


print("\n== per-class sensitivity / specificity (own lines), base vs R, both label sets, clean ==")
base_runs = {"base run 1": c.joined("base", "image", "clean"),
             "base run 2": sorted(((c.truth_row(p["image_from_ecg_id"]), p) for p in c.load_preds("base")
                                   if p["condition"] == "shuffled" and p["variant"] == "clean"), key=lambda x: x[0]["ecg_id"])}
assert [a["ecg_id"] for a, _ in base_runs["base run 1"]] == [a["ecg_id"] for a, _ in base_runs["base run 2"]]
print("  (base run 2 = the 'shuffled' condition re-keyed to its source image via image_from_ecg_id; Q (r3 q5) showed "
      "those requests are byte-identical to the image ones; ids checked equal)")
models = {**base_runs, "R": c.joined("R", "image", "clean")}
for name, pairs in models.items():
    for lname, lab in (("PTB-XL", lambda a: set(a["rhythms"])), ("rate", lambda a: rate_label(a["ecg_id"]))):
        rows = [(lab(a), p) for a, p in pairs]
        rows = [(t, p) for t, p in rows if t is not None]
        out = []
        for n in c.RHYTHMS:
            t = np.array([n in x[0] for x in rows]); d = np.array([bool(x[1]["statements"][n]) for x in rows])
            out.append(f"{n} {(t & d).sum()}/{t.sum()}={(t & d).sum() / max(t.sum(), 1):.2f} sp {(~t & ~d).sum() / max((~t).sum(), 1):.2f}")
        print(f"  {name:10s} {lname:6s} n={len(rows)}: " + "; ".join(out))
