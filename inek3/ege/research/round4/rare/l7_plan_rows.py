"""L7: (1) explicit per-group repeat factors for the full run on folds 1-8 under the rate-consistent rule, with
AFIB split by rate (R detects AFIB at <90 bpm 1/18 vs >=90 6/12, l6): rows added and resulting shares;
(2) a fold-9 'rare slice' for Gate decisions: all fold-9 eligible positives of AFIB/STACH/SBRAD/HYP (both label sets),
with Wilson half-widths vs the current 500-record val. Usage: python3 -I l7_plan_rows.py
"""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "patch"))
from inek3.ecg import labels as L  # noqa: E402

B = Path("~/Developer/halo-competition-backup")
hr = L.load_heart_rates(B / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
recs = [r for r in L.load_records(B / "dl-ptbxl-meta", hr) if r.superclasses and r.heart_rate is not None]
sl = L.load_12sl_statements(B / "dl-ptbxlplus/12sl_statements.csv")
tr = L.relabel_rhythms([r for r in recs if r.fold <= 8], sl)


def groups(r):
    g = set()
    if "AFIB" in r.rhythms:
        g.add("AFIB<=100" if round(r.heart_rate) <= 100 else "AFIB>100")
    if "STACH" in r.rhythms:
        g.add("STACH")
    if round(r.heart_rate) > 105 and "AFIB" not in r.rhythms:
        g.add("HR>105 non-AF")
    if "HYP" in r.superclasses:
        g.add("HYP")
    if "SBRAD" in r.rhythms and round(r.heart_rate) < 50:
        g.add("HR<50")
    return g


PLANS = {
    "A (RFS t=0.15 equivalent)": {"AFIB<=100": 1.5, "AFIB>100": 1.5, "STACH": 1.9, "HR>105 non-AF": 1.9, "HYP": 1.1, "HR<50": 1.0},
    "B (recommended)": {"AFIB<=100": 2.0, "AFIB>100": 1.3, "STACH": 2.0, "HR>105 non-AF": 1.5, "HYP": 1.5, "HR<50": 1.5},
    "C (aggressive)": {"AFIB<=100": 3.0, "AFIB>100": 1.5, "STACH": 2.5, "HR>105 non-AF": 2.0, "HYP": 2.0, "HR<50": 2.0},
}
print(f"folds 1-8 rate-consistent rows: {len(tr)}; group sizes: " + ", ".join(
    f"{g}={sum(g in groups(r) for r in tr)}" for g in PLANS["B (recommended)"]))
for name, fac in PLANS.items():
    rng = random.Random(0)
    total = 0
    cnt = {k: 0 for k in ("AFIB", "STACH", "SBRAD", "HYP", "SR", "NORM", "MI", "CD", "STTC")}
    for r in tr:
        x = max([1.0] + [fac[g] for g in groups(r)])
        k = int(x) + (1 if rng.random() < x - int(x) else 0)
        total += k
        for c in cnt:
            if c in (r.rhythms | r.superclasses):
                cnt[c] += k
    print(f"  plan {name}: rows {total} (+{total - len(tr)}, +{(total - len(tr)) / len(tr):.1%}; +{(total - len(tr)) * 1.10 / 3600:.2f} h,"
          f" ~${(total - len(tr)) * 1.10 / 3600 * 7.49:.1f} at 1.10 s/row, $7.49/h) | " +
          " ".join(f"{c} {v / total:.1%}" for c, v in cnt.items()))

f9 = [r for r in recs if r.fold == 9]
f9r = {r.ecg_id: r for r in L.relabel_rhythms(f9, sl)}
val = set(int(x) for x in (Path("~/Developer/halo-competition/research/deep/r3/ecg-quality/pilot_val_ids.txt")).read_text().split())


def hw(n, p=0.3):
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")


print("\nfold-9 rare slice (eligible fold 9; positives under PTB-XL / rate-consistent labels):")
pos_ids = set()
for c in ("AFIB", "STACH", "SBRAD", "HYP"):
    a = [r for r in f9 if c in (r.rhythms | r.superclasses)]
    b = [r for r in f9r.values() if c in (r.rhythms | r.superclasses)]
    pos_ids |= {r.ecg_id for r in a} | {r.ecg_id for r in b}
    inval = sum(r.ecg_id in val for r in a)
    print(f"  {c:5s} PTB-XL {len(a):4d} (in the 500: {inval}, +/-{hw(inval):.2f} at p=0.3) | rate {len(b):4d} (+/-{hw(len(b)):.2f}); "
          f"PTB-XL slice +/-{hw(len(a)):.2f}")
new = pos_ids - val
print(f"  union of positives: {len(pos_ids)}; not already in the 500: {len(new)}; patients: "
      f"{len({r.patient_id for r in f9 if r.ecg_id in pos_ids})}")
print(f"  predict cost for the {len(new)} new records x clean only, per model: about {len(new) / 500 * 0.75:.2f} USD "
      f"[estimate: the tuned predict pass of 500 x 2 variants + controls cost ~$1.5 (Q, README)]")

# consistency check with the patched build_dataset.repeat_factor (expected extra copies, no coin)
from inek3.ecg.build_dataset import repeat_factor  # noqa: E402
fac = PLANS["B (recommended)"]
mism = sum(1 for r in tr if max([1.0] + [fac[g] for g in groups(r)]) != repeat_factor(r))
print(f"\nplan B vs patched repeat_factor: records with different factor: {mism}; expected extra copies "
      f"(no coin): {sum(repeat_factor(r) - 1 for r in tr):.0f}")
