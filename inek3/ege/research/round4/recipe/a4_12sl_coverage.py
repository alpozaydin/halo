"""A4: can a 12SL-grounded analysis turn be built for every training row? Coverage of 12SL global features and
statements on folds 1-10, and how 12SL machine statements agree with the PTB-XL target labels (the analysis must not
contradict the answer it precedes). Usage: python3 -I a4_12sl_coverage.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rc_common as C  # noqa: E402

rec, F, S = C.records(), C.features(), C.statements_12sl()
need = ("HR_Ventr_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_IntCorr_Global", "R_AxisFrontal_Global")
for folds, name in ((range(1, 9), "train folds 1-8"), ((9,), "fold 9"), ((10,), "fold 10")):
    ids = [i for i, r in rec.items() if r.fold in folds and r.superclasses]
    have_f = Counter(k for i in ids for k in need if i in F and F[i][k] is not None)
    print(f"{name}: {len(ids)} records with a superclass; 12SL statements present {sum(i in S for i in ids)}; "
          + " ".join(f"{k.split('_')[0]}_{k.split('_')[1]}={have_f[k]}" for k in need))
# 12SL statement vocabulary most common on train folds, and rhythm agreement with PTB-XL labels
ids = [i for i, r in rec.items() if r.fold in range(1, 9) and r.superclasses and i in S]
cnt = Counter(s for i in ids for s in S[i])
print("top 12SL statements (train):", cnt.most_common(40))
pairs = {"SR": ("NSR", "SR"), "AFIB": ("AFIB",), "STACH": ("STACH",), "SBRAD": ("SBRAD",)}
for lab, codes in pairs.items():
    t = [lab in C.truth(i) for i in ids]
    m = [any(c in S[i] for c in codes) for i in ids]
    tp = sum(a and b for a, b in zip(t, m)); fn = sum(a and not b for a, b in zip(t, m)); fp = sum(b and not a for a, b in zip(t, m))
    print(f"{lab}: PTB-XL pos {sum(t)}, 12SL {codes} pos {sum(m)}, both {tp}, PTB-XL only {fn}, 12SL only {fp}")
