"""Follow-ups after review: (1) paired patient bootstrap of tuned-minus-base DECISION AUROC (= (sens+spec)/2) per
class and macro, clean image run 1; (2) per-class recalls of the POST HOC split-half multiplier rule; (3) prevalence
in folds 1-8 under the rate-consistent relabel (q4b_relabel_effect.relabel) and the no-statement count in folds 1-8;
(4) fold-9 eligible AFIB / CD counts.  Usage: python3 -I q8_followups.py
"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
from common import RHYTHMS, STATEMENTS, SUPERCLASSES, alp_metrics, joined, records_by_id  # noqa: E402
from q3_rare import balanced, fit_weights, gate_rows, rule_scaled, split_half  # noqa: E402

# (1)
B = joined("base"); T_ = joined("tuned")
assert [a["ecg_id"] for a, _ in B] == [a["ecg_id"] for a, _ in T_]
groups = np.array([a["patient_id"] for a, _ in B])
Y = np.array([[n in set(a["rhythms"]) | set(a["superclasses"]) for n in STATEMENTS] for a, _ in B], int)
Db = np.array([[float(bool(p["statements"][n])) for n in STATEMENTS] for _, p in B])
Dt = np.array([[float(bool(p["statements"][n])) for n in STATEMENTS] for _, p in T_])
print("== (1) decision AUROC, tuned minus base, paired patient bootstrap (2,000), clean run 1 ==")
for name, cols in [(n, [STATEMENTS.index(n)]) for n in STATEMENTS] + [("macro rhythm", [STATEMENTS.index(c) for c in RHYTHMS]),
                                                                      ("macro superclass", [STATEMENTS.index(c) for c in SUPERCLASSES])]:
    fa = lambda idx, c=cols: alp_metrics.macro_auroc(Y[np.ix_(idx, c)], Db[np.ix_(idx, c)])
    fb = lambda idx, c=cols: alp_metrics.macro_auroc(Y[np.ix_(idx, c)], Dt[np.ix_(idx, c)])
    r = alp_metrics.paired_cluster_bootstrap(fa, fb, groups, n_boot=2000)
    print(f"  {name:17s} base {r['estimate_a']:.3f} tuned {r['estimate_b']:.3f} diff {r['diff']:+.3f} "
          f"[{r['diff_low']:+.3f}, {r['diff_high']:+.3f}] p={r['p_two_sided']:.3f}")
# (2)
grid = [1, 2, 5, 10, 20, 50, 100, 300, 1000, 3000, 10000]
for variant in ("clean", "photo"):
    rows = gate_rows("tuned", variant); pers = []
    for seed in range(5):
        A, Bh = split_half(rows, seed)
        for fit, test in ((A, Bh), (Bh, A)):
            w = fit_weights(fit, grid)
            pers.append(balanced([rule_scaled(r, w) for r in test], [r["truth"] for r in test])[1])
    print(f"== (2) multiplier rule {variant}: held-out per-class recall " +
          " ".join(f"{c}={np.nanmean([p.get(c, np.nan) for p in pers]):.2f}" for c in RHYTHMS))
# (3)
from q4b_relabel_effect import relabel  # noqa: E402  (prints its own header lines on import)
recs = records_by_id()
tr = [r for r in recs.values() if r.fold <= 8 and r.superclasses and r.heart_rate is not None]
lab = [relabel(r.ecg_id) for r in tr]
kept = [x for x in lab if x is not None]
print(f"\n== (3) folds 1-8 eligible {len(tr)}: dropped (no rhythm statement) {len(tr) - len(kept)} "
      f"({(len(tr) - len(kept)) / len(tr):.1%}); relabelled prevalence over {len(kept)}: " +
      " ".join(f"{c}={sum(c in x for x in kept)} ({sum(c in x for x in kept) / len(kept):.1%})" for c in RHYTHMS))
# (4)
f9 = [r for r in recs.values() if r.fold == 9 and r.superclasses and r.heart_rate is not None]
print(f"== (4) fold-9 eligible {len(f9)}: AFIB {sum('AFIB' in r.rhythms for r in f9)}, CD {sum('CD' in r.superclasses for r in f9)}, "
      f"STACH {sum('STACH' in r.rhythms for r in f9)}, HYP {sum('HYP' in r.superclasses for r in f9)}")
