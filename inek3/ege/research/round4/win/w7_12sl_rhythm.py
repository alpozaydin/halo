"""Agent W r4: GE 12SL (PTB-XL+ 12sl_statements.csv, a commercial algorithm reading the raw SIGNAL) as a rhythm reference
on the same fold-9 rows (n=500) and the fold-10 pool, scored against PTB-XL labels like our model. Mapping:
SR <- NSR|SRTH, SBRAD <- SBRAD, STACH <- STACH, AFIB <- AFIB. Not like for like (signal, not image). Read-only."""
import ast, csv, json, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r4/win")
from w1_noise_ci import load
import common
from common import alp_metrics
MAP = {"SR": {"NSR", "SRTH"}, "SBRAD": {"SBRAD"}, "STACH": {"STACH"}, "AFIB": {"AFIB"}}
st = {int(r["ecg_id"]): set(ast.literal_eval(r["statements"])) for r in csv.DictReader(open("~/Developer/halo-competition-backup/dl-ptbxlplus/12sl_statements.csv"))}
def score(ids, label):
    T = np.array([[c in common.records_by_id()[i].rhythms for c in MAP] for i in ids], int)
    D = np.array([[bool(st.get(i, set()) & MAP[c]) for c in MAP] for i in ids], int)
    out = []
    for j, c in enumerate(MAP):
        r = alp_metrics.binary_rates(T[:, j], D[:, j])
        out.append(f"{c} sens {r['sensitivity']:.2f} spec {r['specificity']:.2f} (pos {T[:, j].sum()})")
    print(f"{label}: rhythm macro-F1 {alp_metrics.macro_f1(T, D):.3f} | decision macro-AUROC {alp_metrics.macro_auroc(T, D.astype(float)):.3f} | " + "; ".join(out))
ids9 = sorted(p["ecg_id"] for p in load("R") if p["condition"] == "image" and p["variant"] == "clean")
print("12SL coverage fold9:", sum(i in st for i in ids9), "/", len(ids9))
score(ids9, "12SL on fold-9 eval rows (n=500)")
probe = {json.loads(l)["ecg_id"] for l in open("~/Developer/halo-competition/team-repos/inek3-halo/exp/ecg-baseline/run1/items.jsonl") if l.strip()}
demo = {14170, 14937, 318, 5826, 5915, 892}
pool = sorted(r.ecg_id for r in common.records_by_id().values() if r.fold == 10 and r.superclasses and r.heart_rate is not None and r.ecg_id not in probe | demo)
score(pool, f"12SL on fold-10 pool (n={len(pool)})")
