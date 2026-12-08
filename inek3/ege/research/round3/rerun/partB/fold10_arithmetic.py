"""Fold-10 arithmetic for the jury rerun: frozen eval vs reserved fresh pool vs demo gallery.

    python3 fold10_arithmetic.py            # stdlib only; prints the counts quoted in FINDINGS.md

Inputs (read-only): PTB-XL 1.0.3 metadata (ptbxl_database.csv, scp_statements.csv), PTB-XL+ 1.0.1 12SL features,
the 286/300 records probed on Dec 7 (team-repos/inek3-halo/exp/ecg-baseline/run1/items.jsonl) and the demo gallery
(research/deep/r2-demo/gallery/gallery.json). Labels follow Alp's labels.py:68-93 (any likelihood counts) and the
eligibility of build_dataset.py:35-50 (a record needs >=1 diagnostic superclass).
"""
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
ROOT = HOME / "Developer/halo-competition"
META = HOME / "Developer/halo-competition-backup/dl-ptbxl-meta"
PLUS = HOME / "Developer/halo-competition-backup/dl-ptbxlplus/12sl_features.csv"
PROBED = ROOT / "team-repos/inek3-halo/exp/ecg-baseline/run1/items.jsonl"
GALLERY = ROOT / "research/deep/r2-demo/gallery/gallery.json"

diag = {}
with open(META / "scp_statements.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["diagnostic"] == "1.0":
            diag[r[""]] = r["diagnostic_class"]

recs = []
with open(META / "ptbxl_database.csv", newline="") as f:
    for r in csv.DictReader(f):
        codes = ast.literal_eval(r["scp_codes"])
        recs.append({"ecg_id": int(r["ecg_id"]), "patient": int(float(r["patient_id"])), "fold": int(r["strat_fold"]),
                     "sup": {diag[c] for c in codes if c in diag}, "codes": set(codes)})
hr = {}
with open(PLUS, newline="") as f:
    for r in csv.DictReader(f):
        for col in ("HR__Global", "HR_Ventr_Global"):
            v = r.get(col, "").strip()
            if v:
                hr.setdefault(col, {})[int(float(r["ecg_id"]))] = float(v)

print(f"PTB-XL records: {len(recs)}; folds: {dict(sorted(Counter(r['fold'] for r in recs).items()))}")
pat_folds = defaultdict(set)
for r in recs:
    pat_folds[r["patient"]].add(r["fold"])
cross = sum(1 for s in pat_folds.values() if len(s) > 1)
p10 = {r["patient"] for r in recs if r["fold"] == 10}
p9 = {r["patient"] for r in recs if r["fold"] == 9}
p18 = {r["patient"] for r in recs if r["fold"] <= 8}
print(f"patients in >1 fold: {cross}; fold-10 patients {len(p10)}, also in folds 1-8: {len(p10 & p18)}, "
      f"also in fold 9: {len(p10 & p9)}")
f10 = [r for r in recs if r["fold"] == 10]
elig = [r for r in f10 if r["sup"]]
recs_per_pat = Counter(r["patient"] for r in elig)
print(f"fold 10: {len(f10)} records, {len(elig)} eligible (>=1 superclass), {len(f10) - len(elig)} without one; "
      f"eligible patients {len(recs_per_pat)}, patients with >1 eligible record {sum(1 for c in recs_per_pat.values() if c > 1)} "
      f"({sum(c for c in recs_per_pat.values() if c > 1)} records)")

probed = set()
for line in PROBED.read_text().splitlines():
    if line.strip():
        probed.add(int(json.loads(line)["ecg_id"]))
by_id = {r["ecg_id"]: r for r in recs}
pf = Counter(by_id[i]["fold"] for i in probed)
pe = sum(1 for i in probed if by_id[i]["fold"] == 10 and by_id[i]["sup"])
print(f"Dec 7 probe: {len(probed)} distinct ecg_ids (items.jsonl rows {sum(1 for l in PROBED.read_text().splitlines() if l.strip())}); "
      f"folds {dict(pf)}; eligible fold-10 among them {pe}")
g = json.loads(GALLERY.read_text())
gal = {it["ecg_id"] for it in g["items"] if it.get("ecg_id") is not None}
print(f"demo gallery: {len(gal)} distinct fold-10 records {sorted(gal)}; probed among them {len(gal & probed)}; "
      f"eligible {sum(1 for i in gal if by_id[i]['sup'])}")

unprobed = [r for r in elig if r["ecg_id"] not in probed]
print(f"eligible fold-10 not probed: {len(unprobed)} (EVAL-PLAN.md:22 'about 1,900'); minus gallery: "
      f"{len([r for r in unprobed if r['ecg_id'] not in gal])}")

# SR with HR < 60 (the claim checked: '~2,551 across PTB-XL', '261 in fold 10').
for col, m in hr.items():
    sr_all = [r for r in recs if "SR" in r["codes"] and r["ecg_id"] in m]
    lo_all = [r for r in sr_all if m[r["ecg_id"]] < 60]
    sb_all = [r for r in recs if "SBRAD" in r["codes"]]
    sr10 = [r for r in sr_all if r["fold"] == 10]
    lo10 = [r for r in sr10 if m[r["ecg_id"]] < 60]
    lo10e = [r for r in lo10 if r["sup"]]
    print(f"{col}: SR with HR<60: {len(lo_all)} of {len(sr_all)} SR (all folds); SBRAD records {len(sb_all)}; "
          f"fold 10: {len(lo10)} of {len(sr10)} SR ({len(lo10e)} eligible)")


# Proposed split: patient-grouped, seeded hash, inside the eligible unprobed fold-10 pool minus the gallery.
def h(pid, salt="inek3-fold10-v1"):
    return hashlib.sha256(f"{salt}|{pid}".encode()).hexdigest()


pool = [r for r in unprobed if r["ecg_id"] not in gal]
pats = sorted({r["patient"] for r in pool}, key=h)
# Fresh pool takes ~25% of patients (whole patients), the frozen eval the rest.
cut = round(0.25 * len(pats))
fresh_p = set(pats[:cut])
fresh = [r for r in pool if r["patient"] in fresh_p]
frozen = [r for r in pool if r["patient"] not in fresh_p]
sup_c = lambda rs: dict(Counter(s for r in rs for s in r["sup"]).most_common())  # noqa: E731
rhy_c = lambda rs: {k: sum(1 for r in rs if k in r["codes"]) for k in ("SR", "AFIB", "STACH", "SBRAD")}  # noqa: E731
print(f"PROPOSED (salt inek3-fold10-v1, 25% of patients to fresh): frozen eval {len(frozen)} records / "
      f"{len({r['patient'] for r in frozen})} patients; fresh pool {len(fresh)} / {len(fresh_p)} patients; "
      f"gallery {len(gal)}; probed {pe} eligible (kept out of both)")
print(f"  frozen superclasses {sup_c(frozen)} rhythms {rhy_c(frozen)}")
print(f"  fresh  superclasses {sup_c(fresh)} rhythms {rhy_c(fresh)}")
assert not ({r['patient'] for r in frozen} & fresh_p)

# Id lists (one ecg_id per line, the format build_dataset.py:26-32 and fresh.py --exclude-ecg-ids read).
OUT = Path(__file__).resolve().parent / "fold10-split"
OUT.mkdir(exist_ok=True)
for name, ids in (("frozen_eval_ids.txt", [r["ecg_id"] for r in frozen]), ("fresh_pool_ids.txt", [r["ecg_id"] for r in fresh]),
                  ("gallery_ids.txt", sorted(gal)), ("probed_dec7_ids.txt", sorted(probed))):
    (OUT / name).write_text("".join(f"{i}\n" for i in sorted(ids)))
print(f"wrote id lists to {OUT}")
