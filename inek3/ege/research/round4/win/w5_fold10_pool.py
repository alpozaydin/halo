"""Agent W r4: the fold-10 pool for the frozen eval and the fresh items (TASKS E0.3). Eligible = fold 10, at least one
superclass, a 12SL heart rate (the eval asks HR). Excluded = the Dec 7 probe records and the 6 demo records.
Then: how many patients have several records, and how many fresh records would share a patient with the frozen set
if the 1,000/870 split were drawn by record instead of by patient. Read-only."""
import json, random, sys
sys.dont_write_bytecode = True
from collections import Counter
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r3/ecg-quality")
import common
recs = common.records_by_id()
probe = {json.loads(l)["ecg_id"] for l in open("~/Developer/halo-competition/team-repos/inek3-halo/exp/ecg-baseline/run1/items.jsonl") if l.strip()}
demo = {14170, 14937, 318, 5826, 5915, 892}
f10 = [r for r in recs.values() if r.fold == 10]
elig = [r for r in f10 if r.superclasses and r.heart_rate is not None]
print("fold 10 records", len(f10), "| with superclass", sum(1 for r in f10 if r.superclasses), "| + 12SL HR", len(elig))
print("probe ids", len(probe), "in fold10-eligible", sum(r.ecg_id in probe for r in elig), "| demo in eligible", sum(r.ecg_id in demo for r in elig))
pool = [r for r in elig if r.ecg_id not in probe and r.ecg_id not in demo]
pc = Counter(r.patient_id for r in pool)
multi = {p for p, c in pc.items() if c > 1}
print("pool records", len(pool), "patients", len(pc), "patients with >1 record", len(multi), "records of those", sum(pc[p] for p in multi))
# patients whose other records were probed/demo (excluded) -> a frozen/fresh record shares a patient with a probed record
ex_pat = {recs[i].patient_id for i in probe | demo if i in recs and recs[i].fold == 10}
print("pool records whose patient also had a probed/demo record", sum(r.patient_id in ex_pat for r in pool))
# record-level random split
shared = []
for s in range(200):
    rr = pool[:]; random.Random(s).shuffle(rr)
    frozen, fresh = rr[:1000], rr[1000:]
    fp = {r.patient_id for r in frozen}
    shared.append(sum(r.patient_id in fp for r in fresh))
shared.sort()
print(f"record-level 1000/{len(pool)-1000} split: fresh records sharing a patient with frozen: median {shared[100]}, range {shared[0]}-{shared[-1]} (200 draws)")
# class counts in pool, and expected per 1000 / 870
cnt = Counter(c for r in pool for c in list(r.superclasses) + list(r.rhythms))
print("positives in pool:", dict(sorted(cnt.items())))
print("SR with HR<60 in pool:", sum(1 for r in pool if "SR" in r.rhythms and r.heart_rate < 60))
