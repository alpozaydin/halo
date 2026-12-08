import sys, json, itertools, math, glob, collections
sys.path.insert(0, "/private/tmp/claude-501/s/393081859589/scratchpad/r2gen/checkout")
from pathlib import Path
from inek3.ecg.fresh import dhash
from inek3.ecg.labels import load_records, load_heart_rates
def ham(a, b): return bin(int(a, 16) ^ int(b, 16)).count("1")
O = Path("out")
clean = sorted(glob.glob("out/tm-clean-1/clean/*.jpg")); photo = sorted(glob.glob("out/tm-photo-1/photo/*.jpg"))
hc = {Path(p).stem: dhash(Path(p)) for p in clean}; hp = {Path(p).stem: dhash(Path(p)) for p in photo}
dd = [ham(hc[a], hc[b]) for a, b in itertools.combinations(hc, 2)]
pp = [ham(hp[a], hp[b]) for a, b in itertools.combinations(hp, 2)]
cp = [ham(hc[k], hp[k]) for k in hc]
same = [ham(dhash(Path(f"out/cs8/clean/{i}.jpg")), dhash(Path(f"out/cs123/clean/{i}.jpg"))) for i in (9, 180)]
q = lambda xs: (min(xs), sorted(xs)[len(xs)//2], max(xs))
print("dHash-256 Hamming (min, median, max):")
print("  clean, different records (24 recs):", q(dd))
print("  photo, different records:", q(pp))
print("  same record clean vs photo:", q(cp))
print("  same record clean, seed 8 vs 123:", same)
S = Path("/private/tmp/claude-501/s/393081859589/scratchpad")
recs = load_records(S / "dl-ptbxl-meta", load_heart_rates(S / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global"))
f10 = [r for r in recs if r.fold == 10 and r.superclasses]
N10 = len(f10)
prev = {k: sum(k in (r.rhythms | r.superclasses) for r in f10) for k in ("SR","AFIB","STACH","SBRAD","NORM","MI","STTC","CD","HYP")}
print("fold-10 eligible", N10, "positives", prev)
for n in (100, 200, 300, 500, 1000):
    row = {}
    for k, c in prev.items():
        # hypergeometric P(0 positives) and expected count
        p0 = math.comb(N10 - c, n) / math.comb(N10, n)
        row[k] = (round(n * c / N10, 1), f"{p0:.1e}")
    print(f"n={n}: (expected positives, P(zero))", {k: v for k, v in row.items() if k in ("AFIB","STACH","SBRAD","HYP")})
none4 = [r for r in f10 if not r.rhythms]
print("fold-10 with none of SR/AFIB/STACH/SBRAD:", len(none4))
import ast, csv
codes = {int(r["ecg_id"]): ast.literal_eval(r["scp_codes"]) for r in csv.DictReader(open(S / "dl-ptbxl-meta/ptbxl_database.csv"))}
c = collections.Counter(k for r in none4 for k in codes[r.ecg_id] if k in ("SARRH","AFLT","PACE","SVARR","SVTAC","BIGU","TRIGU","PSVT","STACH","SBRAD"))
print("  rhythm codes they carry:", dict(c))
multi = collections.Counter(len(r.rhythms) for r in f10); print("rhythm label count per record:", dict(multi))
print("NORM with another superclass:", sum("NORM" in r.superclasses and len(r.superclasses) > 1 for r in f10))
hr = lambda r: r.heart_rate
print("SR yes but 12SL HR <60:", sum("SR" in r.rhythms and hr(r) < 60 for r in f10), " >100:", sum("SR" in r.rhythms and hr(r) > 100 for r in f10))
print("SR and SBRAD both yes:", sum({"SR","SBRAD"} <= r.rhythms for r in f10), " SR and STACH both:", sum({"SR","STACH"} <= r.rhythms for r in f10))
print("STACH with HR<=100:", sum("STACH" in r.rhythms and hr(r) <= 100 for r in f10), " SBRAD with HR>=60:", sum("SBRAD" in r.rhythms and hr(r) >= 60 for r in f10))
lik = collections.Counter()
for r in f10:
    for k, v in codes[r.ecg_id].items():
        if k in ("NORM",): lik["NORM<100" if v < 100 else "NORM=100"] += 1
print("NORM likelihoods:", dict(lik))
low = sum(1 for r in f10 if any(0 < v < 50 for k, v in codes[r.ecg_id].items() if k not in ("SR","AFIB","STACH","SBRAD","SARRH")))
print("records with any diagnostic code at likelihood 1-49 (counted as present by labels.py):", low)
print("pacemaker records in fold 10 eligible:", sum(r.pacemaker for r in f10), " noisy:", sum(r.noisy for r in f10))
