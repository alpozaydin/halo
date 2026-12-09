"""Q4: PTB-XL rhythm-label conflicts. Counts "SR" records whose 12SL ventricular rate is < 60 (and > 100), records
with no rhythm label, and what the GE 12SL algorithm's own statements say for them. Per fold and over the
eligible pool (has a diagnostic superclass and a 12SL HR, build_dataset.py:39-47). Also: how the pilot's 2,000 train
rows and the fold-9 val rows teach / score this.

Usage: python3 -I q4_sr_labels.py
"""

from __future__ import annotations

import ast
import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import PTBXL_PLUS, joined, records_by_id  # noqa: E402

HERE = Path(__file__).parent


def twelve_sl() -> dict[int, set[str]]:
    with open(PTBXL_PLUS / "12sl_statements.csv", newline="") as f:
        return {int(r["ecg_id"]): set(ast.literal_eval(r["statements"])) for r in csv.DictReader(f)}


def main():
    recs = records_by_id()
    sl = twelve_sl()
    all_r = list(recs.values())
    elig = [r for r in all_r if r.superclasses and r.heart_rate is not None]
    for name, pool in (("ALL PTB-XL (21,799)", all_r), ("eligible (superclass + HR)", elig)):
        hr = [r for r in pool if r.heart_rate is not None]
        sr_lt60 = [r for r in hr if "SR" in r.rhythms and r.heart_rate < 60]
        sr_gt100 = [r for r in hr if "SR" in r.rhythms and r.heart_rate > 100]
        sb = [r for r in pool if "SBRAD" in r.rhythms]
        st = [r for r in pool if "STACH" in r.rhythms]
        none = [r for r in pool if not r.rhythms]
        sr = [r for r in pool if "SR" in r.rhythms]
        print(f"== {name}: n={len(pool)}")
        print(f"  SR={len(sr)}  SR & HR<60={len(sr_lt60)}  SR & HR>100={len(sr_gt100)}  SBRAD={len(sb)}  "
              f"STACH={len(st)}  no rhythm label={len(none)}")
        print(f"  SR & HR<=59.5 (rounds <60)={sum(r.heart_rate < 59.5 for r in sr_lt60)}; SR & HR<55="
              f"{sum(r.heart_rate < 55 for r in sr_lt60)}; SR & HR<50={sum(r.heart_rate < 50 for r in sr_lt60)}")
        sb_ge60 = [r for r in sb if r.heart_rate is not None and r.heart_rate >= 60]
        st_le100 = [r for r in st if r.heart_rate is not None and r.heart_rate <= 100]
        print(f"  SBRAD with HR>=60: {len(sb_ge60)}; STACH with HR<=100: {len(st_le100)}")
        # what the 12SL algorithm says for SR & HR<60
        c = collections.Counter()
        for r in sr_lt60:
            s = sl.get(r.ecg_id, set())
            c["12SL SBRAD/MSBRAD" if s & {"SBRAD", "MSBRAD"} else "12SL other"] += 1
        print(f"  SR & HR<60, 12SL statements: {dict(c)}")
        allhr_lt60 = [r for r in hr if r.heart_rate < 60]
        print(f"  all records with HR<60: {len(allhr_lt60)}; of them PTB-XL SBRAD: "
              f"{sum('SBRAD' in r.rhythms for r in allhr_lt60)}; SR: {sum('SR' in r.rhythms for r in allhr_lt60)}")
        # no-rhythm records: their other codes
        codes = collections.Counter()
        import csv as _csv  # noqa
        print(f"  by fold, SR&HR<60 / no-rhythm: " + ", ".join(
            f"f{f}:{sum(r.fold == f for r in sr_lt60)}/{sum(r.fold == f for r in none)}" for f in range(1, 11)))

    # no-rhythm records: which PTB-XL rhythm-type codes do they carry? (read scp_codes again)
    import ast as _ast
    from common import PTBXL_META
    rhythm_codes = set()
    with open(PTBXL_META / "scp_statements.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["rhythm"] == "1.0":
                rhythm_codes.add(row[""])
    print("\nPTB-XL rhythm statements:", sorted(rhythm_codes))
    other = collections.Counter()
    with open(PTBXL_META / "ptbxl_database.csv", newline="") as f:
        for row in csv.DictReader(f):
            r = recs[int(row["ecg_id"])]
            if r.superclasses and r.heart_rate is not None and not r.rhythms:
                codes = set(_ast.literal_eval(row["scp_codes"]))
                rc = sorted(codes & rhythm_codes) or ["(no rhythm statement at all)"]
                for c in rc:
                    other[c] += 1
    print("eligible records with none of SR/AFIB/STACH/SBRAD -> their PTB-XL rhythm codes:", other.most_common())

    # pilot train sample and fold-9 val
    for name, f in (("pilot train 2,000", "pilot_train_ids.txt"), ("fold-9 val 500", "pilot_val_ids.txt")):
        rs = [recs[int(i)] for i in (HERE / f).read_text().split()]
        lt60 = [r for r in rs if r.heart_rate < 60]
        print(f"\n{name}: HR<60: {len(lt60)}; labelled SBRAD {sum('SBRAD' in r.rhythms for r in lt60)}, SR "
              f"{sum('SR' in r.rhythms for r in lt60)}, other/none {sum(not (r.rhythms & {'SR', 'SBRAD'}) for r in lt60)}"
              f"; HR>100: {sum(r.heart_rate > 100 for r in rs)}, labelled STACH "
              f"{sum('STACH' in r.rhythms for r in rs if r.heart_rate > 100)}; no rhythm label: "
              f"{sum(not r.rhythms for r in rs)}")

    # how the tuned model answers the conflicting fold-9 records
    pairs = joined("tuned", "image", "clean")
    conf = [(a, p) for a, p in pairs if "SR" in a["rhythms"] and a["heart_rate"] < 60]
    print(f"\ntuned clean, fold-9 SR & HR<60 (n={len(conf)}): says SR yes {sum(p['statements']['SR'] for a, p in conf)}, "
          f"SBRAD yes {sum(p['statements']['SBRAD'] for a, p in conf)}, own HR<60 "
          f"{sum((p['heart_rate'] or 99) < 60 for a, p in conf)}")
    norh = [(a, p) for a, p in pairs if not a["rhythms"]]
    print(f"tuned clean, fold-9 no-rhythm-label (n={len(norh)}): says SR yes {sum(p['statements']['SR'] for a, p in norh)}"
          f", AFIB yes {sum(p['statements']['AFIB'] for a, p in norh)}")


if __name__ == "__main__":
    main()
