"""S3: is there room for E2 (measurement lines)? On the 500 fold-9 records (clean, image condition), split each class's
positives by the 12SL measurement that defines it and read the sensitivity of pilot, R, M (and arm A if present):
CD by QRS_Dur >= 120 ms, AFIB by P_Found (0 = no P waves), STACH by HR > 100, SBRAD by HR < 60. Also false-positive
rates on negatives with the same measurement (e.g. non-CD with QRS >= 120). Uses Q's loader (r3/ecg-quality/common.py).
Usage: python3 -I s3_room_for_e2.py"""
import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r3/ecg-quality")
import common  # noqa: E402

TEAM = Path("~/Developer/halo-competition/team-repos/inek3-halo/exp")
MODELS = {
    "pilot": (TEAM / "ecg-pilot/results/2026-12-08-pilot-lora-sft", "tuned"),
    "R": (TEAM / "ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval", "tuned-R"),
    "M": (TEAM / "ecg-pilot-replay/results/2026-12-09-pilot-replay-ecg-eval", "tuned-M"),
}
feats = {}
with open(common.PTBXL_PLUS / "12sl_features.csv") as f:
    for row in csv.DictReader(f):
        g = lambda c: float(row[c]) if row[c] not in ("", "nan", "NaN") else None  # noqa: E731
        feats[int(row["ecg_id"])] = {"qrs": g("QRS_Dur_Global"), "pf": g("P_Found_Global"), "hr": g("HR_Ventr_Global")}

SPLITS = {
    "CD": ("QRS>=120", lambda m: m["qrs"] is not None and m["qrs"] >= 120),
    "AFIB": ("no P waves", lambda m: m["pf"] == 0),
    "STACH": ("HR>100", lambda m: m["hr"] is not None and m["hr"] > 100),
    "SBRAD": ("HR<60", lambda m: m["hr"] is not None and m["hr"] < 60),
}
for name, (d, stem) in MODELS.items():
    common.PRED_DIR = d
    pairs = common.joined(stem)
    print(f"\n== {name}: {len(pairs)} clean image rows")
    for lab, (desc, cond) in SPLITS.items():
        out = []
        for want_pos in (True, False):
            for has in (True, False):
                rows = [(t, p) for t, p in pairs
                        if (lab in t["rhythms"] + t["superclasses"]) == want_pos and cond(feats[t["ecg_id"]]) == has]
                said = sum(1 for _, p in rows if (p.get("statements") or {}).get(lab) is True)
                out.append(f"{'pos' if want_pos else 'neg'} {desc if has else 'not ' + desc}: {said}/{len(rows)} said yes")
        print(f"  {lab:5s} | " + " | ".join(out))
