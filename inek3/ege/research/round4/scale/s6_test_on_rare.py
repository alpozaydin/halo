"""S6: the S4 checks on measurement-lines-on-rare.patch (b) against agent L r4-rare-patch.diff applied to dbe1ceff (a). S4 header follows. CPU test of measurement-lines.patch (patch/new/inek3/ecg) against the dbe1ceff originals (patch/orig).
1. Without the flag, build_question/build_answer are byte-identical to the originals on every PTB-XL record.
2. With measurements, parse_answer recovers every statement, the heart rate and the boxed set (round trip).
3. predict.resolve_statement_probs (extracted from the dbe1ceff predict.py by ast, unchanged) still finds every
   statement's yes/no token when the answer opens with the measurement lines.
4. Coverage of load_measurements on folds 1-8 / 9 / 10, and the label of P waves vs AFIB.
Usage: python3 -I s4_test_measurement_patch.py"""
import ast
import importlib
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BACKUP = Path("~/Developer/halo-competition-backup")
PREDICT = Path("~/Developer/halo-competition/research/deep/r4/src/work/inek3/ecg/predict.py")


def load(variant):
    for m in [k for k in sys.modules if k.startswith("inek3")]:
        del sys.modules[m]
    sys.path.insert(0, str(HERE / "patch-on-rare" / {"orig": "a", "new": "b"}[variant]))
    labels = importlib.import_module("inek3.ecg.labels")
    report = importlib.import_module("inek3.ecg.report")
    sys.path.pop(0)
    return labels, report


labels_o, report_o = load("orig")
hr_o = labels_o.load_heart_rates(BACKUP / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
recs_o = [r for r in labels_o.load_records(BACKUP / "dl-ptbxl-meta", hr_o) if r.superclasses and r.heart_rate is not None]
labels_n, report_n = load("new")
hr_n = labels_n.load_heart_rates(BACKUP / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
recs_n = [r for r in labels_n.load_records(BACKUP / "dl-ptbxl-meta", hr_n) if r.superclasses and r.heart_rate is not None]
assert len(recs_o) == len(recs_n)

# 1. unchanged without the flag
assert report_o.build_question(True) == report_n.build_question(True)
assert report_o.build_question(False) == report_n.build_question(False)
same = sum(report_o.build_answer(a, True) == report_n.build_answer(b, True) for a, b in zip(recs_o, recs_n))
print(f"1. flag off: question identical; answers identical on {same}/{len(recs_o)} records")
assert same == len(recs_o)

# 2. round trip with measurements
meas = labels_n.load_measurements(BACKUP / "dl-ptbxlplus/12sl_features.csv")
ok = bad = 0
for r in recs_n:
    if r.ecg_id not in meas:
        continue
    ans = report_n.build_answer(r, True, meas[r.ecg_id])
    p = report_n.parse_answer(ans)
    present = r.rhythms | r.superclasses
    good = (all(p.statements[s] == (s in present) for s in report_n.STATEMENTS)
            and p.heart_rate == round(r.heart_rate) and p.boxed == frozenset(r.superclasses))
    ok += good
    bad += not good
print(f"2. round trip with measurement lines: {ok} ok, {bad} bad")
assert bad == 0
ex = next(r for r in recs_n if r.ecg_id in meas and "AFIB" in r.rhythms)
print("   example (AFIB record", ex.ecg_id, "):\n   " + report_n.build_answer(ex, True, meas[ex.ecg_id]).replace("\n", "\n   "))
print("   question:", report_n.build_question(True, with_measurements=True)[:260], "...")

# 3. inline P(yes) reader still finds every statement line
src = PREDICT.read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "resolve_statement_probs")
ns = {"math": math, "STATEMENTS": report_n.STATEMENTS, "STATEMENT_LINE": report_n.STATEMENT_LINE}
exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PREDICT), "exec"), ns)
ans = report_n.build_answer(ex, True, meas[ex.ecg_id])
toks = []
for piece in ans.replace("\n", "\n\x00").replace(": ", ":\x00 ").split("\x00"):  # crude tokens; ' yes'/' no' alone
    toks.append({"token": piece, "logprob": math.log(0.9),
                 "top_logprobs": [{"token": piece, "logprob": math.log(0.9)},
                                  {"token": " no" if piece.strip() == "yes" else " yes", "logprob": math.log(0.1)}]})
probs = ns["resolve_statement_probs"]([{"token": "<|channel|>final<|message|>", "logprob": 0.0}] + toks, ans)
present = ex.rhythms | ex.superclasses
print("3. P(yes) per statement:", {k: round(v, 2) for k, v in probs.items()})
assert all(abs(probs[s] - (0.9 if s in present else 0.1)) < 1e-9 for s in report_n.STATEMENTS)

# 4. coverage and the P-wave line vs AFIB
recs_all = {r.ecg_id: r for r in recs_n}
for name, folds in (("folds 1-8", range(1, 9)), ("fold 9", [9]), ("fold 10", [10])):
    ids = [i for i, r in recs_all.items() if r.fold in folds]
    have = [i for i in ids if i in meas]
    af = [i for i in have if "AFIB" in recs_all[i].rhythms]
    absent = [i for i in have if not meas[i]["p_found"]]
    print(f"4. {name}: {len(have)}/{len(ids)} records have all three measurements; AFIB {len(af)}, of which "
          f"P absent {sum(not meas[i]['p_found'] for i in af)}; P absent overall {len(absent)} "
          f"(non-AFIB {sum('AFIB' not in recs_all[i].rhythms for i in absent)})")
print("all checks passed")
