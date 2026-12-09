"""S5: rewrite existing ECG rows (Halo SFT-VLM JSONL from build_dataset.py) to the measurement-first format, keeping
every image path, so a pilot arm differs from its control ONLY in the text (no re-render: the pilot's photo renders
are unseeded, so a rebuild would change the images). Also the parser for the new lines, for evaluate.py's extra
metrics (QRS MAE, axis MAE, P-line accuracy).

    python3 -I s5_rewrite_rows.py --rows train.jsonl --features 12sl_features.csv --out train-meas.jsonl
    (same for val.jsonl: predict.py takes the question from the row, so fold-9 rows need the new question too)

Rows whose record lacks one of the three 12SL measurements are dropped and counted (1 of 17,084 train records;
0 in folds 9-10, s4_test_measurement_patch.out). Run with --selftest for the CPU test.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "patch" / "new"))
from inek3.ecg.labels import RHYTHMS, SUPERCLASSES, EcgRecord, load_measurements  # noqa: E402
from inek3.ecg.report import build_answer, build_question, parse_answer  # noqa: E402

_P = re.compile(r"^\s*P waves\s*:\s*(present|absent)\b", re.IGNORECASE | re.MULTILINE)
_QRS = re.compile(r"^\s*QRS duration\s*:\s*(-?\d+(?:\.\d+)?)\s*ms", re.IGNORECASE | re.MULTILINE)
_AXIS = re.compile(r"^\s*QRS axis\s*:\s*(-?\d+(?:\.\d+)?)\s*deg", re.IGNORECASE | re.MULTILINE)


def parse_measurements(text: str) -> dict:
    """Last value of each measurement line, or None."""
    p, q, a = _P.findall(text), _QRS.findall(text), _AXIS.findall(text)
    return {"p_found": None if not p else p[-1].lower() == "present",
            "qrs_ms": float(q[-1]) if q else None, "axis_deg": float(a[-1]) if a else None}


def _record(row: dict) -> EcgRecord:
    return EcgRecord(ecg_id=row["ecg_id"], patient_id=row["patient_id"], fold=row["fold"], record="",
                     superclasses=frozenset(row["superclasses"]), rhythms=frozenset(row["rhythms"]),
                     age=row.get("age"), sex=row.get("sex"), device=row.get("device", ""), noisy=row.get("noisy", False),
                     pacemaker=row.get("pacemaker", False), heart_rate=row["heart_rate"])


def rewrite(row: dict, meas: dict) -> dict:
    conv = json.loads(row["prompt"])
    user, assistant = conv[0], conv[1]
    image_part, text_part = user["content"]
    text_part = {**text_part, "text": build_question(True, with_measurements=True)}
    conv = [{**user, "content": [image_part, text_part]},
            {**assistant, "content": build_answer(_record(row), True, meas)}]
    return {**row, "prompt": json.dumps(conv), "measurements": meas}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--features", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    meas = load_measurements(a.features)
    kept = dropped = 0
    with open(a.rows) as f, open(a.out, "w") as g:
        for line in f:
            row = json.loads(line)
            m = meas.get(row["ecg_id"])
            if m is None:
                dropped += 1
                continue
            g.write(json.dumps(rewrite(row, m)) + "\n")
            kept += 1
    print(f"kept {kept}, dropped {dropped} (no 12SL measurements)")


def selftest():
    """Build rows exactly as dbe1ceff build_row does (orig report.py), rewrite them, and check: image part untouched,
    question/answer = the patched builder's, parse round trip, measurement parser round trip."""
    import importlib
    here = Path(__file__).resolve().parent
    backup = Path("~/Developer/halo-competition-backup")
    sys.path.insert(0, str(here / "patch" / "orig"))
    for m in [k for k in sys.modules if k.startswith("inek3")]:
        del sys.modules[m]
    labels_o = importlib.import_module("inek3.ecg.labels")
    report_o = importlib.import_module("inek3.ecg.report")
    sys.path.pop(0)
    for m in [k for k in sys.modules if k.startswith("inek3")]:
        del sys.modules[m]
    sys.path.insert(0, str(here / "patch" / "new"))
    report_n = importlib.import_module("inek3.ecg.report")
    labels_n = importlib.import_module("inek3.ecg.labels")
    hr = labels_o.load_heart_rates(backup / "dl-ptbxlplus/12sl_features.csv", "HR_Ventr_Global")
    recs = [r for r in labels_o.load_records(backup / "dl-ptbxl-meta", hr) if r.superclasses and r.heart_rate][:3000]
    meas = labels_n.load_measurements(backup / "dl-ptbxlplus/12sl_features.csv")
    n = bad = 0
    for r in recs:
        conv = [{"role": "user", "content": [{"type": "image", "image": f"/x/{r.ecg_id}.jpg"},
                                             {"type": "text", "text": report_o.build_question(True)}]},
                {"role": "assistant", "content": report_o.build_answer(r, True)}]
        row = {"prompt": json.dumps(conv), "reasoning_effort": "low", "ecg_id": r.ecg_id, "patient_id": r.patient_id,
               "fold": r.fold, "variant": "clean", "superclasses": sorted(r.superclasses),
               "rhythms": sorted(r.rhythms), "heart_rate": r.heart_rate, "age": r.age, "sex": r.sex,
               "device": r.device, "noisy": r.noisy, "pacemaker": r.pacemaker}
        if r.ecg_id not in meas:
            continue
        out = rewrite(row, meas[r.ecg_id])
        c = json.loads(out["prompt"])
        ok = (c[0]["content"][0] == conv[0]["content"][0]
              and c[0]["content"][1]["text"] == report_n.build_question(True, with_measurements=True)
              and c[1]["content"] == report_n.build_answer(r, True, meas[r.ecg_id]))
        p = parse_answer(c[1]["content"])
        ok &= p.boxed == frozenset(r.superclasses) and p.heart_rate == round(r.heart_rate)
        pm = parse_measurements(c[1]["content"])
        m = meas[r.ecg_id]
        ok &= (pm["p_found"] == bool(m["p_found"]) and pm["qrs_ms"] == round(m["qrs_ms"])
               and pm["axis_deg"] == round(m["axis_deg"]))
        ok &= set(out) - set(row) == {"measurements"}
        n += 1
        bad += not ok
    # the old answer format has no measurement lines: parser returns None, not a wrong value
    assert parse_measurements(report_o.build_answer(recs[0], True)) == {"p_found": None, "qrs_ms": None, "axis_deg": None}
    print(f"selftest: {n} rows rewritten, {bad} failures; old-format answers parse to None")
    assert bad == 0


if __name__ == "__main__":
    main()
