"""The fold-9 robustness and layout probe of checkpoint-1640: its launch commands and its read-out.

Each pass reads the 500 fold-9 records one more way (desk photo, low resolution, black-and-white print, 6x2 or 12x1
layout, another patient's image, free route). It is scored against the sweep's stored clean answers, paired by
record, with sweep_readout's metrics and patient bootstrap. The two verdicts were written before any probe answer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from inek3.ecg import report
from inek3.ecg.render import row_variant
from inek3.ecg.sweep_readout import Data, load_preds, load_rows, mats, rnd, score

CHECKPOINT = "/mnt/halo/checkpoints/full-la-meas-lora/checkpoint-1640"
VAL_ROWS = "/mnt/halo/ecg/g1/val-la-meas.jsonl"  # the sweep's rows: its clean answers pair with every pass
OUT_DIR = "/mnt/halo/preds/v2-probe"
# Rows the probe builds, by build name: the val build flags beyond the fold-9 rows' own (VAL in launch_commands).
BUILDS = {
    "probe": "--variants phone,bw",
    "probe-layout": "--variants clean --layouts 6x2,12x1",
    "probe-low": "--variants clean --size low",
}
ROUTE = "--answer-route user"
# Pass -> (rows: "g1" or a BUILDS name, row variant, condition, predict flags beyond --variant and --conditions).
# predict_lora writes each pass to <OUT_DIR>/<pass>.jsonl.
PASSES = {
    "c1640-phone": ("probe", "phone", "image", ROUTE),
    "c1640-low": ("probe-low", "clean", "image", ROUTE),
    "c1640-6x2": ("probe-layout", row_variant("clean", "6x2"), "image", ROUTE),
    "c1640-12x1": ("probe-layout", row_variant("clean", "12x1"), "image", ROUTE),
    "c1640-bw": ("probe", "bw", "image", ROUTE),
    "c1640-shuffled": ("g1", "clean", "shuffled", ROUTE),
    "c1640-free": ("g1", "clean", "image", ""),
}
METRICS = ("sup_ba", "rhy_ba_rate", "hr_mae", "complete", "abstain")
# Differences are printed in points for shares (x100) and in bpm for the heart rate.
SCALE = {"sup_ba": 100, "rhy_ba_rate": 100, "hr_mae": 1, "complete": 100, "abstain": 100}
EPS = 1e-9
# The pre-registered wording, verbatim (notes 2026-12-10-egemertbalcik-r7-plan section 5 and
# 2026-12-10-egemertbalcik-retrain-options section 2.5).
PHONE_RULE = ("On fold-9 `phone` renders, checkpoint-1640 loses ≥ 5 superclass-BA points against clean.\n"
              "On fold-9 `phone` renders, it falsely abstains on ≥ 5%.")
LAYOUT_RULE = ("Add the change if the fold-9 layout probe loses more than 5 points of superclass BA on 6x2 or 12x1.\n"
               "Skip it if both stay within 3 points.")


def launch_commands() -> str:
    """The CPU builds and the one predict_lora session, as a teammate pastes them from the repo root."""
    lines = [
        'HR="--heart-rates /mnt/halo/ecg/raw/ptb-xl-plus/12sl_features.csv --heart-rate-column HR_Ventr_Global"',
        'SL="--twelve-sl /mnt/halo/ecg/raw/ptb-xl-plus/12sl_statements.csv"',
        f'VAL="--only-ecg-ids {VAL_ROWS} --rhythm-labels ptbxl $SL $HR --measurement-lines"',
    ]
    lines += [f'modal run --detach inek3/modal/ecg_pipeline.py::build --name {name} --split val --extra "$VAL {flags}"'
              for name, flags in BUILDS.items()]
    passes = []
    for name, (rows, variant, condition, flags) in PASSES.items():
        source = "" if rows == "g1" else f"--rows /mnt/halo/ecg/{rows}/val.jsonl "
        passes.append(f"{name}|C1640|{source}--variant {variant} --conditions {condition} {flags}".rstrip())
    lines += [
        f"modal run --detach inek3/modal/ecg_pipeline.py::predict_lora --rows {VAL_ROWS} \\",
        f'  --out-dir {OUT_DIR} --loras "C1640={CHECKPOINT}" --smoke-model C1640 \\',
        '  --passes "' + " ; ".join(passes) + '"',
    ]
    return "\n".join(lines)


def metrics(data: Data, m: dict, idx: np.ndarray) -> dict:
    """The five probe metrics of answers ``m`` on the records ``idx``."""
    s = score(data, m, idx, None)
    both = idx[~np.isnan(m["hr_p"][idx]) & ~np.isnan(data.hr_t[idx])]
    hr_mae = float(np.abs(m["hr_p"][both] - data.hr_t[both]).mean()) if len(both) else np.nan
    return {"sup_ba": s["sup_ba"], "rhy_ba_rate": s["rhy_ba_rate"], "hr_mae": hr_mae,
            "complete": float(m["complete"][idx].mean()), "abstain": float(m["abstain"][idx].mean())}


def compare(data: Data, clean: dict, probe: dict) -> dict:
    """Per metric: clean, probe and probe minus clean with its 95% patient-bootstrap interval (sweep_readout's
    2,000 seeded draws), the difference scaled by ``SCALE``."""
    full = np.arange(len(data.ids))
    a, b = metrics(data, clean, full), metrics(data, probe, full)
    draws = [(metrics(data, clean, d), metrics(data, probe, d)) for d in data.draws]
    out = {}
    for key in METRICS:
        low, high = np.nanquantile([y[key] - x[key] for x, y in draws], [0.025, 0.975])
        out[key] = {"clean": a[key], "probe": b[key], "diff": SCALE[key] * (b[key] - a[key]),
                    "low": SCALE[key] * float(low), "high": SCALE[key] * float(high)}
    return out


def read_pass(clean_rows: dict, clean_preds: dict, rows: dict, preds: dict) -> dict:
    """One pass against clean on its records. Raises SystemExit when a record's labels differ from the clean rows or
    the clean answers lack a record; a pass with unanswered records is reported as incomplete, not scored."""
    stray = [i for i in rows if i not in clean_rows or clean_rows[i] != rows[i]]
    if stray:
        raise SystemExit(f"{len(stray)} records of the pass differ from the clean rows or are not in them, "
                         f"e.g. ECG {stray[0]}; both must come from the same labels")
    missing_clean = [i for i in rows if i not in clean_preds]
    if missing_clean:
        raise SystemExit(f"the stored clean answers lack {len(missing_clean)} records, e.g. ECG {missing_clean[0]}")
    answered = sum(i in preds for i in rows)
    if not rows or answered < len(rows):
        return {"status": "incomplete", "n": len(rows), "answered": answered}
    data = Data(rows)
    scored = compare(data, mats(data, clean_preds, report), mats(data, preds, report))
    return {"status": "ok", "n": len(rows), **scored}


def phone_verdict(phone: dict | None) -> str:
    """'fires' or 'does not fire', from the phone pass's superclass-BA loss and abstention share."""
    if phone is None or phone.get("status") != "ok":
        return "cannot be read: the phone pass is missing or incomplete"
    loss = -phone["sup_ba"]["diff"]
    return "fires" if loss >= 5 - EPS or phone["abstain"]["probe"] >= 0.05 - EPS else "does not fire"


def layout_verdict(six_by_two: dict | None, twelve_by_one: dict | None) -> str:
    """'add', 'skip' or no rule outcome, from the superclass-BA losses of the two layout passes."""
    passes = (six_by_two, twelve_by_one)
    if any(p is None or p.get("status") != "ok" for p in passes):
        return "cannot be read: a layout pass is missing or incomplete"
    losses = [-p["sup_ba"]["diff"] for p in passes]
    if max(losses) > 5 + EPS:
        return "add"
    if max(losses) <= 3 + EPS:
        return "skip"
    return "no rule outcome (a loss between 3 and 5 points): the team decides"


def readout(clean_path: Path, preds_dir: Path, rows_paths: dict[str, Path]) -> dict:
    """Every pass whose answer file is in ``preds_dir`` against the clean answers, then the two verdicts."""
    clean_rows = load_rows(rows_paths["g1"], "clean")
    clean_preds = load_preds(clean_path, "clean", "image")[0]
    passes = {}
    for name, (rows_key, variant, condition, _) in PASSES.items():
        found = [preds_dir / f"{name}{suffix}" for suffix in (".jsonl", ".jsonl.gz")
                 if (preds_dir / f"{name}{suffix}").exists()]
        if not found:
            passes[name] = {"status": "missing"}
            continue
        if rows_key not in rows_paths:
            raise SystemExit(f"pass {name} needs --rows {rows_key}=<its rows file>")
        rows = load_rows(rows_paths[rows_key], variant)
        passes[name] = read_pass(clean_rows, clean_preds, rows, load_preds(found[0], variant, condition)[0])
    layout = layout_verdict(passes["c1640-6x2"], passes["c1640-12x1"])
    return {"passes": passes, "phone_trigger": phone_verdict(passes["c1640-phone"]), "layout_rule": layout,
            "v3_mixed_layouts": "yes" if layout == "add" else "no" if layout == "skip" else layout}


def format_pass(name: str, entry: dict, width: int = 16) -> str:
    """One read-out line: a pass's status, or its n and each metric as clean->probe, difference and interval."""
    if entry["status"] != "ok":
        return f"{name:{width}s} {entry['status']}" + (f" ({entry['answered']} of {entry['n']} answered)"
                                                        if entry["status"] == "incomplete" else "")
    parts = [f"{key} {entry[key]['clean']:.3f}->{entry[key]['probe']:.3f} {entry[key]['diff']:+.2f} "
             f"[{entry[key]['low']:+.2f}, {entry[key]['high']:+.2f}]" for key in METRICS]
    return f"{name:{width}s} n={entry['n']}  " + " | ".join(parts)


def format_report(out: dict) -> str:
    lines = [format_pass(name, entry) for name, entry in out["passes"].items()]
    lines += ["", "Differences: probe minus clean; BA, complete and abstain in points, hr_mae in bpm; 95% patient "
              "bootstrap.", "", "Phone trigger (pre-registered):", PHONE_RULE, f"-> {out['phone_trigger']}",
              "(The real-photo parts of the trigger are not measured here.)", "",
              "Layout rule (pre-registered):", LAYOUT_RULE, f"-> {out['layout_rule']}", "",
              f"If v3 goes at 09:00, rebuild its rows with --layouts 3x4,6x2,12x1: {out['v3_mixed_layouts']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("launch", help="print the build and predict_lora commands")
    r = sub.add_parser("readout", help="score the passes against the stored clean answers")
    r.add_argument("--clean", type=Path, required=True, help="the sweep's preds-c1640-val.jsonl.gz")
    r.add_argument("--preds-dir", type=Path, required=True, help="folder with the <pass>.jsonl files")
    r.add_argument("--rows", action="append", default=[], required=True,
                   help="NAME=PATH, for g1 (val-la-meas.jsonl) and each build in BUILDS whose passes are read")
    r.add_argument("--out", type=Path, help="also write the read-out as JSON")
    args = ap.parse_args(argv)
    if args.command == "launch":
        print(launch_commands())  # noqa: T201  the printed commands are the interface
        return
    rows_paths = {key: Path(path) for key, path in (spec.split("=", 1) for spec in args.rows)}
    if "g1" not in rows_paths:
        ap.error("--rows g1=<val-la-meas.jsonl> is needed: the clean answers are scored on it")
    out = readout(args.clean, args.preds_dir, rows_paths)
    print(format_report(out))  # noqa: T201  the printed read-out is the interface
    if args.out is not None:
        args.out.write_text(json.dumps(rnd(out), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
