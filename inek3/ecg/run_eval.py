"""The ECG eval command: answer every row with one model, score it and print one block per seed.

It runs ``predict`` and then ``evaluate`` against an OpenAI-compatible server that already serves the model (vLLM with
the ECG route template, as ``inek3/modal/ecg_pipeline.py`` starts it). The same command scores base and our adapter;
only ``--model`` changes. Defaults follow the team's decisions: the answer route is forced (``to=user``, D14) for
every model, effort ``low``, temperature 0, and the fold-10 rows are scored on the frozen half of
``splits/fold10-v1.json`` (E0.3). Image paths may be relative to ``--image-root`` (default: the folder of ``--rows``),
so a copy of the eval folder runs anywhere.

    python -m inek3.ecg.run_eval --base-url http://localhost:8000/v1 --model ecg --rows <eval>/test.jsonl \\
        --out runs/ecg --seeds 0,1,2 [--controls <eval>/test-controls.jsonl] [--base-out runs/base]

Per seed it writes ``<out>/seed<S>/`` (answers, one report per rhythm label set, controls) and prints the block; then
``<out>/summary.json`` holds the mean and range over seeds. ``--base-out`` (a finished run of base with the same rows
and seeds) adds the paired, patient-bootstrap difference ours minus base. ``--prevalence`` (a file written by
``inek3.ecg.prevalence`` from the training rows) adds the prevalence decision rule as a second, separately labelled
condition; it is off by default.

One ``--out`` holds one model on one set of rows with one route: another ``--variant``, ``--part``, rows file or
``--answer-route`` needs its own ``--out``. run_eval and predict refuse a mixed one instead of skipping rows as done;
rerunning the same command into the same ``--out`` resumes.

The block opens with the selection score S, the checkpoint rule's number: the mean of superclass macro balanced
accuracy (PTB-XL labels) and rhythm macro balanced accuracy on the rate-consistent labels (``rhythms_rate``), from the
decisions ``report.parse_answer`` reads in the answer text. It is computed by ``sweep_readout.selection``, the code
that chose the checkpoint, so the two agree on the same answers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

from inek3.ecg import sweep_readout
from inek3.ecg.fold10_split import load_split
from inek3.ecg.predict import image_ref

SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "fold10-v1.json"
HF_PREFIX = "hf:"
LABEL_SETS = ("rhythms", "rhythms_rate")


def image_dirs(rows_file: Path, folder: str) -> list[str]:
    """The repo folders that hold the images ``rows_file`` names, for a rows file at ``folder`` in the repo. Paths
    resolve as predict reads them: a relative path under the rows' folder, an absolute one from its ``images/`` part
    on; an absolute path with no ``images/`` part is read where it is."""
    dirs = set()
    for line in rows_file.read_text().splitlines():
        ref = image_ref(json.loads(line)) if line.strip() else None
        if ref is None:
            continue
        path = PurePosixPath(ref)
        if path.is_absolute():
            if "images" not in path.parts:
                continue
            path = PurePosixPath(*path.parts[path.parts.index("images"):])
        dirs.add((PurePosixPath(folder) / path.parent).as_posix())
    return sorted(dirs)


def resolve_data(spec: str, cache: Path) -> Path:
    """A rows or controls file given as a local path, or as ``hf:<org>/<dataset>@<revision>:<path in the repo>`` (the
    eval data on the Hub; the jury's rerun has no /mnt/halo volume). The rows file comes down first, then only the
    folders of the images its rows name, from the same commit: a repo that also holds training images or other sets
    is not pulled whole. Relative image paths resolve under the rows' folder in the snapshot."""
    if not spec.startswith(HF_PREFIX):
        return Path(spec)
    repo_rev, _, inner = spec[len(HF_PREFIX):].partition(":")
    repo, _, revision = repo_rev.partition("@")
    if not repo or not inner:
        raise SystemExit(f"bad Hub data spec {spec!r}; expected hf:<org>/<dataset>@<revision>:<path>")
    from huggingface_hub import snapshot_download  # in the Halo image; only needed for Hub data

    local = Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=revision or None,
                                   allow_patterns=[inner], cache_dir=str(cache)))
    dirs = image_dirs(local / inner, PurePosixPath(inner).parent.as_posix())
    if dirs:  # the snapshot folder is named by the commit it resolved, so the images match the rows
        snapshot_download(repo_id=repo, repo_type="dataset", revision=local.name,
                          allow_patterns=[f"{d}/*" for d in dirs], cache_dir=str(cache))
    return local / inner


def _run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", f"inek3.ecg.{module}", *args]
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def select_rows(rows: list[dict], part: str, split_file: Path) -> list[dict]:
    """Fold-10 rows of one half of the frozen split; rows of other folds pass only with ``part`` 'all'."""
    if part == "all":
        return rows
    split = load_split(split_file)
    keep = split[part]
    chosen = [r for r in rows if r["ecg_id"] in keep]
    stray = sorted({r["ecg_id"] for r in rows if r["ecg_id"] in split["excluded"]})
    if not chosen:
        raise SystemExit(f"no row of --rows is in the {part} half of {split_file.name}; use --part all for other sets")
    print(f"rows: {len(chosen)} of {len(rows)} in the {part} half ({len(stray)} excluded records dropped)", flush=True)
    return chosen


def write_rows(out: Path, rows: list[dict]) -> Path:
    """Write the rows this call scores to ``<out>/rows.jsonl``. An ``--out`` that holds a run on other rows (another
    ``--variant``, ``--part``, rows file or build) is refused: its answers would be mixed with this run's and its
    reports and summary overwritten. Rerunning the same command into the same ``--out`` resumes."""
    path = out / "rows.jsonl"
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{out} holds a run on other rows (another --variant, --part or rows file); "
                         "write to a new --out")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _fmt(ci: dict) -> str:
    return f"{ci['estimate']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]"


def _selection_line(selection: dict | None) -> str:
    if selection is None:
        return "  S (selection score)                  n/a: no row has rate-consistent rhythm labels (rhythms_rate)"
    return (f"  S (selection score)                  {selection['S']:.3f} [{selection['S_low']:.3f}, "
            f"{selection['S_high']:.3f}]   mean of superclass BA and rhythms_rate BA")


def block(model: str, seed: int, setting: dict, reports: dict, controls: dict | None,
          selection: dict | None = None) -> str:
    """The summary a person reads: the selection score S, primary decision metrics, secondary metrics with their
    floors, per class. ``selection`` is ``sweep_readout.selection`` on the same answers (None: no rate labels)."""
    main = reports["rhythms"]
    image = main["conditions"]["image"]["model"]
    floors = main["floors"]
    lines = [
        f"== inek3 ECG eval  model={model}  seed={seed}  rows={main['n_ecgs']} ({main['variant']})  "
        f"effort={setting['effort']}  T=0  route={setting['route']}  vllm={setting['vllm_image']}",
        "PRIMARY (decision level, chance = 0.500)",
        _selection_line(selection),
        f"  superclass macro balanced accuracy   {_fmt(image['superclass']['balanced_accuracy'])}",
    ]
    for label_set, report in reports.items():
        rhythm = report["conditions"]["image"]["model"]["rhythm"]["balanced_accuracy"]
        lines.append(f"  rhythm macro balanced accuracy       {_fmt(rhythm)}   ({label_set}, n={report['n_ecgs']})")
    sup, rhy = image["superclass"], image["rhythm"]
    hr = image.get("heart_rate") or {}
    lines += [
        "SECONDARY (with no-information floor)",
        f"  Jaccard (boxed set)        {_fmt(sup['jaccard_ci'])}   "
        f"floor always-NORM {floors['jaccard_always_norm']:.3f}",
        f"  superclass macro-F1        {sup['macro_f1']:.3f}            floor all-yes "
        f"{floors['superclass_macro_f1_all_yes']:.3f}",
        f"  rhythm macro-F1            {rhy['macro_f1']:.3f}            floor all-yes "
        f"{floors['rhythm_macro_f1_all_yes']:.3f}",
    ]
    if hr:
        floor = floors["heart_rate_mae_predict_median"]
        mae, coverage = hr.get("mae", float("nan")), hr.get("coverage", float("nan"))
        lines.append(f"  HR MAE (bpm), coverage     {mae:.2f}, {coverage:.2f}       floor predict-median {floor:.2f}")
    lines.append(f"  superclass / rhythm macro-AUROC  {sup['macro_auroc']['estimate']:.3f} / "
                 f"{rhy['macro_auroc']['estimate']:.3f}  (inline P(yes))")
    lines.append("PER CLASS  sens / spec / positives")
    for task in ("rhythm", "superclass"):
        for name, entry in image[task]["per_class"].items():
            positives = round(entry["prevalence"] * main["n_ecgs"])
            lines.append(f"  {name:6s} {entry.get('sensitivity', float('nan')):.2f} / "
                         f"{entry.get('specificity', float('nan')):.2f} / {positives}")
    no_ecg = []
    for condition in ("blank", "text_only", "shuffled"):
        entry = main["conditions"].get(condition)
        if entry is None:
            continue
        if condition == "shuffled":
            no_ecg.append(f"shuffled-image Jaccard {entry['model']['superclass']['jaccard']:.3f}")
        elif "no_ecg" in entry:
            no_ecg.append(f"{condition}: abstain {entry['no_ecg']['abstain_rate']['rate']:.0%}, "
                          f"false read {entry['no_ecg']['false_read_rate']['rate']:.0%}")
    if no_ecg:
        lines.append("CONTROLS   " + " | ".join(no_ecg))
    if controls:
        for name, entry in controls["by_expect"].items():
            lines.append(f"  control set, expect {name}: n={entry['n']} abstain {entry['abstain_rate']['rate']:.1%} "
                         f"false read {entry['false_read_rate']['rate']:.1%}")
    lines.append(f"COMPLETE   rows with all 9 lines and a box: {image['complete_rate']:.1%}; "
                 f"false abstention {image['false_abstain_rate']['rate']:.1%}")
    rule = image.get("prevalence_rule")
    if rule:
        share = rule["share_of_lines_with_p_yes"]
        lines.append(f"PREVALENCE RULE (secondary, labelled; P(yes) on {share:.0%} of lines)")
        if selection and "S_rule" in selection:
            lines.append(f"  S (selection score)                  {selection['S_rule']:.3f}")
        lines.append(f"  superclass macro balanced accuracy   {_fmt(rule['superclass']['balanced_accuracy'])}")
        for label_set, report in reports.items():
            ruled = report["conditions"]["image"]["model"]["prevalence_rule"]["rhythm"]["balanced_accuracy"]
            lines.append(f"  rhythm macro balanced accuracy       {_fmt(ruled)}   ({label_set})")
    vs = main["conditions"]["image"].get("vs_base")
    if vs:
        lines.append("VS BASE (ours minus base, paired by patient)")
        if selection and "S_minus_base" in selection:
            for key, name in (("S", "S (selection score)"), ("S_rule", "S under the prevalence rule")):
                if f"{key}_minus_base" in selection:
                    lines.append(f"  {name:30s} {selection[f'{key}_minus_base']:+.3f} "
                                 f"[{selection[f'{key}_minus_base_low']:+.3f}, "
                                 f"{selection[f'{key}_minus_base_high']:+.3f}]"
                                 + (f"   base S {selection['base_S']:.3f}" if key == "S" else ""))
        keys = ["superclass_balanced_accuracy", "rhythm_balanced_accuracy", "jaccard",
                "prevalence_rule_superclass_balanced_accuracy", "prevalence_rule_rhythm_balanced_accuracy"]
        for key in [k for k in keys if k in vs]:
            d = vs[key]
            lines.append(f"  {key:30s} {d['diff']:+.3f} [{d['diff_low']:+.3f}, {d['diff_high']:+.3f}]")
    return "\n".join(lines)


def headline(report: dict) -> dict:
    image = report["conditions"]["image"]["model"]
    out = {
        "superclass_balanced_accuracy": image["superclass"]["balanced_accuracy"]["estimate"],
        "rhythm_balanced_accuracy": image["rhythm"]["balanced_accuracy"]["estimate"],
        "jaccard": image["superclass"]["jaccard"],
        "superclass_macro_auroc": image["superclass"]["macro_auroc"]["estimate"],
        "heart_rate_mae": (image.get("heart_rate") or {}).get("mae"),
    }
    if "prevalence_rule" in image:
        for task in ("superclass", "rhythm"):
            out[f"prevalence_rule_{task}_balanced_accuracy"] = (
                image["prevalence_rule"][task]["balanced_accuracy"]["estimate"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", required=True, help="served model name: the base model or the LoRA's name")
    ap.add_argument("--rows", required=True,
                    help="eval rows written by build_dataset or fresh.sh: a path, or hf:<org>/<dataset>@<rev>:<path>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--image-root", type=Path, help="default: the folder of --rows")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--part", choices=("frozen", "fresh", "all"), default="frozen",
                    help="frozen: fold-10 rows of the final eval (default); fresh: the fresh-item half; all: every "
                    "row (fresh items from fresh.sh, fold 9, other sets)")
    ap.add_argument("--split-file", type=Path, default=SPLIT_FILE)
    ap.add_argument("--answer-route", choices=("user", "free"), default="user",
                    help="user: force the answer channel for every model (D14, default); free: let the model choose")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--conditions", default="image,blank,text_only",
                    help="add 'shuffled' for the another-patient's-image control")
    ap.add_argument("--controls", help="controls file from build_dataset --controls: a path or an hf: spec")
    ap.add_argument("--data-cache", type=Path, default=Path("~/.cache/inek3-eval").expanduser(),
                    help="where Hub eval data is downloaded")
    ap.add_argument("--base-out", type=Path, help="a finished run_eval --out of base on the same rows and seeds")
    ap.add_argument("--prevalence", type=Path, help="training prevalence JSON: adds the prevalence decision rule")
    ap.add_argument("--workers", type=int, default=32,
                    help="parallel requests; every measured predict rate used 32 (the jury allows 2 h per seed)")
    ap.add_argument("--api-key-env", default="")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    args.rows = resolve_data(args.rows, args.data_cache)
    args.controls = None if args.controls is None else resolve_data(args.controls, args.data_cache)
    image_root = (args.image_root or args.rows.parent).resolve()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    if not args.variant:  # evaluate scores one image variant at a time; run once per variant on a mixed file
        ap.error("--variant must name one variant (clean, photo or phone)")
    rows = [r for r in rows if r["variant"] == args.variant]
    rows = select_rows(rows, args.part, args.split_file)
    rows_path = write_rows(args.out, rows)
    label_sets = [s for s in LABEL_SETS if s == "rhythms" or all(s in r for r in rows)]
    route = "" if args.answer_route == "free" else args.answer_route
    setting = {"effort": args.reasoning_effort, "route": args.answer_route,
               "vllm_image": os.environ.get("VLLM_IMAGE", "unrecorded")}
    common = ["--base-url", args.base_url, "--model", args.model, "--reasoning-effort", args.reasoning_effort,
              "--max-tokens", str(args.max_tokens), "--workers", str(args.workers)]
    if route:
        common += ["--answer-route", route]
    if args.api_key_env:
        common += ["--api-key-env", args.api_key_env]

    prevalence = None if args.prevalence is None else sweep_readout.load_prevalence(args.prevalence)
    summary = {"model": args.model, "rows": len(rows), "part": args.part, "setting": setting, "seeds": {}}
    for seed in seeds:
        d = args.out / f"seed{seed}"
        preds = d / "preds.jsonl"
        _run("predict", "--rows", str(rows_path), "--out", str(preds), "--conditions", args.conditions,
             "--seed", str(seed), "--image-root", str(image_root), *common)
        reports = {}
        for label_set in label_sets:
            report_path = d / f"report-{label_set}.json"
            extra = ["--prevalence", str(args.prevalence)] if args.prevalence else []
            if args.base_out:
                extra += ["--base-preds", str(args.base_out / f"seed{seed}" / "preds.jsonl")]
            _run("evaluate", "--rows", str(rows_path), "--preds", str(preds), "--conditions", args.conditions,
                 "--variant", args.variant, "--truth-rhythms", label_set, "--out", str(report_path), *extra)
            reports[label_set] = json.loads(report_path.read_text())
        controls = None
        if args.controls:
            control_preds = d / "controls-preds.jsonl"
            _run("predict", "--rows", str(args.controls), "--out", str(control_preds), "--conditions", "image",
                 "--seed", str(seed), "--image-root", str(args.controls.parent.resolve()), *common)
            _run("evaluate", "--controls", "--rows", str(args.controls), "--preds", str(control_preds),
                 "--out", str(d / "report-controls.json"))
            controls = json.loads((d / "report-controls.json").read_text())
        base_preds = args.base_out / f"seed{seed}" / "preds.jsonl" if args.base_out else None
        selection = sweep_readout.selection(rows_path, preds, args.variant, prevalence, base_preds)
        text = block(args.model, seed, setting, reports, controls, selection)
        (d / "summary.txt").write_text(text + "\n")
        print(text, flush=True)
        summary["seeds"][seed] = {label_set: headline(r) for label_set, r in reports.items()}
        summary["seeds"][seed]["selection"] = selection

    # "selection" holds S and its paired difference (sweep_readout.selection); absent rate labels leave it None.
    parts = label_sets + (["selection"] if summary["seeds"][seeds[0]]["selection"] else [])
    summary["over_seeds"] = {
        part: {
            k: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)}
            for k in summary["seeds"][seeds[0]][part]
            if None not in (v := [summary["seeds"][s][part][k] for s in seeds])
        }
        for part in parts
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary["over_seeds"], indent=1))


if __name__ == "__main__":
    main()
