"""Score saved ECG reads against the reference labels, and compare two models on the same ECGs.

Statement scores are P(yes) where the answer carried log-probabilities, else the 0/1 decision (AUROC then falls back
to a single-threshold ROC). Confidence intervals resample patients. ``gate`` repeats the Dec 7 probe's single-label
accuracy so the pilot can be checked against decision D7; the probe was class-balanced, so balanced accuracy (mean
per-class recall) is its comparable figure on a split with natural prevalence.

Abstention. On real ECGs an ``Unreadable:`` answer has no statement lines, so it counts as "no" on every statement
(score 0.5 where no probability was read) and its box is empty; its share is reported as ``false_abstain_rate``. On
inputs with no readable ECG (the ``blank`` and ``text_only`` conditions, or a controls file from
``build_dataset --controls``) each answer is one of: an explicit abstention, a false read (any "yes", a heart rate
above 0 or a non-empty box) or silent (neither, as base's "all no, 0 bpm, \\boxed{}"). The rates are format-free on
the false-read side, so base and our model are scored by the same rule.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from inek3.ecg.labels import RHYTHMS, SUPERCLASSES, read_ecg_ids
from inek3.ecg.metrics import (
    binary_rates,
    cluster_bootstrap,
    jaccard,
    macro_auroc,
    macro_f1,
    mae_with_coverage,
    paired_cluster_bootstrap,
    per_class_auroc,
    wilson_interval,
)
from inek3.ecg.report import is_false_read, parse_answer

logger = logging.getLogger(__name__)

N_BOOT = 2000


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_predictions(path: Path) -> list[dict]:
    """Saved predictions with the decisions, heart rate and box parsed again from ``content`` by the current parser."""
    preds = read_jsonl(path)
    for pred in preds:
        parsed = parse_answer(pred["content"])
        pred["statements"], pred["heart_rate"] = parsed.statements, parsed.heart_rate
        pred["boxed"] = None if parsed.boxed is None else sorted(parsed.boxed)
        pred["abstained"], pred["false_read"] = parsed.abstained, is_false_read(parsed)
    return preds


def _statement_score(pred: dict, name: str) -> float:
    """P(yes) if read from log-probabilities, else the 0/1 decision, else 0.5 for a statement the answer left out."""
    if pred["statement_probs"].get(name) is not None:
        return pred["statement_probs"][name]
    decision = pred["statements"].get(name)
    return 0.5 if decision is None else float(decision)


def select_truth(rows: list[dict], field: str) -> list[dict]:
    """Rows scored against the rhythm set in ``field``; rows whose ``field`` is null (left out by that rule) drop."""
    if field == "rhythms":
        return rows
    missing = [r["ecg_id"] for r in rows if field not in r]
    if missing:
        raise KeyError(f"{len(missing)} rows have no '{field}' field, e.g. ECG {missing[0]}; rebuild with --twelve-sl")
    kept = [{**r, "rhythms": r[field]} for r in rows if r[field] is not None]
    # Every metric of this run (superclasses and heart rate too) covers only the kept rows; report superclass and
    # heart-rate numbers from the run with the default field, which keeps every row.
    logger.info(f"truth rhythms from '{field}': {len(kept)} of {len(rows)} rows kept")
    return kept


def build_table(rows: list[dict], preds: list[dict], condition: str) -> dict:
    """Align predictions for ``condition`` with the reference rows, keyed by (ecg_id, variant); every row must have one."""
    by_key = {(p["ecg_id"], p["variant"]): p for p in preds if p["condition"] == condition}
    missing = [(r["ecg_id"], r["variant"]) for r in rows if (r["ecg_id"], r["variant"]) not in by_key]
    if missing:
        raise KeyError(f"{len(missing)} rows have no '{condition}' prediction, e.g. {missing[0]}; run predict first")
    aligned = [by_key[(r["ecg_id"], r["variant"])] for r in rows]
    names = RHYTHMS + SUPERCLASSES
    truth = np.array([[n in set(r["rhythms"]) | set(r["superclasses"]) for n in names] for r in rows], dtype=int)
    decision = np.array([[bool(p["statements"].get(n)) for n in names] for p in aligned], dtype=int)
    score = np.array([[_statement_score(p, n) for n in names] for p in aligned], dtype=float)
    return {
        "names": names,
        "truth": truth,
        "decision": decision,
        "decision_known": np.array([[p["statements"].get(n) is not None for n in names] for p in aligned]),
        "score": score,
        "prob_known": np.array([[p["statement_probs"].get(n) is not None for n in names] for p in aligned]),
        "complete": np.array([all(p["statements"].get(n) is not None for n in names) and p["boxed"] is not None
                              for p in aligned]),
        "boxed": [None if p["boxed"] is None else set(p["boxed"]) for p in aligned],
        "true_sets": [set(r["superclasses"]) for r in rows],
        "hr_true": np.array([np.nan if r["heart_rate"] is None else r["heart_rate"] for r in rows], dtype=float),
        "hr_pred": np.array([np.nan if p["heart_rate"] is None else p["heart_rate"] for p in aligned], dtype=float),
        "groups": np.array([r["patient_id"] for r in rows]),
        "abstained": np.array([bool(p.get("abstained")) for p in aligned]),
        "rows": rows,
    }


def _columns(table: dict, names: tuple[str, ...]) -> list[int]:
    return [table["names"].index(n) for n in names]


def _macro_auroc_on(table: dict, names: tuple[str, ...]):
    cols = _columns(table, names)
    return lambda idx: macro_auroc(table["truth"][np.ix_(idx, cols)], table["score"][np.ix_(idx, cols)])


def _balanced(right: np.ndarray, labels: list[str]) -> float:
    """Mean over the classes present of the share of their rows that are right."""
    if not len(labels):
        return np.nan
    labels = np.asarray(labels)
    return float(np.mean([right[labels == c].mean() for c in np.unique(labels)]))


def _balanced_accuracy_on(table: dict, names: tuple[str, ...], decision: str = "decision"):
    """Macro balanced accuracy of the yes/no decisions: per class (sensitivity + specificity) / 2, averaged over the
    classes with both positives and negatives in the resample. Any constant answer scores 0.5, so its floor is fixed;
    on hard labels it equals ECGBench's "PTB-XL Super AUC"."""
    cols = _columns(table, names)

    def statistic(idx: np.ndarray) -> float:
        truth, dec = table["truth"][np.ix_(idx, cols)], table[decision][np.ix_(idx, cols)]
        values = [0.5 * (dec[truth[:, j] == 1, j].mean() + (1 - dec[truth[:, j] == 0, j]).mean())
                  for j in range(len(cols)) if 0 < truth[:, j].sum() < len(idx)]
        return float(np.mean(values)) if values else np.nan

    return statistic


def _jaccard_on(table: dict):
    pairs = zip(table["true_sets"], table["boxed"], strict=True)
    scores = np.array([0.0 if b is None else jaccard(t, b) for t, b in pairs])
    return lambda idx: float(scores[idx].mean())


def with_prevalence_rule(table: dict, prevalence: dict[str, float]) -> dict:
    """The table with a second decision matrix: "yes" when P(yes) read from log-probabilities is at least the class's
    training prevalence; the model's own line where no P(yes) was read. A read-out rule, not a change to the text."""
    pi = np.array([prevalence[n] for n in table["names"]], dtype=float)
    ruled = np.where(table["prob_known"], (table["score"] >= pi).astype(int), table["decision"])
    return {**table, "decision_prevalence": ruled}


def floors(rows: list[dict]) -> dict:
    """What answers that ignore the image score on these rows: always "SR, NORM" with the median heart rate, all yes,
    and all no. Balanced accuracy is 0.5 for every constant answer."""
    true_sets = [set(r["superclasses"]) for r in rows]
    sup = np.array([[n in s for n in SUPERCLASSES] for s in true_sets], dtype=int)
    rhy = np.array([[n in set(r["rhythms"]) for n in RHYTHMS] for r in rows], dtype=int)
    hr = np.array([np.nan if r["heart_rate"] is None else r["heart_rate"] for r in rows], dtype=float)
    median = float(np.nanmedian(hr)) if not np.all(np.isnan(hr)) else np.nan
    return {
        "jaccard_always_norm": float(np.mean([jaccard(s, {"NORM"}) for s in true_sets])),
        "superclass_macro_f1_all_yes": float(macro_f1(sup, np.ones_like(sup))),
        "rhythm_macro_f1_all_yes": float(macro_f1(rhy, np.ones_like(rhy))),
        "heart_rate_mae_predict_median": float(np.nanmean(np.abs(hr - median))) if np.isfinite(median) else None,
        "heart_rate_median_of_rows": median,
        "balanced_accuracy_constant": 0.5,
    }


def resolve_gate(table: dict) -> dict:
    """The Dec 7 probe's metrics: accuracy on single-superclass ECGs (boxed set) and single-rhythm ECGs (argmax),
    raw and balanced."""
    single_super = [i for i, s in enumerate(table["true_sets"]) if len(s) == 1]
    super_right = np.array([table["boxed"][i] == table["true_sets"][i] for i in single_super], dtype=bool)
    super_labels = [next(iter(table["true_sets"][i])) for i in single_super]
    super_acc = float(super_right.mean()) if single_super else np.nan
    cols = _columns(table, RHYTHMS)
    rhythm_truth = table["truth"][:, cols]
    single_rhythm = np.flatnonzero(rhythm_truth.sum(axis=1) == 1)
    scores = table["score"][np.ix_(single_rhythm, cols)]
    answered = table["decision_known"][np.ix_(single_rhythm, cols)].all(axis=1)
    unique_top = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
    # A row counts as right only if every rhythm line was answered and one statement scores strictly highest;
    # argmax alone would hand ties and empty answers to SR, the first and most common class.
    right = answered & unique_top & (scores.argmax(axis=1) == rhythm_truth[single_rhythm].argmax(axis=1))
    rhythm_acc = float(np.mean(right)) if len(single_rhythm) else np.nan
    rhythm_labels = [RHYTHMS[j] for j in rhythm_truth[single_rhythm].argmax(axis=1)]
    return {"superclass_acc": super_acc, "superclass_balanced_acc": _balanced(super_right, super_labels),
            "n_superclass": len(single_super), "rhythm_acc": rhythm_acc,
            "rhythm_balanced_acc": _balanced(right, rhythm_labels), "n_rhythm": int(len(single_rhythm))}


def summarize(table: dict) -> dict:
    """Every endpoint of one model under one condition, with patient-bootstrap CIs on the macro scores."""
    groups = table["groups"]
    out = {"n": len(groups), "complete_rate": float(table["complete"].mean())}
    for task, names in (("superclass", SUPERCLASSES), ("rhythm", RHYTHMS)):
        cols = _columns(table, names)
        truth, score, decision = (table[k][:, cols] for k in ("truth", "score", "decision"))
        out[task] = {
            "balanced_accuracy": cluster_bootstrap(_balanced_accuracy_on(table, names), groups, n_boot=N_BOOT),
            "macro_auroc": cluster_bootstrap(_macro_auroc_on(table, names), groups, n_boot=N_BOOT),
            "macro_f1": float(macro_f1(truth, decision)),
            "per_class": {
                n: {"auroc": a, "prevalence": float(truth[:, j].mean()), **binary_rates(truth[:, j], decision[:, j])}
                for j, (n, a) in enumerate(zip(names, per_class_auroc(truth, score), strict=True))
            },
        }
    boxed = table["boxed"]
    out["superclass"]["jaccard"] = float(np.mean([0.0 if b is None else jaccard(t, b)
                                                  for t, b in zip(table["true_sets"], boxed, strict=True)]))
    out["superclass"]["jaccard_ci"] = cluster_bootstrap(_jaccard_on(table), groups, n_boot=N_BOOT)
    out["superclass"]["exact_set"] = float(np.mean([b == t for t, b in zip(table["true_sets"], boxed, strict=True)]))
    super_cols = _columns(table, SUPERCLASSES)
    line_sets = [{SUPERCLASSES[j] for j in np.flatnonzero(row)} for row in table["decision"][:, super_cols]]
    out["superclass"]["lines_vs_box_disagree"] = float(np.mean([b is not None and b != s
                                                                for b, s in zip(boxed, line_sets, strict=True)]))
    if not np.all(np.isnan(table["hr_true"])):
        out["heart_rate"] = mae_with_coverage(table["hr_true"], table["hr_pred"])
    if "decision_prevalence" in table:
        rule = {"share_of_lines_with_p_yes": float(table["prob_known"].mean())}
        for task, names in (("superclass", SUPERCLASSES), ("rhythm", RHYTHMS)):
            cols = _columns(table, names)
            truth, dec = table["truth"][:, cols], table["decision_prevalence"][:, cols]
            rule[task] = {
                "balanced_accuracy": cluster_bootstrap(_balanced_accuracy_on(table, names, "decision_prevalence"),
                                                       groups, n_boot=N_BOOT),
                "macro_f1": float(macro_f1(truth, dec)),
                "per_class": {n: binary_rates(truth[:, j], dec[:, j]) for j, n in enumerate(names)},
            }
        out["prevalence_rule"] = rule
    out["gate"] = resolve_gate(table)
    out["false_abstain_rate"] = wilson_interval(int(table["abstained"].sum()), len(groups))
    return out


def outcome(pred: dict) -> str:
    """``abstain``, ``false_read`` or ``silent`` for an answer to an input with no readable ECG. An answer that both
    abstains and reads counts as a false read: the reader would still see the claims."""
    if pred["false_read"]:
        return "false_read"
    return "abstain" if pred["abstained"] else "silent"


def summarize_no_ecg(preds: list[dict]) -> dict:
    """Abstention on inputs that hold no readable ECG, with Wilson intervals, and how many distinct answers lie
    behind them (a shared blank or text-only request is one answer copied to every row)."""
    kinds = [outcome(p) for p in preds]
    n = len(kinds)
    return {
        "n": n,
        "n_distinct_answers": len({p["content"] for p in preds}),
        **{f"{k}_rate": wilson_interval(kinds.count(k), n) for k in ("abstain", "false_read", "silent")},
    }


def summarize_controls(rows: list[dict], preds: list[dict]) -> dict:
    """Per control kind and per ``expect`` group of a controls file: the abstention outcomes and the false-abstention
    rate. The gate reads ``abstain`` (abstention) and ``read`` (false abstention); ``abstain_heldout`` and ``report``
    are reported only."""
    by_key = {(p["ecg_id"], p["variant"]): p for p in preds if p["condition"] == "image"}
    missing = [(r["ecg_id"], r["variant"]) for r in rows if (r["ecg_id"], r["variant"]) not in by_key]
    if missing:
        raise KeyError(f"{len(missing)} control rows have no 'image' prediction, e.g. {missing[0]}")
    out: dict = {"by_kind": {}, "by_expect": {}}
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["expect"], r["control_kind"]), []).append(by_key[(r["ecg_id"], r["variant"])])
        groups.setdefault((r["expect"], "*"), []).append(by_key[(r["ecg_id"], r["variant"])])
    for (expect, kind), group in sorted(groups.items()):
        entry = summarize_no_ecg(group)
        entry["false_abstain_rate"] = wilson_interval(sum(p["abstained"] for p in group), len(group))
        (out["by_expect"] if kind == "*" else out["by_kind"])[expect if kind == "*" else kind] = {
            "expect": expect, **entry}
    return out


def compare(base: dict, tuned: dict) -> dict:
    """Paired patient-bootstrap difference (tuned minus base) of each task's macro-AUROC on the same ECGs."""
    if [r["ecg_id"] for r in base["rows"]] != [r["ecg_id"] for r in tuned["rows"]]:
        raise ValueError("the two tables cover different ECGs; build both from the same rows file")
    out = {
        task: paired_cluster_bootstrap(_macro_auroc_on(base, names), _macro_auroc_on(tuned, names), base["groups"],
                                       n_boot=N_BOOT)
        for task, names in (("superclass", SUPERCLASSES), ("rhythm", RHYTHMS))
    }
    for task, names in (("superclass", SUPERCLASSES), ("rhythm", RHYTHMS)):
        out[f"{task}_balanced_accuracy"] = paired_cluster_bootstrap(
            _balanced_accuracy_on(base, names), _balanced_accuracy_on(tuned, names), base["groups"], n_boot=N_BOOT)
    out["jaccard"] = paired_cluster_bootstrap(_jaccard_on(base), _jaccard_on(tuned), base["groups"], n_boot=N_BOOT)
    if "decision_prevalence" in base and "decision_prevalence" in tuned:  # the rule applied to both sides alike
        for task, names in (("superclass", SUPERCLASSES), ("rhythm", RHYTHMS)):
            out[f"prevalence_rule_{task}_balanced_accuracy"] = paired_cluster_bootstrap(
                _balanced_accuracy_on(base, names, "decision_prevalence"),
                _balanced_accuracy_on(tuned, names, "decision_prevalence"), base["groups"], n_boot=N_BOOT)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True, help="the split JSONL the predictions were made on")
    ap.add_argument("--preds", type=Path, required=True, help="predictions of the model to score")
    ap.add_argument("--base-preds", type=Path, help="predictions of the base model, for the paired comparison")
    ap.add_argument("--conditions", default="image")
    ap.add_argument("--variant", default="clean", help="score only rows of this image variant")
    ap.add_argument("--exclude-ecg-ids", type=Path,
                    help="drop these ECGs: JSONL with ecg_id, one id per line, or a TSV such as "
                    "splits/fold10-excluded.tsv")
    ap.add_argument("--truth-rhythms", choices=("rhythms", "rhythms_ptbxl", "rhythms_rate"), default="rhythms",
                    help="row field holding the reference rhythm set; rows where it is null are left out")
    ap.add_argument("--out", type=Path, required=True, help="JSON report")
    ap.add_argument("--controls", action="store_true", help="--rows is a controls file: report abstention only")
    ap.add_argument("--prevalence", type=Path,
                    help="JSON {statement: training prevalence} (inek3.ecg.prevalence): also report the prevalence "
                    "decision rule as a second, separately labelled condition. Off by default")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.controls:
        report = summarize_controls(read_jsonl(args.rows), read_predictions(args.preds))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=float))
        for name, entry in report["by_expect"].items():
            logger.info(f"controls expecting {name}: n={entry['n']} abstain {entry['abstain_rate']['rate']:.3f} "
                        f"false read {entry['false_read_rate']['rate']:.3f}")
        logger.info(f"wrote {args.out}")
        return

    rows = select_truth([r for r in read_jsonl(args.rows) if r["variant"] == args.variant], args.truth_rhythms)
    if args.exclude_ecg_ids:
        drop = read_ecg_ids(args.exclude_ecg_ids)
        rows = [r for r in rows if r["ecg_id"] not in drop]
    preds = read_predictions(args.preds)
    prevalence = None if args.prevalence is None else json.loads(args.prevalence.read_text())["prevalence"]
    report = {"rows": str(args.rows), "variant": args.variant, "truth_rhythms": args.truth_rhythms,
              "n_ecgs": len(rows), "floors": floors(rows), "conditions": {}}
    for condition in args.conditions.split(","):
        table = build_table(rows, preds, condition)
        if prevalence is not None:
            table = with_prevalence_rule(table, prevalence)
        entry = {"model": summarize(table)}
        if condition in ("blank", "text_only"):
            keys = {(r["ecg_id"], r["variant"]) for r in rows}
            entry["no_ecg"] = summarize_no_ecg([p for p in preds if p["condition"] == condition
                                                and (p["ecg_id"], p["variant"]) in keys])
        if args.base_preds:
            base_table = build_table(rows, read_predictions(args.base_preds), condition)
            if prevalence is not None:
                base_table = with_prevalence_rule(base_table, prevalence)
            entry["vs_base"] = compare(base_table, table)
        report["conditions"][condition] = entry
        model = entry["model"]
        logger.info(f"{condition}: superclass macro-AUROC {model['superclass']['macro_auroc']['estimate']:.3f} "
              f"[{model['superclass']['macro_auroc']['low']:.3f}, {model['superclass']['macro_auroc']['high']:.3f}], "
              f"rhythm {model['rhythm']['macro_auroc']['estimate']:.3f}, gate {model['gate']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float))
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
