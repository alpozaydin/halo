"""Score saved answers to ECGBench ``ptb-test`` rows (``inek3.ecg.ecgbench``) with ECGBench's PTB-XL Super metrics.

The metrics are those of PULSE's ``evaluate_ecgbench.py`` (AIMedLab/PULSE, dev@48fba259), on the classes the gold sets
name: ``auc`` is the mean per-class ROC AUC of the 0/1 predictions, which is (sensitivity + specificity) / 2; ``f1``
the mean per-class F1; ``hl`` the Hamming loss. Two readers turn an answer into a superclass set:

- ``ours``: the box as ``report.parse_answer`` reads it, so ``evaluate`` sees the same box;
- ``theirs``: PULSE's case-sensitive substring match of the class names in the raw text. An answer in our format names
  all five classes whatever it says, so this reader gives it 50.

Every gold item is scored. One with no answer (``missing``) or whose answer the reader gets no set from (``unparsed``:
no valid box for ``ours``, no class name for ``theirs``) counts as the empty set. Both are counted and listed.
``format`` is the share of all items answered in our format (nine lines, box and heart rate, no abstention, as
``sweep_readout`` counts ``complete``) and in ECGBench's (class names separated by semicolons and nothing else).
Intervals resample patients. Strata under ``MIN_STRATUM`` items show their size only.

Usage:
  python -m inek3.ecg.ecgbench_score --build <ecgbench build folder> --preds <preds.jsonl[.gz]> --variant ecgb-up \\
      --out <json>
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inek3.ecg.ecgbench import VARIANTS, parse_ecg_id, parse_gold
from inek3.ecg.evaluate import N_BOOT
from inek3.ecg.frontier_compare import read_jsonl
from inek3.ecg.labels import SUPERCLASSES
from inek3.ecg.metrics import cluster_bootstrap, wilson_interval
from inek3.ecg.report import parse_answer

logger = logging.getLogger(__name__)

METRICS = ("auc", "f1", "hl")
MIN_STRATUM = 30


@dataclass(frozen=True)
class Item:
    """One gold item: its ECG, patient, gold superclass set and the value of each stratum as text."""

    ecg_id: int
    patient_id: int
    gold: frozenset[str]
    strata: dict[str, str]


def load_items(build: Path, variant: str) -> list[Item]:
    """The gold items of an ``ecgbench build`` folder by ``ecg_id``, with the patients of the ``variant`` rows. Raises
    SystemExit unless gold, rows and strata cover the same ECGs: an item with no row was never asked."""
    gold = {parse_ecg_id(g["id"]): parse_gold(g["gold"]) for g in read_jsonl(build / "gold.jsonl")}
    patients = {r["ecg_id"]: r["patient_id"] for r in read_jsonl(build / "rows.jsonl") if r["variant"] == variant}
    strata = {int(k): v for k, v in json.loads((build / "strata.json").read_text()).items()}
    for name, ids in ((f"the '{variant}' rows of rows.jsonl", patients), ("strata.json", strata)):
        if ids.keys() != gold.keys():
            raise SystemExit(f"{build}: gold.jsonl and {name} cover different ECGs: {len(gold.keys() - ids.keys())} "
                             f"only in gold, {len(ids.keys() - gold.keys())} only in the other")
    return [Item(i, patients[i], gold[i], {k: v if isinstance(v, str) else json.dumps(v)
                                           for k, v in strata[i].items()}) for i in sorted(gold)]


def load_answers(path: Path, variant: str, ecg_ids: set[int]) -> dict[int, str]:
    """The answer text per ECG under the ``image`` condition of ``variant``. Raises SystemExit when there is none, when
    an ECG has two answers (which one counts would be a choice) or when an answer is to no gold item."""
    preds = [p for p in read_jsonl(path) if p["variant"] == variant and p["condition"] == "image"]
    if not preds:
        raise SystemExit(f"{path} holds no 'image' answer to '{variant}' rows")
    answers = {p["ecg_id"]: p["content"] or "" for p in preds}
    if len(answers) != len(preds):
        repeated = [i for i, n in Counter(p["ecg_id"] for p in preds).items() if n > 1]
        raise SystemExit(f"{path} answers {len(repeated)} '{variant}' ECGs more than once, e.g. ECG {repeated[0]}")
    stray = sorted(answers.keys() - ecg_ids)
    if stray:
        raise SystemExit(f"{path} answers {len(stray)} '{variant}' ECGs that are no gold item, e.g. ECG {stray[0]}")
    return answers


def read_ours(text: str) -> frozenset[str] | None:
    """The boxed superclass set; None without a valid box."""
    return parse_answer(text).boxed


def read_theirs(text: str) -> frozenset[str] | None:
    """PULSE's reader: every class whose name occurs anywhere in ``text``; None when none does."""
    return frozenset(c for c in SUPERCLASSES if c in text) or None


READERS: dict[str, Callable[[str], frozenset[str] | None]] = {"ours": read_ours, "theirs": read_theirs}


def in_our_format(text: str) -> bool:
    parsed = parse_answer(text)
    return parsed.complete and parsed.heart_rate is not None and not parsed.abstained


def in_their_format(text: str) -> bool:
    """Whether ``text`` would be a valid ECGBench gold answer."""
    try:
        parse_gold(text)
    except ValueError:
        return False
    return True


def to_matrix(sets: list[frozenset[str]]) -> np.ndarray:
    """One boolean row per set, one column per superclass."""
    return np.array([[c in s for c in SUPERCLASSES] for s in sets], dtype=bool).reshape(-1, len(SUPERCLASSES))


def per_class(truth: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUC and F1 per superclass; both NaN for a class ``truth`` never holds, AUC NaN for one it always holds."""
    positives = truth.sum(axis=0)
    negatives = len(truth) - positives
    tp, fp = (truth & pred).sum(axis=0), (~truth & pred).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (tp / positives + 1 - fp / negatives) / 2
        f1 = np.where(positives > 0, 2 * tp / (positives + tp + fp), np.nan)
    return auc, f1


def score(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """ECGBench's AUC, F1 and Hamming loss. Like PULSE's label binarizer, only classes present in ``truth`` count."""
    seen = truth.any(axis=0)
    auc, f1 = (values[np.isfinite(values)] for values in per_class(truth, pred))
    return {"auc": float(auc.mean()) if len(auc) else np.nan, "f1": float(f1.mean()) if len(f1) else np.nan,
            "hl": float((truth != pred)[:, seen].mean()) if seen.any() else np.nan}


def summarize(truth: np.ndarray, pred: np.ndarray, patients: np.ndarray, n_boot: int) -> dict:
    """The three metrics with patient-bootstrap intervals, then AUC and F1 per class."""
    auc, f1 = per_class(truth, pred)
    return {
        "n": len(truth),
        **{m: cluster_bootstrap(lambda idx, m=m: score(truth[idx], pred[idx])[m], patients, n_boot) for m in METRICS},
        "per_class": {c: {"auc": float(a), "f1": float(f), "positives": int(k)}
                      for c, a, f, k in zip(SUPERCLASSES, auc, f1, truth.sum(axis=0), strict=True)},
    }


def build_report(items: list[Item], answers: dict[int, str], n_boot: int = N_BOOT) -> dict:
    """Every count and metric of one answer file on all ``items``, under both readers."""
    texts = [answers.get(item.ecg_id) for item in items]
    given = [text for text in texts if text is not None]
    truth = to_matrix([item.gold for item in items])
    patients = np.array([item.patient_id for item in items])
    strata = {name: np.array([item.strata[name] for item in items]) for name in items[0].strata}
    report = {
        "items": len(items),
        "patients": len(set(patients.tolist())),
        "missing": [item.ecg_id for item, text in zip(items, texts, strict=True) if text is None],
        "abstained": sum(parse_answer(text).abstained for text in given),
        "format": {"ours": wilson_interval(sum(map(in_our_format, given)), len(items)),
                   "theirs": wilson_interval(sum(map(in_their_format, given)), len(items))},
        "readers": {},
    }
    for name, reader in READERS.items():
        sets = [frozenset() if text is None else reader(text) for text in texts]
        pred = to_matrix([s or frozenset() for s in sets])
        by_stratum: dict[str, dict] = {}
        for stratum, values in strata.items():
            by_stratum[stratum] = {}
            for value in np.unique(values).tolist():
                at = np.flatnonzero(values == value)
                by_stratum[stratum][value] = ({"n": len(at)} if len(at) < MIN_STRATUM else
                                              summarize(truth[at], pred[at], patients[at], n_boot))
        report["readers"][name] = {
            "unparsed": [item.ecg_id for item, s in zip(items, sets, strict=True) if s is None],
            "all_five": int(pred.all(axis=1).sum()),
            "overall": summarize(truth, pred, patients, n_boot),
            "strata": by_stratum,
        }
    return report


def _line(entry: dict) -> str:
    """The metrics of a ``summarize`` entry in points, as ECGBench prints them."""
    if "auc" not in entry:
        return f"n={entry['n']}: under {MIN_STRATUM} items, not scored"
    return f"n={entry['n']}: " + "  ".join(
        f"{m.upper()} {100 * entry[m]['estimate']:.1f} [{100 * entry[m]['low']:.1f}, {100 * entry[m]['high']:.1f}]"
        for m in METRICS)


def log_report(report: dict) -> None:
    n, asked = report["items"], report["question"]
    logger.info(f"{report['variant']} ({asked} question): {n} items, {report['patients']} patients, "
                f"{len(report['missing'])} missing (scored as the empty set), {report['abstained']} abstained")
    for name, rate in report["format"].items():
        logger.info(f"  in {name} format{' (asked)' if name == asked else ''}: {rate['k']}/{n} "
                    f"({100 * rate['rate']:.1f}%)")
    for name, entry in report["readers"].items():
        logger.info(f"  reader {name}: {_line(entry['overall'])} | {len(entry['unparsed'])} unparsed (scored as the "
                    f"empty set), {entry['all_five']} with all five classes")
        logger.info("    per-class AUC: " + "  ".join(f"{c} {100 * v['auc']:.1f}"
                                                      for c, v in entry["overall"]["per_class"].items()))
        for stratum, values in entry["strata"].items():
            for value, scored in values.items():
                logger.info(f"    {stratum}={value} {_line(scored)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, required=True,
                    help="the --out-dir of 'ecgbench build': gold.jsonl, rows.jsonl and strata.json")
    ap.add_argument("--preds", type=Path, required=True, help="answers written by predict, .jsonl or .jsonl.gz")
    ap.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    ap.add_argument("--out", type=Path, required=True, help="JSON report")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    items = load_items(args.build, args.variant)
    answers = load_answers(args.preds, args.variant, {item.ecg_id for item in items})
    report = {"build": str(args.build), "preds": str(args.preds), "variant": args.variant,
              "question": VARIANTS[args.variant][1], **build_report(items, answers)}
    log_report(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
