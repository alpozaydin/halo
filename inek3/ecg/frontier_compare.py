"""Score our ECG reader against frontier models on the same records with one parser, by a rule fixed in advance
(note notes/2026-12-10-egemertbalcik-frontier-preregistration.md in inek3-halo).

Inputs are stored answers only (no GPU, no API): our ``predict``/``run_eval`` answers and the answers
``frontier.py`` saved for each comparator, plus a rows file that carries the labels (``superclasses``, ``rhythms``,
``rhythms_rate``, ``heart_rate``, ``patient_id``). Every arm is read the same way:

- ``report.parse_answer`` on the answer text after one lenient rewrite of the box (``\\mathrm{X}``, ``\\text{X}`` and
  similar wrappers become ``X``; ``\\varnothing`` and ``\\emptyset`` become an empty set). The rewrite changes nothing
  in our answers; it keeps a comparator's LaTeX habit from voiding its box. The strict box is reported too;
- a statement line that is missing (refusal, API error, cut-off or unparsable answer) counts as the WRONG decision
  for that line. Reading it as "no" is reported as a sensitivity check;
- a comparator is scored on the records it was asked: the ids in its answers file, failed requests included.

Primary: superclass macro balanced accuracy (NORM, MI, STTC, CD, HYP; PTB-XL labels) from the written lines, ours
minus comparator, paired patient bootstrap (2,000 draws, seed 0), 95% interval. Secondary: rhythm macro BA on PTB-XL
labels and on rate labels, heart-rate MAE, Jaccard of the box (lenient and strict), complete answers, and matched
calibration: per class, the threshold on P(yes) or on the verbalised confidence that maximises BA on four patient
folds, applied to the fifth (the same procedure for every arm), with macro AUROC.

Wording (``wording``): "beats" when the lower bound is above 0 (a secondary comparator must also pass Holm at
one-sided 0.025 over the comparators); "trails" when the upper bound is below 0; "matches" (or "ties") only when the
whole interval lies inside +-3 points; otherwise "no clear difference" with the interval. Rhythm is worded on PTB-XL
labels; the rate labels follow our own convention, so they are worded only against a comparator whose answers carry
``prompt_arm`` P2 (it was given the definitions), and are reported only otherwise.

Usage:
  python -m inek3.ecg.frontier_compare --rows runs/ecg/rows.jsonl --ours ours=runs/ecg/seed0/preds.jsonl \\
      --arm astra=f10/preds-astra.jsonl [--arm carbon=f10/preds-carbon.jsonl ...] --primary astra --out f10.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from inek3.ecg.labels import RHYTHMS, SUPERCLASSES
from inek3.ecg.report import parse_answer

SUP, RHY = list(SUPERCLASSES), list(RHYTHMS)
MARGIN = 0.03  # "matches": the whole 95% interval inside +-3 points of superclass BA
PROMPT_MARGIN = 0.005  # the definitions prompt replaces our exact question only if it gains at least 0.5 points
KEYS = ("sup_ba", "sup_ba_missing_no", "rhy_ba_ptbxl", "rhy_ba_rate", "hr_mae", "jaccard", "jaccard_strict",
        "complete")
_WRAPPER = re.compile(r"\\(?:mathrm|text|textbf|mathbf|operatorname)\{([^{}]*)\}")
_EMPTY = re.compile(r"\\(?:varnothing|emptyset)")


def lenient_box(text: str) -> str:
    """The answer with LaTeX wrappers inside the box removed and an empty-set symbol read as an empty box."""
    return _EMPTY.sub("", _WRAPPER.sub(r"\1", text))


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_answers(path: Path, variant: str = "clean") -> dict[str, dict]:
    """The last image-condition answer per ECG of one variant (as evaluate.py keeps it)."""
    out = {}
    for r in read_jsonl(path):
        if r.get("condition", "image") == "image" and r.get("variant", variant) == variant:
            out[str(r["ecg_id"])] = r
    return out


class Arm:
    """Decisions, missing lines, scores, heart rate and boxes of one model on every record of ``ids``."""

    def __init__(self, answers: dict[str, dict], ids: list[str], rows: dict[str, dict]):
        n = len(ids)
        self.T_s = np.array([[c in rows[i]["superclasses"] for c in SUP] for i in ids], int).reshape(n, len(SUP))
        self.T_rp = np.array([[c in rows[i]["rhythms"] for c in RHY] for i in ids], int).reshape(n, len(RHY))
        self.rate_ok = np.array([rows[i].get("rhythms_rate") is not None for i in ids], bool)
        self.T_rr = np.array([[c in (rows[i].get("rhythms_rate") or []) for c in RHY] for i in ids], int).reshape(
            n, len(RHY))
        self.hr_t = np.array([np.nan if rows[i].get("heart_rate") is None else rows[i]["heart_rate"] for i in ids])
        self.D_s, self.M_s = np.zeros((n, len(SUP)), int), np.zeros((n, len(SUP)), bool)
        self.D_r, self.M_r = np.zeros((n, len(RHY)), int), np.zeros((n, len(RHY)), bool)
        self.P_s = np.full((n, len(SUP)), np.nan)
        self.hr_p = np.full(n, np.nan)
        self.J, self.J_strict, self.C = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        for k, i in enumerate(ids):
            a = answers.get(i) or {}
            text = "" if a.get("error") else (a.get("content") or "")
            read, strict = parse_answer(lenient_box(text)), parse_answer(text)
            probs = a.get("statement_probs") or {}
            for j, c in enumerate(SUP):
                self.M_s[k, j] = read.statements.get(c) is None
                self.D_s[k, j] = int(bool(read.statements.get(c)))
                if probs.get(c) is not None:
                    self.P_s[k, j] = probs[c]
            for j, c in enumerate(RHY):
                self.M_r[k, j] = read.statements.get(c) is None
                self.D_r[k, j] = int(bool(read.statements.get(c)))
            if read.heart_rate is not None:
                self.hr_p[k] = read.heart_rate
            truth = set(rows[i]["superclasses"])
            self.J[k], self.J_strict[k] = jaccard(truth, read.boxed), jaccard(truth, strict.boxed)
            self.C[k] = read.complete and not read.abstained
        self.W_s = np.where(self.M_s, 1 - self.T_s, self.D_s)  # a missing line is the wrong decision
        self.W_rp = np.where(self.M_r, 1 - self.T_rp, self.D_r)
        self.W_rr = np.where(self.M_r, 1 - self.T_rr, self.D_r)


def jaccard(truth: set[str], boxed: frozenset[str] | None) -> float:
    if boxed is None:
        return 0.0
    union = truth | boxed
    return len(truth & boxed) / len(union) if union else 1.0


def balanced_accuracy(T: np.ndarray, D: np.ndarray) -> float:
    """Macro BA over the classes that have both positives and negatives among the rows."""
    values = [0.5 * (D[T[:, j] == 1, j].mean() + (1 - D[T[:, j] == 0, j]).mean())
              for j in range(T.shape[1]) if 0 < T[:, j].sum() < len(T)]
    return float(np.mean(values)) if values else float("nan")


def scores(a: Arm, idx: np.ndarray) -> dict[str, float]:
    rate = idx[a.rate_ok[idx]]
    hr = idx[~np.isnan(a.hr_p[idx]) & ~np.isnan(a.hr_t[idx])]
    return {
        "sup_ba": balanced_accuracy(a.T_s[idx], a.W_s[idx]),
        "sup_ba_missing_no": balanced_accuracy(a.T_s[idx], a.D_s[idx]),
        "rhy_ba_ptbxl": balanced_accuracy(a.T_rp[idx], a.W_rp[idx]),
        "rhy_ba_rate": balanced_accuracy(a.T_rr[rate], a.W_rr[rate]) if len(rate) else float("nan"),
        "hr_mae": float(np.abs(a.hr_p[hr] - a.hr_t[hr]).mean()) if len(hr) else float("nan"),
        "jaccard": float(a.J[idx].mean()), "jaccard_strict": float(a.J_strict[idx].mean()),
        "complete": float(a.C[idx].mean()), "missing_lines": int(a.M_s[idx].sum() + a.M_r[idx].sum()),
    }


def auroc(t: np.ndarray, s: np.ndarray) -> float:
    ok = ~np.isnan(s)
    pos, neg = s[ok & (t == 1)], s[ok & (t == 0)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def macro_auroc(a: Arm, idx: np.ndarray) -> float:
    """Mean superclass AUROC of the scores (P(yes) or verbalised confidence) over classes that can be scored."""
    values = [v for j in range(len(SUP)) if not np.isnan(v := auroc(a.T_s[idx, j], a.P_s[idx, j]))]
    return float(np.mean(values)) if values else float("nan")


def patient_draws(idx: np.ndarray, patients: np.ndarray, n: int = 2000, seed: int = 0) -> list[np.ndarray]:
    """Bootstrap resamples of ``idx`` that draw whole patients."""
    _, inv = np.unique(patients[idx], return_inverse=True)
    clusters = [idx[inv == k] for k in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([clusters[k] for k in rng.integers(len(clusters), size=len(clusters))]) for _ in range(n)]


def cv_decisions(a: Arm, idx: np.ndarray, patients: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Superclass decisions from per-class thresholds that maximise BA on the other patient folds. A line with no
    score keeps its written decision (a missing line stays wrong)."""
    order = np.unique(patients[idx])
    np.random.default_rng(seed).shuffle(order)
    fold_of = {p: q % folds for q, p in enumerate(order)}
    f = np.array([fold_of[p] for p in patients[idx]])
    T, out = a.T_s[idx], a.W_s[idx].copy()
    for j in range(T.shape[1]):
        s = np.where(np.isnan(a.P_s[idx, j]), a.W_s[idx, j].astype(float), a.P_s[idx, j])
        for q in range(folds):
            train, test = f != q, f == q
            best, best_ba = 0.5, -1.0
            for cut in np.unique(s[train]):
                d, t = (s[train] >= cut).astype(int), T[train, j]
                if 0 < t.sum() < len(t):
                    ba = 0.5 * (d[t == 1].mean() + (1 - d[t == 0]).mean())
                    if ba > best_ba:
                        best, best_ba = cut, ba
            out[test, j] = (s[test] >= best).astype(int)
    return out


def holm(p_one_sided: dict[str, float], alpha: float = 0.025) -> dict[str, bool]:
    """Holm's step-down over the comparators: which one-sided "ours > comparator" tests pass."""
    passed, alive = {}, True
    for rank, name in enumerate(sorted(p_one_sided, key=p_one_sided.get)):
        alive = alive and p_one_sided[name] <= alpha / (len(p_one_sided) - rank)
        passed[name] = alive
    return passed


def wording(low: float, high: float, holm_pass: bool = True, margin: float = MARGIN) -> str:
    """The words the write-up may use for ours minus a comparator, from the 95% interval."""
    if low > 0 and holm_pass:
        return "beats"
    if high < 0:
        return "trails"
    if -margin <= low and high <= margin:
        return "matches"
    return "no clear difference"


def choose_prompt(ba_exact: float, ba_definitions: float, margin: float = PROMPT_MARGIN) -> str:
    """Fold-9 selection of the comparator's prompt for fold 10: the definitions arm (P2) only if it gains at least
    ``margin`` superclass BA over our exact question (P1); a smaller gain or a tie keeps the identical prompt."""
    return "P2" if ba_definitions - ba_exact >= margin else "P1"


def compare(rows_list: list[dict], ours: dict[str, dict], arms: dict[str, dict[str, dict]], primary: str,
            draws: int = 2000) -> dict:
    rows = {str(r["ecg_id"]): r for r in rows_list}
    ids = sorted(rows, key=int)
    patients = np.array([rows[i]["patient_id"] for i in ids])
    pos = {i: k for k, i in enumerate(ids)}
    mine = Arm(ours, ids, rows)
    result = {"rows": len(ids), "patients": int(len(set(patients))),
              "levels": {"ours": scores(mine, np.arange(len(ids)))}, "contrasts": {}}
    p_one_sided = {}
    for name, answers in arms.items():
        idx = np.array([pos[i] for i in ids if i in answers], int)
        theirs = Arm(answers, ids, rows)
        result["levels"][name] = {**scores(theirs, idx), "n": int(len(idx)),
                                  "api_errors": sum(1 for i in ids if i in answers and answers[i].get("error"))}
        a, b = scores(mine, idx), scores(theirs, idx)
        boot = [(scores(mine, d), scores(theirs, d)) for d in patient_draws(idx, patients, draws)]
        asked = [answers[i] for i in ids if i in answers]
        c = {"n": int(len(idx)), "patients": int(len(set(patients[idx]))),
             "definitions_given": bool(asked) and all(r.get("prompt_arm", "P1").startswith("P2") for r in asked)}
        for k in KEYS:
            v = np.array([x[k] - y[k] for x, y in boot])
            low, high = np.nanquantile(v, [0.025, 0.975])
            c[k] = {"ours": a[k], "them": b[k], "diff": a[k] - b[k], "low": float(low), "high": float(high),
                    "p_le0": float(np.mean(v <= 0))}
        mine_cv, theirs_cv = cv_decisions(mine, idx, patients), cv_decisions(theirs, idx, patients)
        local = {g: k for k, g in enumerate(idx)}
        T = mine.T_s[idx]
        v = []
        for d in patient_draws(idx, patients, draws):
            at = np.array([local[g] for g in d])
            v.append(balanced_accuracy(T[at], mine_cv[at]) - balanced_accuracy(T[at], theirs_cv[at]))
        low, high = np.quantile(v, [0.025, 0.975])
        ba_mine, ba_theirs = balanced_accuracy(T, mine_cv), balanced_accuracy(T, theirs_cv)
        c["matched_thresholds_sup_ba"] = {"ours": ba_mine, "them": ba_theirs, "diff": ba_mine - ba_theirs,
                                          "low": float(low), "high": float(high)}
        c["macro_auroc"] = {"ours": macro_auroc(mine, idx), "them": macro_auroc(theirs, idx)}
        result["contrasts"][name] = c
        p_one_sided[name] = c["sup_ba"]["p_le0"]
    passed = holm(p_one_sided)
    for name, c in result["contrasts"].items():
        s = c["sup_ba"]
        c["holm_pass"] = passed[name]
        c["claim"] = wording(s["low"], s["high"], True if name == primary else passed[name])
        for label in ("rhy_ba_ptbxl", "rhy_ba_rate"):
            c[f"claim_{label}"] = wording(c[label]["low"], c[label]["high"], passed[name] or name == primary)
        if not c["definitions_given"]:  # rate labels follow our convention; a comparator never told it is not beaten
            c["claim_rhy_ba_rate"] = "reported only (comparator not given the rate convention)"
    return result


def report(result: dict, primary: str) -> str:
    lines = [f"rows {result['rows']}, patients {result['patients']}; primary comparator {primary}"]
    for name, s in result["levels"].items():
        lines.append(f"  {name:10s} " + "  ".join(
            f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    for name, c in result["contrasts"].items():
        s = c["sup_ba"]
        lines.append(f"OURS - {name} (n {c['n']}, {c['patients']} patients): superclass BA {100 * s['diff']:+.1f} "
                     f"[{100 * s['low']:+.1f}, {100 * s['high']:+.1f}] -> {c['claim'].upper()}"
                     + ("" if name == primary else f" (Holm {'pass' if c['holm_pass'] else 'fail'})"))
        for k in KEYS[1:]:
            d, f = c[k], (1 if k == "hr_mae" else 100)
            lines.append(f"     {k:18s} ours {f * d['ours']:.2f}  them {f * d['them']:.2f}  diff {f * d['diff']:+.2f} "
                         f"[{f * d['low']:+.2f}, {f * d['high']:+.2f}]"
                         + (f" -> {c['claim_' + k]}" if k.startswith("rhy") else ""))
        m = c["matched_thresholds_sup_ba"]
        lines.append(f"     matched thresholds: superclass BA {100 * m['diff']:+.1f} [{100 * m['low']:+.1f}, "
                     f"{100 * m['high']:+.1f}]; macro AUROC ours {c['macro_auroc']['ours']:.3f} "
                     f"them {c['macro_auroc']['them']:.3f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="rows with labels (run_eval's rows.jsonl, rows500.jsonl)")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--ours", required=True, help="NAME=answers.jsonl[.gz] of our model")
    ap.add_argument("--arm", action="append", default=[], help="NAME=answers.jsonl[.gz] of a comparator")
    ap.add_argument("--primary", required=True, help="the comparator the headline claim is about")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [r for r in read_jsonl(args.rows) if r.get("variant", args.variant) == args.variant]
    ours = load_answers(Path(args.ours.split("=", 1)[1]), args.variant)
    arms = {spec.split("=", 1)[0]: load_answers(Path(spec.split("=", 1)[1]), args.variant) for spec in args.arm}
    if args.primary not in arms:
        ap.error(f"--primary {args.primary} is not one of the --arm names")
    result = compare(rows, ours, arms, args.primary, args.draws)
    args.out.write_text(json.dumps(result, indent=1))
    print(report(result, args.primary))


if __name__ == "__main__":
    main()
