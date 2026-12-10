"""Fold-9 read-out of the full-SFT checkpoint sweep (A2.2) and the pre-registered checkpoint rule (r6-evalplan R3,
steps 1-4; note 2026-12-10-egemertbalcik-checkpoint-selection).

Inputs are stored answers only (no GPU): one file per checkpoint, ``c<step>-val.jsonl`` or ``.jsonl.gz``, written by
``predict_lora`` with ``--variant clean --conditions image --answer-route user`` on the 500 fold-9 gate records.

Per checkpoint, on the clean variant, image condition, all 500 records (486 patients):
- decisions come from the team's ``report.parse_answer`` on the answer text (what the jury reads);
- ``sup_ba``: superclass macro balanced accuracy on PTB-XL labels (NORM, MI, STTC, CD, HYP);
- ``rhy_ba_rate``: rhythm macro balanced accuracy on the rate-consistent labels (SR, AFIB, STACH, SBRAD), over the
  records whose ``rhythms_rate`` is not null (the rate rule gives a label);
- ``S`` = mean of ``sup_ba`` and ``rhy_ba_rate``; points = S x 100;
- ``complete``: share of records whose answer has all nine statement lines, a parseable \\boxed{} set
  (``ParsedRead.complete``) and a heart-rate line, and does not abstain;
- ``hr_mae``: mean absolute error of the written heart rate against the 12SL rate, over records where both exist;
- ``jaccard``: box vs PTB-XL superclasses (a missing or void box counts 0);
- AFIB sensitivity, specificity and positives on the rate labels; per-class balanced accuracy;
- ``*_rule``: the same scores under the prevalence rule (yes when the inline P(yes) >= the class share in
  ``prevalence.json``; the written decision where P(yes) is missing). Reported, never used to choose;
- ``reasoning_rows``: answers that carry a reasoning turn (the forced route should give 0).

Gates (R3 step 1, fold-9 part): complete >= 0.99 and hr_mae <= 4.5 bpm. Abstention gates need the controls and are
read on the shortlist only, with ``evaluate.py --controls``.

Rule (R3 step 2): c* = the gate-passing competing checkpoint with the highest S; checkpoints whose S is within 0.1
point of the best count as tied and the latest of them is c*. The shortlist adds up to two EARLIER gate-passing
competing checkpoints with S(c*) - S(c) <= 1.5 points, closest first. A shortlist of c* alone means: skip stage A
and lock c*. A checkpoint whose file is missing or incomplete is reported as such and takes no part in the rule.

Paired differences resample patients (2,000 draws, seed 0), as in g1_readout.py and route2x2.py.

``run_eval`` prints S through ``selection`` below, so the eval command and this read-out give the same number on the
same answers.

Usage:
  python3 sweep_readout.py --repo <halo-private checkout> --rows <val-la-meas.jsonl or rows500.jsonl> \\
      --preds-dir <dir> --prevalence <prevalence.json> [--ref NAME=path ...] \\
      [--compete 615,820,1025,1230,1435,1640] [--curve 205,410] --out <json>
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import sys
from pathlib import Path

import numpy as np

SUP = ["NORM", "MI", "STTC", "CD", "HYP"]
RHY = ["SR", "AFIB", "STACH", "SBRAD"]
N_DRAWS, SEED = 2000, 0
GATE_COMPLETE, GATE_HR_MAE = 0.99, 4.5
TIE_POINTS, SHORTLIST_POINTS, SHORTLIST_EXTRA = 0.1, 1.5, 2


# ---------------------------------------------------------------- rule (pure; unit-tested)
def select(scores: dict[int, float | None], passing: dict[int, bool], compete: list[int]) -> dict:
    """R3 step 2. ``scores``: S in [0, 1] per step (None = no usable file). Returns c*, the shortlist and why."""
    ok = [c for c in compete if scores.get(c) is not None and passing.get(c)]
    if not ok:
        return {"c_star": None, "shortlist": [], "decision": "no competing checkpoint passes the gates"}
    best = max(scores[c] for c in ok)
    tied = [c for c in ok if (best - scores[c]) * 100 <= TIE_POINTS + 1e-9]
    c_star = max(tied)
    near = [c for c in ok if c < c_star and (scores[c_star] - scores[c]) * 100 <= SHORTLIST_POINTS + 1e-9]
    near.sort(key=lambda c: (scores[c_star] - scores[c], -c))
    shortlist = [c_star] + near[:SHORTLIST_EXTRA]
    if len(shortlist) == 1:
        decision = f"skip stage A, lock C{c_star}"
    else:
        decision = "stage A screen on " + ", ".join(f"C{c}" for c in shortlist)
    return {"c_star": c_star, "tied_with": sorted(set(tied) - {c_star}), "shortlist": shortlist,
            "decision": decision}


# ---------------------------------------------------------------- data
def as_set(v):
    if v is None:
        return None
    if isinstance(v, str):
        if v.strip() in ("", "None", "null"):
            return None
        v = ast.literal_eval(v)
    return None if v is None else set(v)


def as_float(v):
    return None if v in (None, "", "None", "null") else float(v)


def load_rows(path: Path, variant: str = "clean") -> dict[str, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("variant", "clean") != variant:
            continue
        rows[str(r["ecg_id"])] = {"superclasses": as_set(r["superclasses"]) or set(),
                                  "rhythms": as_set(r["rhythms"]) or set(),
                                  "rhythms_rate": as_set(r.get("rhythms_rate")),
                                  "heart_rate": as_float(r.get("heart_rate")),
                                  "patient_id": str(r["patient_id"])}
    return rows


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def find_file(preds_dir: Path, step: int) -> Path | None:
    for name in (f"c{step}-val.jsonl", f"c{step}-val.jsonl.gz"):
        if (preds_dir / name).exists():
            return preds_dir / name
    return None


def load_preds(path: Path, variant: str = "clean", condition: str = "image") -> tuple[dict[str, dict], int]:
    out, dup = {}, 0
    with open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            if p.get("condition", "image") != condition or p.get("variant", "clean") != variant:
                continue
            k = str(p["ecg_id"])
            dup += k in out
            out[k] = p
    return out, dup


def load_prevalence(path) -> dict:
    """The class shares of a prevalence file (``inek3.ecg.prevalence``), or of a bare {statement: share} map."""
    prev_json = json.loads(Path(path).read_text())
    return prev_json.get("prevalence", prev_json)


def as_probs(v) -> dict:
    if isinstance(v, str):
        v = ast.literal_eval(v) if v.strip() not in ("", "None") else {}
    return v or {}


# ---------------------------------------------------------------- metrics
class Data:
    def __init__(self, rows: dict[str, dict]):
        self.rows = rows
        self.ids = sorted(rows, key=int)
        self.pat = np.array([rows[i]["patient_id"] for i in self.ids])
        self.T_s = np.array([[n in rows[i]["superclasses"] for n in SUP] for i in self.ids], int)
        self.rate_mask = np.array([rows[i]["rhythms_rate"] is not None for i in self.ids])
        self.T_rr = np.array([[n in (rows[i]["rhythms_rate"] or set()) for n in RHY] for i in self.ids], int)
        self.hr_t = np.array([np.nan if rows[i]["heart_rate"] is None else rows[i]["heart_rate"] for i in self.ids])
        _, inv = np.unique(self.pat, return_inverse=True)
        clusters = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
        rng = np.random.default_rng(SEED)
        self.draws = [np.concatenate([clusters[k] for k in rng.integers(len(clusters), size=len(clusters))])
                      for _ in range(N_DRAWS)]


def mats(data: Data, preds: dict[str, dict], REP) -> dict:
    D_s, P_s, D_r, P_r, J, hr_p, comp, reason, abstain = [], [], [], [], [], [], [], [], []
    for i in data.ids:
        p = preds[i]
        content = p.get("content") or ""
        parsed = REP.parse_answer(content)
        st = parsed.statements
        probs = as_probs(p.get("statement_probs"))
        D_s.append([bool(st.get(n)) for n in SUP])
        D_r.append([bool(st.get(n)) for n in RHY])
        P_s.append([np.nan if probs.get(n) is None else float(probs[n]) for n in SUP])
        P_r.append([np.nan if probs.get(n) is None else float(probs[n]) for n in RHY])
        t, b = data.rows[i]["superclasses"], parsed.boxed
        J.append(0.0 if b is None else (len(t & b) / len(t | b) if (t | b) else 1.0))
        hr_p.append(np.nan if parsed.heart_rate is None else parsed.heart_rate)
        comp.append(parsed.complete and parsed.heart_rate is not None and not parsed.abstained)
        abstain.append(parsed.abstained)
        rs = str(p.get("reasoning") or "").strip()
        reason.append(bool(rs) and rs != "None" and rs != content.strip())
    return dict(D_s=np.array(D_s, int), P_s=np.array(P_s, float), D_r=np.array(D_r, int),
                P_r=np.array(P_r, float), J=np.array(J), hr_p=np.array(hr_p, float), complete=np.array(comp),
                reason=np.array(reason), abstain=np.array(abstain, bool))


def bal_per_class(T, D, names):
    out = {}
    for j, n in enumerate(names):
        t, d = T[:, j], D[:, j]
        if t.sum() == 0 or (1 - t).sum() == 0:
            continue
        out[n] = 0.5 * (d[t == 1].mean() + (1 - d[t == 0]).mean())
    return out


def bal(T, D):
    v = list(bal_per_class(T, D, list(range(T.shape[1]))).values())
    return float(np.mean(v)) if v else np.nan


def rule(P, D, names, prev):
    th = np.array([prev[n] for n in names])
    return np.where(np.isnan(P), D, (P >= th).astype(int)).astype(int)


def score(data: Data, m: dict, idx: np.ndarray, prev: dict | None) -> dict:
    """S and its parts on the rows ``idx``; the ``*_rule`` scores only with a prevalence map."""
    rm = idx[data.rate_mask[idx]]
    sup = bal(data.T_s[idx], m["D_s"][idx])
    rhy = bal(data.T_rr[rm], m["D_r"][rm])
    out = {"S": 0.5 * (sup + rhy), "sup_ba": sup, "rhy_ba_rate": rhy}
    if prev is not None:
        sup_r = bal(data.T_s[idx], rule(m["P_s"][idx], m["D_s"][idx], SUP, prev))
        rhy_r = bal(data.T_rr[rm], rule(m["P_r"][rm], m["D_r"][rm], RHY, prev))
        out.update({"S_rule": 0.5 * (sup_r + rhy_r), "sup_ba_rule": sup_r, "rhy_ba_rate_rule": rhy_r})
    return out


def full_report(data: Data, m: dict, prev: dict) -> dict:
    idx = np.arange(len(data.ids))
    s = score(data, m, idx, prev)
    v = ~np.isnan(m["hr_p"]) & ~np.isnan(data.hr_t)
    s["hr_mae"] = float(np.abs(m["hr_p"][v] - data.hr_t[v]).mean()) if v.any() else np.nan
    s["hr_n"] = int(v.sum())
    s["complete"] = float(m["complete"].mean())
    s["jaccard"] = float(m["J"].mean())
    s["reasoning_rows"] = int(m["reason"].sum())
    rm = data.rate_mask
    j = RHY.index("AFIB")
    t, d = data.T_rr[rm][:, j], m["D_r"][rm][:, j]
    s["AFIB_pos"] = int(t.sum())
    s["AFIB_sens"] = float(d[t == 1].mean()) if t.sum() else np.nan
    s["AFIB_spec"] = float((1 - d[t == 0]).mean())
    s["class_ba"] = {**bal_per_class(data.T_s, m["D_s"], SUP),
                     **bal_per_class(data.T_rr[rm], m["D_r"][rm], RHY)}
    s["gates"] = {"complete>=0.99": s["complete"] >= GATE_COMPLETE, "hr_mae<=4.5": s["hr_mae"] <= GATE_HR_MAE}
    s["passes_gates"] = all(s["gates"].values())
    return s


def paired(data: Data, a: dict, b: dict, prev: dict | None) -> dict:
    """S(a) - S(b) and its components, with 95% patient-bootstrap intervals, in points."""
    full = np.arange(len(data.ids))
    keys = ["S", "sup_ba", "rhy_ba_rate"] + (["S_rule"] if prev is not None else [])
    pa, pb = score(data, a, full, prev), score(data, b, full, prev)
    out = {}
    bs = [(score(data, a, d, prev), score(data, b, d, prev)) for d in data.draws]
    for k in keys:
        vals = [x[k] - y[k] for x, y in bs]
        lo, hi = np.nanquantile(vals, [0.025, 0.975])
        out[k] = [round(100 * (pa[k] - pb[k]), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)]
    return out


def selection(rows_path: Path, preds_path: Path, variant: str = "clean", prev: dict | None = None,
              base_preds_path: Path | None = None) -> dict | None:
    """S of one answer file exactly as the checkpoint rule read it, for ``run_eval``'s block and summary.json.

    Same rows, decisions and bootstrap as the sweep (``Data``, ``mats``, ``score``, ``paired``) on the image
    condition of ``variant``. Returns S with its 95% patient-bootstrap interval, its two parts, the record counts, S
    under the prevalence rule when ``prev`` is given, and with ``base_preds_path`` base's S and the paired
    difference ours minus base of each key of ``paired``. Fractions, not points. None when no row carries a
    rate-consistent rhythm label (rows built without ``rhythms_rate``)."""
    from inek3.ecg import report as REP  # the parser of this checkout, as the sweep's --repo

    rows = load_rows(Path(rows_path), variant)
    if not any(r["rhythms_rate"] is not None for r in rows.values()):
        return None
    data = Data(rows)
    m = mats(data, load_preds(Path(preds_path), variant)[0], REP)
    s = score(data, m, np.arange(len(data.ids)), prev)
    low, high = np.nanquantile([score(data, m, d, None)["S"] for d in data.draws], [0.025, 0.975])
    out = {"S": s["S"], "S_low": float(low), "S_high": float(high), "sup_ba": s["sup_ba"],
           "rhy_ba_rate": s["rhy_ba_rate"], "n_records": len(data.ids), "n_rate_labelled": int(data.rate_mask.sum())}
    if prev is not None:
        out["S_rule"] = s["S_rule"]
    if base_preds_path is not None:
        base = mats(data, load_preds(Path(base_preds_path), variant)[0], REP)
        out["base_S"] = score(data, base, np.arange(len(data.ids)), None)["S"]
        for key, (diff, lo, hi) in paired(data, m, base, prev).items():
            out[f"{key}_minus_base"], out[f"{key}_minus_base_low"], out[f"{key}_minus_base_high"] = (
                diff / 100, lo / 100, hi / 100)
    return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}


def rnd(x):
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="halo-private checkout (for inek3.ecg.report.parse_answer)")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--prevalence", required=True)
    ap.add_argument("--ref", action="append", default=[], help="NAME=path of stored answers to compare against")
    ap.add_argument("--compete", default="615,820,1025,1230,1435,1640")
    ap.add_argument("--curve", default="205,410")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.repo)
    from inek3.ecg import report as REP  # noqa: E402

    prev_json = json.loads(Path(a.prevalence).read_text())
    prev = load_prevalence(a.prevalence)
    data = Data(load_rows(Path(a.rows)))
    n = len(data.ids)
    compete = [int(x) for x in a.compete.split(",") if x.strip()]
    curve = [int(x) for x in a.curve.split(",") if x.strip()]
    pdir = Path(a.preds_dir)

    res = {"n_records": n, "n_patients": int(len(set(data.pat))), "prevalence_file": a.prevalence,
           "prevalence_rows_sha256": prev_json.get("rows_sha256"), "checkpoints": {}, "refs": {}}
    M = {}
    for step in sorted(set(compete) | set(curve)):
        role = "compete" if step in compete else "curve"
        f = find_file(pdir, step)
        if f is None:
            res["checkpoints"][f"C{step}"] = {"role": role, "status": "missing"}
            continue
        preds, dup = load_preds(f)
        absent = [i for i in data.ids if i not in preds]
        if absent:
            res["checkpoints"][f"C{step}"] = {"role": role, "status": f"incomplete: {n - len(absent)} of {n} records",
                                              "file": str(f), "duplicates": dup}
            continue
        M[step] = mats(data, preds, REP)
        res["checkpoints"][f"C{step}"] = {"role": role, "status": "ok", "file": str(f), "duplicates": dup,
                                          **full_report(data, M[step], prev)}
    R = {}
    for spec in a.ref:
        name, path = spec.split("=", 1)
        preds, dup = load_preds(Path(path))
        absent = [i for i in data.ids if i not in preds]
        if absent:
            res["refs"][name] = {"status": f"incomplete: {n - len(absent)} of {n} records", "file": path}
            continue
        R[name] = mats(data, preds, REP)
        res["refs"][name] = {"status": "ok", "file": path, "duplicates": dup, **full_report(data, R[name], prev)}

    scores = {s: res["checkpoints"][f"C{s}"].get("S") if s in M else None for s in compete}
    passing = {s: res["checkpoints"][f"C{s}"].get("passes_gates", False) if s in M else False for s in compete}
    sel = select(scores, passing, compete)
    res["selection"] = sel
    cs = sel["c_star"]
    if cs is not None:
        for s in compete:
            if s in M and s != cs:
                res["checkpoints"][f"C{s}"]["minus_c_star_points"] = paired(data, M[s], M[cs], prev)
        for s in curve:
            if s in M:
                res["checkpoints"][f"C{s}"]["minus_c_star_points"] = paired(data, M[s], M[cs], prev)
    for name, m in R.items():
        for s in M:
            res["checkpoints"][f"C{s}"][f"minus_{name}_points"] = paired(data, M[s], m, prev)
    res = rnd(res)
    Path(a.out).write_text(json.dumps(res, indent=1))

    cols = ["S", "sup_ba", "rhy_ba_rate", "complete", "hr_mae", "jaccard", "AFIB_sens", "AFIB_spec", "S_rule"]
    print(f"{n} clean fold-9 records, {res['n_patients']} patients; prevalence rows {res['prevalence_rows_sha256']}")
    print("ckpt".ljust(9) + "role".ljust(8) + "".join(c.rjust(12) for c in cols) + "  gates   vs c* (S pts, 95% CI)")
    for name, r in list(res["checkpoints"].items()) + [(k, {**v, "role": "ref"}) for k, v in res["refs"].items()]:
        if r["status"] != "ok":
            print(name.ljust(9) + r["role"].ljust(8) + r["status"])
            continue
        d = r.get("minus_c_star_points", {}).get("S")
        vs = "c*" if name == f"C{cs}" else ("" if d is None else f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
        print(name.ljust(9) + r["role"].ljust(8) + "".join(str(r[c]).rjust(12) for c in cols)
              + ("  pass    " if r["passes_gates"] else "  FAIL    ") + vs)
    for name in R:
        for s in M:
            d = res["checkpoints"][f"C{s}"][f"minus_{name}_points"]["S"]
            print(f"C{s} - {name}: S {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] points")
    print("decision:", sel["decision"])
    return res


if __name__ == "__main__":
    main()
