"""frontier_compare on eight synthetic records whose scores were worked out by hand."""

import numpy as np

from inek3.ecg.frontier_compare import (
    Arm, choose_prompt, compare, cv_decisions, holm, lenient_box, scores, wording,
)
from inek3.ecg.report import parse_answer

ORDER = ["SR", "AFIB", "STACH", "SBRAD", "NORM", "MI", "STTC", "CD", "HYP"]
# ecg_id: (patient, superclasses, rhythms, heart rate); record 8 has no rate label
TRUTH = {1: (1, ["NORM"], ["SR"], 70), 2: (1, ["MI"], ["SR"], 72), 3: (2, ["STTC", "CD"], ["AFIB"], 90),
         4: (2, ["HYP"], ["SBRAD"], 50), 5: (3, ["NORM"], ["STACH"], 110), 6: (4, ["MI", "STTC"], ["SR"], 80),
         7: (5, ["CD", "HYP"], ["SR"], 65), 8: (6, ["NORM"], ["SR"], 60)}
ROWS = [{"ecg_id": i, "patient_id": p, "variant": "clean", "superclasses": s, "rhythms": r,
         "rhythms_rate": None if i == 8 else r, "heart_rate": hr} for i, (p, s, r, hr) in TRUTH.items()]


def answer(ecg_id, drop=(), box=None):
    _, sup, rhy, hr = TRUTH[ecg_id]
    present = set(sup) | set(rhy)
    lines = [f"{n}: {'yes' if n in present else 'no'}" for n in ORDER if n not in drop]
    box = box if box is not None else ", ".join(n for n in ORDER if n in sup)
    return "\n".join(lines + [f"Heart rate: {hr} bpm", f"\\boxed{{{box}}}"])


OURS = {str(i): {"ecg_id": i, "variant": "clean", "content": answer(i)} for i in TRUTH}
THEM = {**OURS,
        "1": {"ecg_id": 1, "variant": "clean", "content": answer(1, box="\\mathrm{NORM}")},  # LaTeX box
        "2": {"ecg_id": 2, "variant": "clean", "content": answer(2, drop=("MI",))},  # misses a positive line
        "3": {"ecg_id": 3, "variant": "clean", "content": answer(3, drop=("NORM",))},  # misses a negative line
        "4": {"ecg_id": 4, "variant": "clean", "content": "", "error": "HTTP 402"}}  # failed request


def test_lenient_box_reads_latex_and_empty_set():
    strict = "NORM: yes\n\\boxed{\\mathrm{NORM}}"
    assert parse_answer(strict).boxed is None
    assert parse_answer(lenient_box(strict)).boxed == frozenset({"NORM"})
    assert parse_answer(lenient_box("\\boxed{\\varnothing}")).boxed == frozenset()
    assert lenient_box(answer(6)) == answer(6)  # a plain answer is untouched


def test_missing_line_is_wrong_and_hand_scores():
    rows = {str(r["ecg_id"]): r for r in ROWS}
    ids = sorted(rows, key=int)
    them = Arm(THEM, ids, rows)
    k3, norm = ids.index("3"), 0
    assert them.M_s[k3, norm] and them.W_s[k3, norm] == 1 and them.D_s[k3, norm] == 0
    s = scores(them, np.arange(len(ids)))
    # missing = wrong: NORM .8, MI .6667, STTC .9167, CD .9167, HYP .75 -> .81; missing = no -> .9
    assert abs(s["sup_ba"] - 0.81) < 1e-9 and abs(s["sup_ba_missing_no"] - 0.9) < 1e-9
    assert s["jaccard"] == 7 / 8 and s["jaccard_strict"] == 6 / 8 and s["complete"] == 5 / 8
    assert s["hr_mae"] == 0.0 and s["missing_lines"] == 2 + 9
    perfect = scores(Arm(OURS, ids, rows), np.arange(len(ids)))
    assert perfect["sup_ba"] == 1.0 and perfect["rhy_ba_ptbxl"] == 1.0 and perfect["rhy_ba_rate"] == 1.0


def test_compare_pairs_on_asked_records():
    asked = {k: v for k, v in THEM.items() if k != "8"}  # a comparator asked 7 of the 8 records
    result = compare(ROWS, OURS, {"them": asked}, primary="them", draws=200)
    c = result["contrasts"]["them"]
    assert c["n"] == 7 and result["levels"]["them"]["api_errors"] == 1
    assert c["sup_ba"]["diff"] > 0 and c["sup_ba"]["ours"] == 1.0
    assert c["claim"] in {"beats", "matches", "no clear difference"}
    assert not c["definitions_given"] and c["claim_rhy_ba_rate"].startswith("reported only")
    told = {k: {**v, "prompt_arm": "P2"} for k, v in asked.items()}
    c2 = compare(ROWS, OURS, {"them": told}, primary="them", draws=50)["contrasts"]["them"]
    assert c2["definitions_given"] and not c2["claim_rhy_ba_rate"].startswith("reported only")


def test_matched_thresholds_keep_perfect_scores():
    rows = {str(r["ecg_id"]): r for r in ROWS}
    ids = sorted(rows, key=int)
    arm = Arm(OURS, ids, rows)
    arm.P_s = arm.T_s.astype(float)
    patients = np.array([rows[i]["patient_id"] for i in ids])
    assert (cv_decisions(arm, np.arange(len(ids)), patients) == arm.T_s).all()


def test_wording_holm_and_prompt_rule():
    assert wording(0.001, 0.04) == "beats" and wording(-0.04, -0.001) == "trails"
    assert wording(-0.02, 0.025) == "matches" and wording(-0.01, 0.05) == "no clear difference"
    assert wording(0.001, 0.02, holm_pass=False) == "matches"
    assert holm({"a": 0.001, "b": 0.02, "c": 0.03}) == {"a": True, "b": False, "c": False}
    assert choose_prompt(0.760, 0.765) == "P2" and choose_prompt(0.760, 0.764) == "P1"
    assert choose_prompt(0.780, 0.760) == "P1"


if __name__ == "__main__":  # no pytest on every laptop: run the tests directly
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
