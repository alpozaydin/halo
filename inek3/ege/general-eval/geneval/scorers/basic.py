"""MCQ, math and short-answer VQA scorers. Each returns {"score": 0..1, "parsed": ..., "parse_fail": bool}."""

from __future__ import annotations

import re

from .extract import last_answer_line, last_boxed, last_number, mcq_letter, to_number


def score_mcq(item, response) -> dict:
    text = response.get("content") or ""
    n = item.meta.get("n_options", 4 if item.bench in ("gpqa_diamond", "global_mmlu_tr") else 10)
    letter = mcq_letter(text, n)
    return {"score": float(letter == item.gold), "parsed": letter, "parse_fail": letter is None}


# ---- math --------------------------------------------------------------------------------------------------------
def score_math_numeric(item, response) -> dict:
    """GSM8K and AIME: the last \\boxed{} as a number (fallback: the last number in the answer) equals the gold."""
    text = response.get("content") or ""
    boxed = last_boxed(text)
    pred = to_number(boxed) if boxed is not None else None
    used_fallback = False
    if pred is None:
        pred = last_number(text)
        used_fallback = pred is not None
    gold = float(str(item.gold).replace(",", ""))
    ok = pred is not None and abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))
    return {"score": float(ok), "parsed": pred, "parse_fail": pred is None, "fallback": used_fallback}


def _strip_latex(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\(?:left|right|displaystyle|!|,|;|:)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    return s


def math_equal(pred: str, gold: str) -> bool:
    """math-verify (HF, Apache-2.0) when installed; a LaTeX-normalised string match otherwise."""
    try:
        from math_verify import parse, verify  # type: ignore

        g = parse(f"${gold}$")
        p = parse(f"${pred}$")
        if g and p and verify(g, p):
            return True
    except Exception:  # math-verify missing or failed to parse: fall back below
        pass
    a, b = _strip_latex(pred), _strip_latex(gold)
    if a == b:
        return True
    na, nb = to_number(a), to_number(b)
    return na is not None and nb is not None and abs(na - nb) <= 1e-6 * max(1.0, abs(nb))


def score_math_symbolic(item, response) -> dict:
    text = response.get("content") or ""
    boxed = last_boxed(text)
    if boxed is None:
        return {"score": 0.0, "parsed": None, "parse_fail": True}
    return {"score": float(math_equal(boxed, item.gold)), "parsed": boxed, "parse_fail": False}


# ---- short-answer VQA ----------------------------------------------------------------------------------------------
def _short_answer(text: str) -> str | None:
    line = last_answer_line(text)
    if line is None:
        stripped = (text or "").strip().splitlines()
        line = stripped[-1].strip() if stripped else None
    return line


def relaxed_match(pred: str, gold: str, tol: float = 0.05) -> bool:
    """ChartQA's relaxed accuracy: numbers within 5% relative error, otherwise case-insensitive exact match."""
    p, g = pred.strip().rstrip(".").strip(), gold.strip()
    pn, gn = to_number(p), to_number(g)
    if pn is not None and gn is not None:
        if gn == 0:
            return pn == 0
        return abs(pn - gn) / abs(gn) <= tol
    return p.lower() == g.lower()


def score_relaxed_acc(item, response) -> dict:
    pred = _short_answer(response.get("content") or "")
    if pred is None:
        return {"score": 0.0, "parsed": None, "parse_fail": True}
    ok = any(relaxed_match(pred, g) for g in item.gold)
    return {"score": float(ok), "parsed": pred, "parse_fail": False}


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, golds: list[str], tau: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA): max over golds of 1 - NL, zeroed when NL >= tau."""
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in golds:
        gg = " ".join(g.strip().lower().split())
        if not p and not gg:
            return 1.0
        nl = _levenshtein(p, gg) / max(len(p), len(gg))
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def score_anls(item, response) -> dict:
    pred = _short_answer(response.get("content") or "")
    if pred is None:
        return {"score": 0.0, "parsed": None, "parse_fail": True}
    return {"score": anls(pred, item.gold), "parsed": pred, "parse_fail": False}
