"""Answer extraction shared by the scorers. Every function returns None when it finds nothing, so a scorer can
tell 'wrong answer' from 'no answer' (the latter is logged as parse_fail and usually means a format drift)."""

from __future__ import annotations

import re

_ANSWER_LINE = re.compile(r"(?:\*\*)?(?:final\s+answer|answer|cevap|yanıt)(?:\*\*)?\s*[:：]\s*(.+)", re.IGNORECASE)


def last_answer_line(text: str) -> str | None:
    """The text after the last 'Answer:' (or Turkish 'Cevap:'), trimmed of markdown."""
    hits = _ANSWER_LINE.findall(text or "")
    if not hits:
        return None
    ans = hits[-1].strip()
    ans = re.sub(r"^[*_`\s]+|[*_`\s]+$", "", ans)
    return ans or None


def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...} or \\fbox{...}, with nested braces."""
    if not text:
        return None
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    i = starts[-1]
    depth, j = 1, i
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[i: j - 1].strip() if depth == 0 else None


def mcq_letter(text: str, n_options: int = 10) -> str | None:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_options]
    cls = f"[{letters}]"
    line = last_answer_line(text)
    if line:
        m = re.match(rf"^\(?({cls})\)?(?:[\s).:,]|$)", line)
        if m:
            return m.group(1)
    boxed = last_boxed(text)
    if boxed:
        m = re.fullmatch(rf"\(?({cls})\)?", re.sub(r"\\text\{(.*?)\}", r"\1", boxed).strip())
        if m:
            return m.group(1)
    m = re.findall(rf"answer is\s*\(?({cls})\)?\b", text or "", re.IGNORECASE)
    return m[-1] if m else None


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def to_number(s: str | None) -> float | None:
    if s is None:
        return None
    t = s.strip()
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    t = t.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "")
    t = t.replace("{,}", "").replace("\\,", "").strip().rstrip(".")
    m = re.fullmatch(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", t)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2))
    nums = _NUM.findall(t)
    if len(nums) != 1:
        return None
    try:
        return float(nums[0].replace(",", ""))
    except ValueError:
        return None


def last_number(text: str) -> float | None:
    nums = _NUM.findall(text or "")
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None
