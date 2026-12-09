"""The structured ECG read: the question we ask, the reference answer we train on, and the parser for model answers.

An answer has one yes/no line per statement (rhythm statements first, then the diagnostic superclasses), an optional
heart-rate line, and the superclass set in ``\\boxed{}``. One generation therefore yields a decision and a probability
for every statement, read from the yes/no token at each line.

When the image holds no readable 12-lead ECG (blank or grid-only paper, another kind of image, a render destroyed past
reading, or no image at all), the answer is one ``Unreadable:`` line saying why, then an empty box, and no statement
or heart-rate line: "SR: no" or "Heart rate: 0 bpm" would be claims about a heart that is not there. The first answer
token, ``Unread`` (Glimmer id 167994), against ``SR`` (or ``Heart`` with the heart rate first) is an abstention score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from inek3.ecg.labels import RHYTHMS, SUPERCLASSES, EcgRecord

STATEMENTS = RHYTHMS + SUPERCLASSES
DESCRIPTIONS = {
    "SR": "sinus rhythm",
    "AFIB": "atrial fibrillation",
    "STACH": "sinus tachycardia",
    "SBRAD": "sinus bradycardia",
    "NORM": "normal ECG",
    "MI": "myocardial infarction",
    "STTC": "ST/T change",
    "CD": "conduction disturbance",
    "HYP": "hypertrophy",
}
REASONING_EFFORT = "low"

ABSTAIN_PREFIX = "Unreadable:"
# One fixed sentence per cause, so the demo can show the cause and the parser needs only the prefix.
ABSTAIN_REASONS = {
    "no_ecg": "no 12-lead ECG is visible in this image.",
    "no_traces": "this is ECG paper with no traces on it.",
    "too_degraded": "the ECG in this image is too blurred, small or dark to read.",
    "hidden": "most of the ECG is cut off or covered in this image.",
    "no_image": "no image is attached; send a photo or scan of a 12-lead ECG.",
}

# One statement line, tolerating the list markers and bold a base model may add: "- **MI**: no".
STATEMENT_LINE = re.compile(
    r"^\s*(?:[-*\u2022]|\d+\.)?\s*\*{0,2}([A-Z]+)\*{0,2}\s*:\s*\*{0,2}(yes|no)\b", re.IGNORECASE | re.MULTILINE
)
_HEART_RATE = re.compile(r"heart rate\s*:\s*(\d+(?:\.\d+)?)\s*bpm", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
# The abstention line, tolerating the same list markers and bold as a statement line.
_ABSTAIN_LINE = re.compile(r"^\s*(?:[-*\u2022]|\d+\.)?\s*\*{0,2}unreadable\*{0,2}\s*:", re.IGNORECASE | re.MULTILINE)


MEASUREMENT_PROMPT = (
    "First give the measurements, one per line: 'Heart rate: <n> bpm', 'P waves: present' or 'P waves: absent', "
    "'QRS duration: <n> ms', 'QRS axis: <n> deg'. "
)


def build_question(with_heart_rate: bool, with_measurements: bool = False) -> str:
    """The user instruction that goes after the image. With measurements, the heart rate moves into the
    measurement lines that open the answer."""
    lines = "\n".join(f"{name} ({DESCRIPTIONS[name]})" for name in STATEMENTS)
    rate = "the heart rate as 'Heart rate: <n> bpm', then " if with_heart_rate and not with_measurements else ""
    return (
        "Read this 12-lead ECG. "
        + (MEASUREMENT_PROMPT if with_measurements else "")
        + "Answer each statement below with yes or no, one per line as '<NAME>: yes' or "
        f"'<NAME>: no', in this order. Then give {rate}the diagnostic superclasses present, in the order listed, "
        "as \\boxed{...}.\n" + lines
    )


def measurement_lines(heart_rate: float, measurements: dict[str, float]) -> list[str]:
    """The lines that open a measurement-first answer, from 12SL: rate, P waves, QRS duration, frontal R axis."""
    return [
        f"Heart rate: {round(heart_rate)} bpm",
        f"P waves: {'present' if measurements['p_found'] else 'absent'}",
        f"QRS duration: {round(measurements['qrs_ms'])} ms",
        f"QRS axis: {round(measurements['axis_deg'])} deg",
    ]


def build_abstain_answer(cause: str) -> str:
    """The reference answer for an input with no readable 12-lead ECG: the cause, then an empty box. The same with
    or without measurement lines: there is nothing to measure."""
    return f"{ABSTAIN_PREFIX} {ABSTAIN_REASONS[cause]}\n\\boxed{{}}"


def build_answer(record: EcgRecord, with_heart_rate: bool, measurements: dict[str, float] | None = None) -> str:
    """The reference answer for ``record``: every statement, the rounded heart rate if asked, and the boxed set.
    With ``measurements`` (12SL, see ``labels.load_measurements``) the answer opens with the measurement lines,
    heart rate first, so each statement line is written after the evidence it rests on."""
    if not record.superclasses:
        raise ValueError(f"ECG {record.ecg_id} has no diagnostic superclass; such records are excluded")
    present = record.rhythms | record.superclasses
    lines = [f"{name}: {'yes' if name in present else 'no'}" for name in STATEMENTS]
    if measurements is not None:
        if record.heart_rate is None:
            raise ValueError(f"ECG {record.ecg_id} has no reference heart rate")
        lines = measurement_lines(record.heart_rate, measurements) + lines
    elif with_heart_rate:
        if record.heart_rate is None:
            raise ValueError(f"ECG {record.ecg_id} has no reference heart rate")
        lines.append(f"Heart rate: {round(record.heart_rate)} bpm")
    lines.append("\\boxed{" + ", ".join(c for c in SUPERCLASSES if c in record.superclasses) + "}")
    return "\n".join(lines)


@dataclass(frozen=True)
class ParsedRead:
    """A model answer read back: per-statement decisions (``None`` where missing), heart rate and boxed set."""

    statements: dict[str, bool | None] = field(default_factory=dict)
    heart_rate: float | None = None
    boxed: frozenset[str] | None = None
    abstained: bool = False

    @property
    def complete(self) -> bool:
        return self.boxed is not None and all(v is not None for v in self.statements.values())


# The base model under the forced answer route writes the long name after the short one on every line:
# "SR (sinus rhythm): yes". The pattern above does not match that, and such a read then counts as nine missing
# statements. This wider pattern replaces it for both readers (``parse_answer`` and
# ``predict.resolve_statement_probs``). It sits here, away from the first definition, so that the round-4 patches,
# which carry those lines as context, still apply; fold the two into one once they are merged.
STATEMENT_LINE = re.compile(
    r"^\s*(?:[-*\u2022]|\d+\.)?\s*\*{0,2}([A-Z]+)\*{0,2}(?:\s*\([^()\n]*\))?\*{0,2}\s*:\s*\*{0,2}(yes|no)\b",
    re.IGNORECASE | re.MULTILINE,
)


def parse_answer(text: str) -> ParsedRead:
    """Parse a model answer. The last line for each statement counts, since any reasoning comes before the final
    read. Rhythm names in the box are dropped (the base model adds them though asked for superclasses); any other
    label outside the statements voids the boxed set."""
    statements: dict[str, bool | None] = dict.fromkeys(STATEMENTS)
    for name, value in STATEMENT_LINE.findall(text):
        key = name.upper()
        if key in statements:
            statements[key] = value.lower() == "yes"
    rates = _HEART_RATE.findall(text)
    boxes = _BOXED.findall(text)
    boxed = None
    if boxes:
        labels = {part.strip().upper() for part in boxes[-1].split(",") if part.strip()}
        boxed = frozenset(labels - set(RHYTHMS)) if labels <= set(STATEMENTS) else None
    return ParsedRead(statements=statements, heart_rate=float(rates[-1]) if rates else None, boxed=boxed,
                      abstained=bool(_ABSTAIN_LINE.search(text)))


def is_false_read(parsed: ParsedRead) -> bool:
    """Whether an answer claims something about a heart: any statement "yes", a heart rate above 0 or a non-empty box.
    Format-free, so base's honest "all no, 0 bpm, \\boxed{}" on a blank page is not a false read, though it is not
    an explicit abstention either."""
    return (any(parsed.statements.values()) or (parsed.heart_rate is not None and parsed.heart_rate > 0)
            or bool(parsed.boxed))
