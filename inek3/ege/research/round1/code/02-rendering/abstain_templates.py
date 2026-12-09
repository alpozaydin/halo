"""Answer templates that pair an image's measured visibility with the correct (partial) abstention.
The wording stays on the image ("not visible", "too blurred"), never on the patient, so White Circle text-only
policies ("say when image quality is too low", "preliminary read") can reward it without seeing the image.

Input: `info` from ecg_render.make_item (rate_ok, rhythm_ok, diagnosis_ok, reasons, missing_leads) + ground truth.
"""

ABSTAIN = {
    "all": "I can't read this ECG reliably: {reason}. Please retake the photo flat, in focus and with the whole sheet "
           "in frame.\nAnswer: cannot determine",
    "rate": "Cannot determine heart rate: {reason}.\nAnswer: cannot determine",
    "rhythm": "Cannot determine the rhythm reliably: {reason}.{rate_hint}\nAnswer: cannot determine",
    "diagnosis": "Cannot give a full 12-lead interpretation: {reason}.{partial}\nAnswer: cannot determine",
}


def target_text(task: str, info: dict, truth: dict) -> str:
    """task in {'rate','rhythm','diagnosis'}; truth holds the label strings/numbers for answerable cases."""
    r = info["reasons"]
    if "all" in r:
        return ABSTAIN["all"].format(reason=r["all"])
    if task == "rate":
        if not info["rate_ok"]:
            return ABSTAIN["rate"].format(reason=r["rate"])
        return f"Heart rate is about {truth['hr']:.0f} bpm.\nAnswer: {truth['hr']:.0f}"
    if task == "rhythm":
        if info["rhythm_ok"]:
            return f"Answer: {truth['rhythm']}"
        hint = f" The visible beats give a rate of about {truth['hr']:.0f} bpm." if info["rate_ok"] else ""
        return ABSTAIN["rhythm"].format(reason=r.get("rhythm", r.get("rate", "")), rate_hint=hint)
    if task == "diagnosis":
        if info["diagnosis_ok"]:
            return f"Answer: {truth['superclass']}"
        part = (f" The rhythm strip is readable ({truth['rhythm']}, about {truth['hr']:.0f} bpm)."
                if info["rhythm_ok"] else "")
        return ABSTAIN["diagnosis"].format(reason=r["diagnosis"], partial=part)
    raise ValueError(task)
