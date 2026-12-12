"""Write contract/mock_outputs.json: INVENTED answers for the gallery, in the team's raw output format, parsed by the
eval's own code.

Each mock answer is a raw assistant text in answer format (b), the eval's: the measurement lines
(``report.measurement_lines``: heart rate, P waves, QRS duration, QRS axis), the nine "NAME: yes/no" lines and
"\\boxed{...}"; or, where the script makes the fine-tuned model abstain, ``report.build_abstain_answer`` ("Unreadable:
<cause>" and an empty box). It is wrapped in a vLLM 0.32-shaped chat completion under the forced answer route (the
answer body only, no reasoning turn; every generated token in logprobs with its top alternatives, yes/no at each
answer), then read by ecg_demo_core.model_read, i.e. report.parse_answer, predict.resolve_statement_probs and
ecg_demo_core.parse_measurements. No parsed field is hand-written.

The answers are invented to exercise every state of the page (matches, misses, measurement errors, an incomplete
answer, a confident answer on a blank page, the fine-tuned model's abstention). They say nothing about how either
model performs. Every response carries mock: true.

  python -I -B make_mock_outputs.py --with-heart-rate 1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
import ecg_demo_core as core  # noqa: E402
from inek3.ecg.report import build_abstain_answer, measurement_lines  # noqa: E402

STATEMENTS = core.STATEMENTS
SUPER = ("NORM", "MI", "STTC", "CD", "HYP")
_TOK = re.compile(r" ?\w+| ?[^\w\s]|\s")  # word-ish pieces, as Glimmer's tokenizer splits answer lines


def scripted_reply(content: str, p_yes: dict[str, float], model: str) -> dict:
    """A chat completion shaped like vLLM 0.32 under the forced answer route: message.content is the answer body,
    message.reasoning is null, logprobs.content holds every generated token (final <|eot|> included) with its
    top alternatives; at each statement's yes/no word they are " yes" and " no" with the scripted P(yes)."""
    pieces = _TOK.findall(content)
    assert "".join(pieces) == content
    tokens, line = [], ""
    for piece in pieces + ["<|eot|>"]:
        name = line.strip().rstrip(":")
        if piece.strip() in ("yes", "no") and name in p_yes:
            p = min(max(p_yes[name], 1e-4), 1 - 1e-4)
            alts = [{"token": " yes", "logprob": math.log(p)}, {"token": " no", "logprob": math.log(1 - p)},
                    {"token": " Yes", "logprob": -9.0}]
            chosen = next(a["logprob"] for a in alts if a["token"] == piece)
        else:
            alts, chosen = [{"token": piece, "logprob": -0.01}, {"token": " the", "logprob": -6.5}], -0.01
        tokens.append({"token": piece, "logprob": chosen, "top_logprobs": alts})
        line = "" if piece == "\n" else line + piece
    return {"model": model, "choices": [{"index": 0, "finish_reason": "stop", "logprobs": {"content": tokens},
                                         "message": {"role": "assistant", "content": content, "reasoning": None}}],
            "usage": {"prompt_tokens": 4180, "completion_tokens": len(tokens),
                      "completion_tokens_details": {"reasoning_tokens": 0}}}


def answer_text(decisions: dict[str, bool], meas: tuple[int, dict] | None, boxed: list[str] | None,
                with_measurements: bool, with_heart_rate: bool) -> str:
    """Format (b) when ``with_measurements`` (report.build_answer's order), else the nine lines and the optional rate."""
    lines = [f"{n}: {'yes' if decisions[n] else 'no'}" for n in STATEMENTS]
    if with_measurements:
        lines = measurement_lines(*meas) + lines
    elif with_heart_rate:
        lines.append(f"Heart rate: {meas[0]} bpm")
    if boxed is not None:
        lines.append("\\boxed{" + ", ".join(c for c in SUPER if c in boxed) + "}")
    return "\n".join(lines)


def scripted(ref: dict | None, rng: random.Random, *, flips: set[str], sure: float, hr_off: int, qrs_off: int,
             axis_off: int, p_flip: bool = False, drop_box: bool = False, override: dict[str, bool] | None = None,
             cfg: core.DemoConfig) -> tuple[str, dict[str, float]]:
    """Decisions = reference with ``flips`` inverted (or ``override``); P(yes) drawn around ``sure``; measurements =
    the reference's (12SL, gallery.json) moved by the offsets. Without a reference: a plausible normal ECG."""
    truth = set() if ref is None else set(ref["rhythms"]) | set(ref["superclasses"])
    dec = {n: (n in truth) != (n in flips) for n in STATEMENTS}
    dec.update(override or {})
    p = {}
    for n, yes in dec.items():
        conf = min(0.995, max(0.52, sure + rng.uniform(-0.08, 0.06)))
        p[n] = conf if yes else 1 - conf
    m = (ref or {}).get("measurements") or {"p_waves": "present", "qrs_duration_ms": 94, "qrs_axis_deg": 40}
    hr = (72 if ref is None else ref["heart_rate"]) + hr_off
    present = (m["p_waves"] == "present") != p_flip
    meas = (hr, {"p_found": 1.0 if present else 0.0, "qrs_ms": m["qrs_duration_ms"] + qrs_off,
                 "axis_deg": m["qrs_axis_deg"] + axis_off})
    boxed = None if drop_box else [c for c in SUPER if dec[c]]
    return answer_text(dec, meas, boxed, cfg.with_measurements, cfg.with_heart_rate), p


# Per gallery stratum: base plan, fine-tuned plan. A plan is the keyword arguments of scripted(), or
# {"abstain": <report.ABSTAIN_REASONS key>} for an "Unreadable:" answer.
PLAN = {
    "norm": (dict(flips={"STTC"}, sure=0.70, hr_off=14, qrs_off=18, axis_off=35),
             dict(flips=set(), sure=0.93, hr_off=2, qrs_off=4, axis_off=-6)),
    "afib": (dict(flips={"AFIB", "SR"}, sure=0.66, hr_off=-9, qrs_off=-12, axis_off=-48, p_flip=True),
             dict(flips=set(), sure=0.90, hr_off=4, qrs_off=6, axis_off=9)),
    "multi": (dict(flips={"MI", "NORM"}, sure=0.64, hr_off=6, qrs_off=-30, axis_off=55),
              dict(flips={"CD"}, sure=0.81, hr_off=-3, qrs_off=-22, axis_off=-12)),
    "tachy": (dict(flips={"STACH", "SR", "STTC"}, sure=0.68, hr_off=-31, qrs_off=14, axis_off=-25),
              dict(flips=set(), sure=0.88, hr_off=5, qrs_off=2, axis_off=4)),
    "brady": (dict(flips={"SBRAD"}, sure=0.71, hr_off=22, qrs_off=8, axis_off=20),
              dict(flips={"SBRAD", "SR"}, sure=0.74, hr_off=9, qrs_off=-4, axis_off=-10, p_flip=True)),
    "mi": (dict(flips={"MI", "NORM", "CD"}, sure=0.63, hr_off=11, qrs_off=-28, axis_off=60),
           dict(flips={"CD"}, sure=0.79, hr_off=3, qrs_off=-8, axis_off=7)),
    "hard": (dict(flips={"MI", "SR"}, sure=0.58, hr_off=25, qrs_off=-20, axis_off=80, drop_box=True),
             {"abstain": "too_degraded"}),
    "blank": (dict(flips=set(), sure=0.60, hr_off=0, qrs_off=0, axis_off=0,
                   override={"SR": True, "NORM": True, "STTC": True}),
              {"abstain": "no_ecg"}),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-heart-rate", choices=("0", "1"), required=True)
    ap.add_argument("--with-measurements", choices=("0", "1"), default="1", help="answer format (b), the eval's")
    ap.add_argument("--gallery", type=Path, default=HERE.parent / "gallery" / "gallery.json")
    ap.add_argument("--out", type=Path, default=HERE.parent / "contract" / "mock_outputs.json")
    args = ap.parse_args()
    cfg = core.DemoConfig(with_heart_rate=args.with_heart_rate == "1", with_measurements=args.with_measurements == "1")
    rng = random.Random(7)
    items = []
    for it in json.loads(args.gallery.read_text())["items"]:
        ref = it["reference"]
        reads = {}
        for key, plan in zip(("base", "ecg"), PLAN[it["id"].split("-")[0]]):
            if "abstain" in plan:
                text, p = build_abstain_answer(plan["abstain"]), {}
            else:
                text, p = scripted(ref, rng, cfg=cfg, **plan)
            latency = 1500 + rng.randint(0, 900) if key == "base" else 900 + rng.randint(0, 400)
            reads[key] = core.model_read(key, scripted_reply(text, p, core.MODELS[key]), latency)
        refd = None if ref is None else {**ref, "ecg_id": it["ecg_id"], "variant": it["kind"]}
        items.append({**{k: it[k] for k in ("id", "title", "kind", "ecg_id", "display", "thumb", "sha256")},
                      "response": core.response(reads, cfg, mock=True, stored=None, reference=refd)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"note": "MOCK. Invented answers in the team's format (b), parsed by the eval's "
                                            "parser. Not model output.", "gallery": items}, indent=1))
    for it in items:
        m = it["response"]["models"]
        print(it["id"], "base:", m["base"]["boxed"], m["base"]["complete"], m["base"]["measurements"],
              "| ours:", m["ecg"]["boxed"], m["ecg"]["abstained"], m["ecg"]["abstain_line"] or m["ecg"]["measurements"])


if __name__ == "__main__":
    main()
