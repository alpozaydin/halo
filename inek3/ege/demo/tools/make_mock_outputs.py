"""Write contract/mock_outputs.json: INVENTED answers for the gallery, in the team's raw output format, parsed by the
eval's own code.

Each mock answer is a raw assistant text ("SR: yes" ... "Heart rate: 72 bpm" ... "\\boxed{NORM}") plus, for the base
model, invented reasoning. It is wrapped in a vLLM 0.32-shaped chat completion (reasoning split, every generated token
in logprobs, yes/no alternatives at each answer position), then read by ecg_demo_core.model_read, i.e.
inek3.ecg.report.parse_answer + glimmer_serving.parse_reply/statement_probs. No parsed field is hand-written.

The answers are invented to exercise every state of the page (matches, misses, an incomplete answer, a confident
answer on a blank page). They say nothing about how either model performs. Every response carries mock: true.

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

STATEMENTS = core.STATEMENTS
SUPER = ("NORM", "MI", "STTC", "CD", "HYP")
_TOK = re.compile(r"(<\|[a-z_]+\|>| ?[A-Za-z]+| ?\d+|\n|\\boxed|.)")


def scripted_reply(content: str, reasoning: str | None, p_yes: dict[str, float], model: str) -> dict:
    """A chat completion shaped like vLLM 0.32 + muse_glimmer parsers (CONTRACT v1 items 5-6)."""
    raw = (f" to=self<|message|>{reasoning}<|eom|><|start|>assistant" if reasoning else "") + f" to=user<|message|>{content}"
    pieces = _TOK.findall(raw)
    assert "".join(pieces) == raw
    tokens, text, answer_at = [], "", raw.rfind("to=user<|message|>")
    for piece in pieces:
        entry = {"token": piece, "logprob": -0.01, "top_logprobs": []}
        line = text.split("\n")[-1]
        name = line.split("<|message|>")[-1].rstrip(":").strip()
        if len(text) > answer_at and piece in (" yes", " no") and line.endswith(":") and name in p_yes:
            p = min(max(p_yes[name], 1e-4), 1 - 1e-4)
            alts = {" yes": math.log(p), " no": math.log(1 - p)}
            entry = {"token": piece, "logprob": alts[piece],
                     "top_logprobs": [{"token": t, "logprob": lp} for t, lp in alts.items()]}
        tokens.append(entry)
        text += piece
    tokens.append({"token": "<|eot|>", "logprob": -0.001, "top_logprobs": []})  # EOS kept in logprobs only
    n_reason = len(_TOK.findall(reasoning)) if reasoning else 0
    return {"model": model, "choices": [{"index": 0, "finish_reason": "stop", "logprobs": {"content": tokens},
                                         "message": {"role": "assistant", "content": content, "reasoning": reasoning}}],
            "usage": {"prompt_tokens": 4180, "completion_tokens": len(tokens),
                      "completion_tokens_details": {"reasoning_tokens": n_reason}}}


def answer_text(decisions: dict[str, bool], heart_rate: int | None, boxed: list[str] | None) -> str:
    lines = [f"{n}: {'yes' if decisions[n] else 'no'}" for n in STATEMENTS]
    if heart_rate is not None:
        lines.append(f"Heart rate: {heart_rate} bpm")
    if boxed is not None:
        lines.append("\\boxed{" + ", ".join(c for c in SUPER if c in boxed) + "}")
    return "\n".join(lines)


def scripted(ref: dict | None, rng: random.Random, *, flips: set[str], sure: float, hr_off: int,
             drop_box: bool = False, override: dict[str, bool] | None = None) -> tuple[str, dict[str, float]]:
    """Decisions = reference with ``flips`` inverted (or ``override``); P(yes) drawn around ``sure``."""
    truth = set() if ref is None else set(ref["rhythms"]) | set(ref["superclasses"])
    dec = {n: (n in truth) != (n in flips) for n in STATEMENTS}
    dec.update(override or {})
    p = {}
    for n, yes in dec.items():
        conf = min(0.995, max(0.52, sure + rng.uniform(-0.08, 0.06)))
        p[n] = conf if yes else 1 - conf
    hr = None if ref is None else ref["heart_rate"] + hr_off
    if ref is None:
        hr = 72 + hr_off
    boxed = None if drop_box else [c for c in SUPER if dec[c]]
    return answer_text(dec, hr, boxed), p


BASE_REASONING = {
    "clean": "The image shows a 12-lead ECG in the standard 3x4 layout with a lead II rhythm strip. I will go through "
             "rhythm, rate and morphology. The complexes look narrow and fairly regular. ST segments are hard to judge "
             "at this resolution.",
    "photo": "This is a photo of a printed ECG with folds and some shading. The grid is visible. Some leads are faint "
             "in the shaded areas, so the morphology calls are uncertain.",
    "hard": "The image is dark and blurred. I can see traces but cannot make out individual waves reliably. I will "
            "give my best reading.",
    "blank": "The image appears to be blank paper. There is no visible tracing. I will answer the statements anyway.",
}

# Per gallery kind: (base flips, base sureness, base hr offset, ours flips, ours sureness, ours hr offset, extras)
PLAN = {
    "norm": ({"STTC"}, 0.70, 14, set(), 0.93, 2, {}),
    "afib": ({"AFIB", "SR"}, 0.66, -9, set(), 0.90, 4, {}),
    "multi": ({"MI", "NORM"}, 0.64, 6, {"CD"}, 0.81, -3, {}),
    "tachy": ({"STACH", "SR", "STTC"}, 0.68, -31, set(), 0.88, 5, {}),
    "brady": ({"SBRAD"}, 0.71, 22, {"SBRAD", "SR"}, 0.74, 9, {}),
    "mi": ({"MI", "NORM", "CD"}, 0.63, 11, {"CD"}, 0.79, 3, {}),
    "hard": ({"MI", "SR"}, 0.58, 25, {"MI", "NORM"}, 0.62, -18, {"base_drop_box": True}),
    "blank": (set(), 0.60, 0, set(), 0.77, 0, {"blank": True}),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-heart-rate", choices=("0", "1"), required=True)
    ap.add_argument("--gallery", type=Path, default=HERE.parent / "gallery" / "gallery.json")
    ap.add_argument("--out", type=Path, default=HERE.parent / "contract" / "mock_outputs.json")
    args = ap.parse_args()
    cfg = core.DemoConfig(with_heart_rate=args.with_heart_rate == "1")
    rng = random.Random(7)
    items = []
    for it in json.loads(args.gallery.read_text())["items"]:
        stratum = it["id"].split("-")[0]
        bflip, bsure, bhr, oflip, osure, ohr, extra = PLAN[stratum]
        ref = it["reference"]
        if extra.get("blank"):
            ours_override = {"SR": True, "NORM": True}
            btxt, bp = scripted(None, rng, flips=set(), sure=bsure, hr_off=0, override={"SR": True, "NORM": True, "STTC": True})
            otxt, op = scripted(None, rng, flips=set(), sure=osure, hr_off=-4, override=ours_override)
        else:
            btxt, bp = scripted(ref, rng, flips=bflip, sure=bsure, hr_off=bhr, drop_box=extra.get("base_drop_box", False))
            otxt, op = scripted(ref, rng, flips=oflip, sure=osure, hr_off=ohr)
        if not cfg.with_heart_rate:
            btxt = "\n".join(l for l in btxt.split("\n") if not l.startswith("Heart rate"))
            otxt = "\n".join(l for l in otxt.split("\n") if not l.startswith("Heart rate"))
        reads = {
            "base": core.model_read("base", scripted_reply(btxt, BASE_REASONING[it["kind"] if it["kind"] in BASE_REASONING else "clean"], bp, core.MODELS["base"]), 4200 + rng.randint(0, 2500)),
            "ecg": core.model_read("ecg", scripted_reply(otxt, None, op, core.MODELS["ecg"]), 900 + rng.randint(0, 400)),
        }
        refd = None if ref is None else {**ref, "ecg_id": it["ecg_id"], "variant": it["kind"]}
        items.append({**{k: it[k] for k in ("id", "title", "kind", "ecg_id", "display", "thumb", "sha256")},
                      "response": core.response(reads, cfg, mock=True, stored=None, reference=refd)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"note": "MOCK. Invented answers in the team's format, parsed by the eval's parser. "
                                            "Not model output.", "gallery": items}, indent=1))
    for it in items:
        m = it["response"]["models"]
        print(it["id"], "base:", m["base"]["boxed"], m["base"]["complete"], "ours:", m["ecg"]["boxed"], m["ecg"]["heart_rate"])


if __name__ == "__main__":
    main()
