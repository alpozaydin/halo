"""Q2: what do both models answer for a white page and for no image? Also the shuffled control.

Usage: python3 -I q2_blank.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_preds  # noqa: E402


def main():
    for model in ("base", "tuned"):
        preds = load_preds(model)
        for cond in ("blank", "text_only"):
            rows = [p for p in preds if p["condition"] == cond]
            answers = collections.Counter(p["content"] for p in rows)
            print(f"== {model} / {cond}: {len(rows)} rows, {len(answers)} distinct answers")
            for text, n in answers.most_common(3):
                r = next(p for p in rows if p["content"] == text)
                probs = {k: round(v, 3) if v is not None else None for k, v in r["statement_probs"].items()}
                print(f"  x{n}: {text!r}")
                print(f"     probs={probs} hr={r['heart_rate']} boxed={r['boxed']} reasoning="
                      f"{(r['reasoning'] or '')[:300]!r}")
        # shuffled: how often does the tuned answer equal its answer on the true image?
        img = {p["ecg_id"]: p for p in preds if p["condition"] == "image" and p["variant"] == "clean"}
        sh = [p for p in preds if p["condition"] == "shuffled"]
        same_src = sum(p["content"] == img[p["image_from_ecg_id"]]["content"] for p in sh if p["image_from_ecg_id"] in img)
        n_src = sum(p["image_from_ecg_id"] in img for p in sh)
        print(f"  {model} shuffled: answer identical to the source image's own answer in {same_src}/{n_src}")


if __name__ == "__main__":
    main()
