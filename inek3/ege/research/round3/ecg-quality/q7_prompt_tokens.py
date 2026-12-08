"""Q7: prompt/completion token counts per condition, from the preds' own `usage`. Usage: python3 -I q7_prompt_tokens.py"""
import collections
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
from common import load_preds  # noqa: E402
for m in ("base", "tuned"):
    c = collections.Counter((p["condition"], p["variant"], p["usage"]["prompt_tokens"]) for p in load_preds(m))
    print(m, sorted(c.items()))
    comp = [p["usage"]["completion_tokens"] for p in load_preds(m) if p["condition"] == "image"]
    print("  completion tokens image: min/median/max", min(comp), np.median(comp), max(comp))
