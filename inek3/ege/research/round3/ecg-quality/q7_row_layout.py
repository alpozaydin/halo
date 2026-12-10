"""Q6/Q7: exact token layout of one pilot training row: tokens before the image, image tokens, tokens after it
(question + answer), for several image sizes; and which part of the image a token at the END of the row sees
directly in a 2,048-token sliding-window layer. Needs `tokenizers` and `jinja2` (run in any venv that has them):
    inek3/ege/research/round3/forgetting/dl/venv/bin/python -I q7_row_layout.py  (agent F's venv: tokenizers + jinja2)
"""
import math
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the read-only snapshot
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer

ROOT = Path("~/Developer/halo-competition")
SNAP = ROOT / "inek3/ege/research/round3/src/halo-work-524a49a6"
TOK = Path("~/Developer/halo-competition-backup/r2-data/dl-r2-glimmer-tok/tokenizer.json")
sys.path.insert(0, str(SNAP))
from inek3.ecg.report import build_question  # noqa: E402

tok = Tokenizer.from_file(str(TOK))
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
tpl = env.from_string((SNAP / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text())
answer = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 72 bpm\n\\boxed{NORM}"
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_question(True)}]},
        {"role": "assistant", "content": answer}]
text = tpl.render(messages=msgs, add_generation_prompt=False, bos_token="<|begin_of_text|>", reasoning_effort="low")
ids = tok.encode(text, add_special_tokens=False).ids
PATCH = 200092
pos = [i for i, t in enumerate(ids) if t == PATCH]
assert len(pos) == 1, pos
before, after = pos[0], len(ids) - pos[0] - 1
print(repr(text[:400]))
print(f"rendered row: {len(ids)} text tokens with one <|patch|> placeholder; {before} before it, {after} after it "
      f"(question + answer + framing)")
prompt_only = tpl.render(messages=msgs[:1], add_generation_prompt=True, bos_token="<|begin_of_text|>", reasoning_effort="low")
print(f"prompt-only text tokens (incl. placeholder): {len(tok.encode(prompt_only, add_special_tokens=False).ids)}")
W = 2048
for w, h in ((2016, 1568), (1344, 1008), (1372, 1064), (1120, 868)):
    gw, gh = w // 28, h // 28
    n_img = gw * gh + 2  # <|image_start|> + patches + <|image_end|>
    total = before + n_img + after
    # a token at the end of the row sees the previous W tokens in a sliding layer
    img_seen = max(0, min(n_img - 2, W - after))
    rows_seen = img_seen / gw
    print(f"{w}x{h}: grid {gw}x{gh} = {gw * gh} patches, row total {total} tokens; last token's 2,048 window covers "
          f"{img_seen} image tokens = bottom {rows_seen:.1f} of {gh} patch rows ({img_seen / (gw * gh):.0%} of the page); "
          f"px/mm (kit page 279.4 x 215.9 mm) x {w / 279.4:.2f}, y {h / 215.9:.2f}; aspect {w / h:.3f} vs page 1.294")
