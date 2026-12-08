"""Does a system message carrying "Reasoning strength: low." render byte-identically to reasoning_effort="low"?

Halo's muse-glimmer-reasoning-effort.jinja skips its kwarg-driven effort line when the system prompt already holds
one (template lines 139-157). If the bytes match, offline GRPO on images (which refuses reasoning_effort_field,
scripts/training/grpo/offline.py:160-166) can still train at a chosen level by baking it into the prompt.

    <venv with jinja2>/bin/python -I effort_in_system_check.py <snapshot dir>
"""
import json
import sys
from pathlib import Path

import jinja2

snap = Path(sys.argv[1])
src = (snap / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text()
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(x)
tpl = env.from_string(src)
user = {"role": "user", "content": "Read this ECG."}
ans = {"role": "assistant", "content": "SR: yes"}
SYS = "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: {}."
for level in ("low", "high"):
    a = tpl.render(messages=[user, ans], reasoning_effort=level, bos_token="<|begin_of_text|>",
                   add_generation_prompt=False)
    b = tpl.render(messages=[{"role": "system", "content": SYS.format(level)}, user, ans],
                   bos_token="<|begin_of_text|>", add_generation_prompt=False)
    c = tpl.render(messages=[user, ans], bos_token="<|begin_of_text|>", add_generation_prompt=False)
    print(f"{level}: kwarg vs system-message identical = {a == b}; no-kwarg default renders "
          f"{'high' if 'Reasoning strength: high.' in c else '?'}")
    if a != b:
        import difflib
        print("\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="")))
print(repr(a[:220]))
