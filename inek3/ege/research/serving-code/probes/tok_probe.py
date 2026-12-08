"""Tokenizer probes for Glimmer (rev 1297fd7): special ids, stop ids, yes/no tokenisation in the answer format.

Run: python -I tok_probe.py <tokenizer.json> <halo jinja>
"""
import json
import sys

import jinja2
import jinja2.meta
import jinja2.sandbox
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
template_src = open(sys.argv[2]).read()

def ids(s):
    return tok.encode(s, add_special_tokens=False).ids

def show(s):
    enc = tok.encode(s, add_special_tokens=False)
    return list(zip(enc.ids, [tok.decode([i], skip_special_tokens=False) for i in enc.ids]))

for name in ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>",
             "<|patch|>", "<|image|>", "<|video|>", "<|image_start|>", "<|image_end|>"]:
    print(name, tok.token_to_id(name))
print("id 200001 ->", tok.id_to_token(200001), "| id 200008 ->", tok.id_to_token(200008), "| id 200018 ->", tok.id_to_token(200018))

for w in ["yes", " yes", "Yes", " Yes", "no", " no", "No", " No", "YES", " NO"]:
    print(repr(w), ids(w))

answer = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 72 bpm\n\\boxed{NORM}"
print("answer tokens:", len(ids(answer)))
for i, t in show(answer):
    print(f"  {i:>7} {t!r}")

# Render the Halo template the way vLLM would for a one-image ECG request.
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
import jinja2.meta
print("template vars:", sorted(jinja2.meta.find_undeclared_variables(env.parse(template_src))))
def raise_exception(msg):
    raise jinja2.TemplateError(msg)
env.globals["raise_exception"] = raise_exception
tpl = env.from_string(template_src)
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "QUESTION"}]}]
for effort in [None, "low"]:
    kw = {"bos_token": "<|begin_of_text|>", "add_generation_prompt": True}
    if effort:
        kw["reasoning_effort"] = effort
    print(f"--- rendered (reasoning_effort={effort}):")
    print(repr(tpl.render(messages=msgs, **kw)))
# Training render of one row (assistant answer, no reasoning_content), reasoning_effort low
row = msgs + [{"role": "assistant", "content": answer}]
print("--- training render:")
print(repr(tpl.render(messages=row, bos_token="<|begin_of_text|>", add_generation_prompt=False, reasoning_effort="low")))
