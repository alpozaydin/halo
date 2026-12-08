"""Render a teacher-forced probe prompt exactly as transformers' apply_chat_template(continue_final_message=True)
does (tag-append, render, truncate at the tag; transformers v5.19.0 utils/chat_template_utils.py:545-610, the
version in halo:vllm-0.32.0 per Dockerfile.vllm:9-10), with the Halo Glimmer template, then tokenize the tail.
Usage: python -I continue_probe.py <tokenizer.json> <halo jinja>"""
import sys

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
tpl = env.from_string(open(sys.argv[2]).read())
TAG = "CONTINUE_FINAL_MESSAGE_TAG "

def render_continue(messages, **kw):
    chat = [dict(m) for m in messages]
    final = chat[-1]["content"]
    if isinstance(final, list):  # vLLM's "openai" content format hands the template a list of parts
        parts = [dict(p) for p in final]
        for p in reversed(parts):
            if "text" in p:
                final = p["text"]
                p["text"] = p["text"] + TAG
                break
        chat[-1]["content"] = parts
    else:
        chat[-1]["content"] = final + TAG
    out = tpl.render(messages=chat, add_generation_prompt=False, bos_token="<|begin_of_text|>", **kw)
    assert final.strip() in out and TAG.strip() in out
    loc = out.rindex(TAG.strip())
    return out[:loc] if out[loc:loc + len(TAG)] == TAG else out[:loc].rstrip()

user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "QUESTION"}]}
for content in ("SR:", [{"type": "text", "text": "SR: no\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM:"}], ""):
    prompt = render_continue([user, {"role": "assistant", "content": content}], reasoning_effort="low")
    ids = tok.encode(prompt, add_special_tokens=False).ids
    tail = [tok.decode([i], skip_special_tokens=False) for i in ids[-8:]]
    print(repr(content)[:40], "->", repr(prompt[-60:]))
    print("   last tokens:", tail, "| ends with <|eot|>:", ids[-1] == 200008)
