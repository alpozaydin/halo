"""Q1 design check (CPU only, no server): build the request bodies for three per-class probe designs and render
each exactly as vLLM 0.32 would (transformers' continue_final_message tag-append-truncate, as in
research/deep/r2-serving/probes/continue_probe.py; vLLM maps an input assistant `reasoning` field to both `reasoning`
and `reasoning_content`, vllm/renderers/chat_utils.py:2083-2113), then tokenize the tail with the release tokenizer.

  (b) INDEPENDENT: assistant content "<NAME>:" only. No earlier lines, no to=self. Same prefix for both models.
  (a) EARLIER LINES: glimmer_serving.statement_probe_request: "SR: no\\n...\\n<NAME>:" (conditions on earlier lines).
  (c) AFTER REASONING: assistant {reasoning: <the model's own to=self text>, content: "<NAME>:"}.

Also checks that, in the trained answer, the yes/no word after "NAME:" is the single token " yes"=19690 / " no"=916.
Needs tokenizers + jinja2:  inek3/ege/research/round3/forgetting/dl/venv/bin/python -I q1_probe_design.py  (agent F's venv)
"""
import json
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the read-only snapshot
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer

ROOT = Path("~/Developer/halo-competition")
SNAP = ROOT / "inek3/ege/research/round3/src/halo-work-524a49a6"
tok = Tokenizer.from_file("~/Developer/halo-competition-backup/r2-data/dl-r2-glimmer-tok/tokenizer.json")
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
tpl = env.from_string((SNAP / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text())
sys.path.insert(0, str(SNAP))
from inek3.ecg.report import STATEMENTS, build_question  # noqa: E402

TAG = "CONTINUE_FINAL_MESSAGE_TAG "
YES_NO_IDS = [19690, 916, 8628, 1537, 15580, 3318, 17313, 3775]  # glimmer_serving.py:56-58


def render_continue(messages, **kw):
    chat = [dict(m) for m in messages]
    final = chat[-1]["content"]
    chat[-1]["content"] = final + TAG
    if "reasoning" in chat[-1]:  # what vLLM hands the template
        chat[-1]["reasoning_content"] = chat[-1]["reasoning"]
    out = tpl.render(messages=chat, add_generation_prompt=False, bos_token="<|begin_of_text|>", **kw)
    loc = out.rindex(TAG.strip())
    return out[:loc] if out[loc:loc + len(TAG)] == TAG else out[:loc].rstrip()


def body(model, statement, design, effort="low", own_answers=None, reasoning=None):
    """The JSON body to POST to /v1/chat/completions (image part elided here)."""
    user = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
                                        {"type": "text", "text": build_question(True)}]}
    if design == "b":
        prefix = f"{statement}:"
        asst = {"role": "assistant", "content": prefix}
    elif design == "a":
        earlier = STATEMENTS[: STATEMENTS.index(statement)]
        prefix = "\n".join([f"{n}: {'yes' if own_answers[n] else 'no'}" for n in earlier] + [f"{statement}:"])
        asst = {"role": "assistant", "content": prefix}
    else:
        asst = {"role": "assistant", "reasoning": reasoning, "content": f"{statement}:"}
    return {"model": model, "messages": [user, asst], "add_generation_prompt": False, "continue_final_message": True,
            "reasoning_effort": effort, "max_tokens": 1, "temperature": 0, "logprobs": True,
            "logprob_token_ids": YES_NO_IDS}


def show(b, label):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": b["messages"][0]["content"][1]["text"]}]},
            b["messages"][1]]
    text = render_continue(msgs, reasoning_effort=b["reasoning_effort"])
    ids = tok.encode(text, add_special_tokens=False).ids
    tail = [tok.decode([i], skip_special_tokens=False) for i in ids[-8:]]
    print(f"--- {label}: {len(ids)} text tokens (1 <|patch|> placeholder)\n    tail: {repr(text[-90:])}\n    last tokens: {tail}"
          f"\n    ends with <|eot|>: {ids[-1] == 200008}")


def main():
    show(body("ecg-lora", "AFIB", "b"), "(b) independent, AFIB")
    show(body("ecg-lora", "SR", "b"), "(b) independent, SR (identical to the inline read's first line)")
    own = dict.fromkeys(STATEMENTS, False) | {"SR": True}
    show(body("ecg-lora", "AFIB", "a", own_answers=own), "(a) earlier lines, AFIB")
    show(body("glimmer-base", "AFIB", "c", reasoning="The ECG shows an irregularly irregular rhythm without P waves."),
         "(c) after own reasoning, AFIB")
    # trained answer tokenization: is the word after 'NAME:' one token?
    ans = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\nCD: no\nHYP: no"
    ids = tok.encode(ans, add_special_tokens=False).ids
    toks = [tok.decode([i]) for i in ids]
    print("\ntrained answer tokens:", list(zip(toks, ids)))
    print("yes/no ids in answer:", [i for i in ids if i in YES_NO_IDS])
    print("\nexample body (b):", json.dumps(body("glimmer-base", "AFIB", "b"))[:700])


if __name__ == "__main__":
    main()
