"""Render a pilot-like ECG row and general prompts with Halo's Muse Glimmer template (as HF renders it: trim_blocks,
lstrip_blocks, loopcontrols), tokenize with the offline Glimmer tokenizer, and mark which tokens Halo's VLM collator
puts in the SFT loss under pilot-lora.yaml (assistant_message_template "<|start|>assistant", PADDED_SPAN_POLICY:
include_marker=True, bound_by_next_start=True; halo/data/collators/vlm.py:49,136; completion_spans.py:25-29,235-269).
The span logic below is a transcription of resolve_completion_spans for these single-turn rows (no torch needed).
Usage: dl/venv/bin/python -I render_rows.py <tokenizer.json> <halo jinja> [marker] [--mask-turn-start-route]"""
import json, sys
import jinja2, jinja2.ext, jinja2.sandbox
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, indent=indent)
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
tpl = env.from_string(open(sys.argv[2]).read())
MARKER = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "<|start|>assistant"
EOS = {200001, 200008}       # <|end_of_text|>, <|eot|> (generation_config eos; glimmer_serving.py TOKEN_IDS)
EOM, START = 200007, 200022  # segment closer <|eom|>, turn opener <|start|>
mk = tok.encode(MARKER, add_special_tokens=False).ids
MASK_ROUTE = "--mask-turn-start-route" in sys.argv

def spans(seq):
    """resolve_completion_spans, PADDED policy, with SpanBounds(turn_opener=<|start|>, segment_closer=<|eom|>)."""
    m = len(mk)
    starts = [i for i in range(len(seq)) if seq[i:i + m] == mk]
    nexts = starts[1:] + [len(seq)]
    out, cont = [], False
    for s, nx in zip(starts, nexts):
        upper = next((k for k in range(s + m, nx) if seq[k] == START and seq[k:k + m] != mk), nx)
        end = next((k for k in range(s + 1, upper) if seq[k] in EOS), -1)
        if cont: out[-1] = (out[-1][0], end)
        else: out.append((s, end))
        opens = s == 0 or seq[s - 1] in EOS or seq[s - 1] == EOM
        cont = opens and end == -1 and upper == nx < len(seq) and seq[upper - 1] == EOM and EOM not in seq[s + m:upper - 1]
    return [(a, b) for a, b in out if b != -1]

def show(name, messages, **kw):
    text = tpl.render(messages=messages, bos_token="<|begin_of_text|>", add_generation_prompt=False, **kw)
    ids = tok.encode(text, add_special_tokens=False).ids
    lab = set()
    for a, b in spans(ids): lab.update(range(a, b + 1))
    if MASK_ROUTE and {200080, 200081, 200090, 200092} & set(ids):  # mask-turn-start-route.patch: image rows only
        lab -= {i for i in range(4, len(ids)) if ids[i] == 76976 and tuple(ids[i - 4:i]) == (200008, 200022, 140680, 328)}
    print(f"\n### {name}\nrendered: {text!r}\n")
    first = min(lab) if lab else len(ids)
    lo = max(0, first - 12)
    for i in range(lo, len(ids)):
        piece = tok.decode([ids[i]], skip_special_tokens=False)
        flag = "LOSS" if i in lab else "    "
        print(f"  {i:4d} {ids[i]:6d} {flag} {piece!r}")
        if i > first + 40 and i < len(ids) - 6:
            print("   ..."); 
            for j in range(len(ids) - 6, len(ids)):
                print(f"  {j:4d} {ids[j]:6d} {'LOSS' if j in lab else '    '} {tok.decode([ids[j]], skip_special_tokens=False)!r}")
            break
    print(f"  tokens in loss: {len(lab)} of {len(ids)}")

Q = "Read this 12-lead ECG. Answer each statement below with yes or no ... as \\boxed{...}.\nSR (sinus rhythm)\n..."
A = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 61 bpm\n\\boxed{NORM}"
ecg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]}, {"role": "assistant", "content": A}]
show("pilot ECG row (reasoning_effort low, no reasoning_content)", ecg, reasoning_effort="low")
show("replay-style row with reasoning (high)", [{"role": "user", "content": "What is 2+3?"},
     {"role": "assistant", "reasoning_content": "2+3=5.", "content": "\\boxed{5}"}], reasoning_effort="high")
tools = [{"type": "function", "function": {"name": "calc_density", "description": "d", "parameters": {"type": "object", "properties": {"m": {"type": "number"}}}}}]
show("replay-style tool row (high)", [{"role": "user", "content": "Density of 6 kg in 2 m3?"},
     {"role": "assistant", "reasoning_content": "Call the tool.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc_density", "arguments": {"m": 6}}}]}],
     reasoning_effort="high", tools=tools)
gen = tpl.render(messages=[{"role": "user", "content": "Janet has 3 apples..."}], bos_token="<|begin_of_text|>", add_generation_prompt=True)
print("\n### general prompt at the default leg (no reasoning_effort -> high), generation prompt\n", repr(gen))
print("   tail tokens:", [tok.decode([i], skip_special_tokens=False) for i in tok.encode(gen, add_special_tokens=False).ids[-4:]])
for s in [" to=self", " to=user", " to=calc_density", " to=self<|message|>", " to=user<|message|>"]:
    ids = tok.encode(s, add_special_tokens=False).ids
    print(f"   {s!r:26s} -> {ids} {[tok.decode([i], skip_special_tokens=False) for i in ids]}")
