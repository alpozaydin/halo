"""CPU test of the r4-recipe patch (template answer_route + predict.py --answer-route/--probe). No GPU, no network.

1. Template (the ECG serving copy inek3/ecg/muse-glimmer-ecg-route.jinja; Halo's own template stays untouched): with answer_route="user" the generation prompt equals the TRAINING render of an ECG row up to and
   including "<|start|>assistant to=user<|message|>" (string identity; Q measured that this tail tokenises as
   [<|start|>, assistant, ' to', '=user', '<|message|>'] in research/deep/r3/ecg-quality/q1_probe_design.out).
   Without the kwarg the render is byte-identical to the unpatched template (general check unaffected).
   A tool prompt and a probe (continue_final_message) render are also unchanged by the patch.
2. predict.py against a fake vLLM (canned replies shaped like vLLM 0.32 chat replies): --answer-route user sends
   chat_template_kwargs.answer_route and parses content + inline P(yes); --probe sends 9 continue_final_message
   requests with logprob_token_ids and reads P(yes) per statement.
Usage: python3 -I t1_patch_cpu.py
"""
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox

HERE = Path(__file__).resolve().parent
PATCH = HERE.parent / "patch"
sys.path.insert(0, str(PATCH / "b"))
sys.dont_write_bytecode = True


def env():
    e = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                     extensions=[jinja2.ext.loopcontrols])
    e.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, indent=indent)
    e.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
    return e


TPL_A = env().from_string((PATCH / "a/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text())
TPL_B = env().from_string((PATCH / "b/inek3/ecg/muse-glimmer-ecg-route.jinja").read_text())  # the ECG serving copy
from inek3.ecg.report import build_question  # noqa: E402

Q = build_question(True)
USER = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]}
ANSWER = "SR: yes\nAFIB: no\nSTACH: no\nSBRAD: no\nNORM: yes\nMI: no\nSTTC: no\nCD: no\nHYP: no\nHeart rate: 61 bpm\n\\boxed{NORM}"
BOS = "<|begin_of_text|>"
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    fails += not cond


train = TPL_B.render(messages=[USER, {"role": "assistant", "content": ANSWER}], bos_token=BOS,
                     add_generation_prompt=False, reasoning_effort="low")
gen_route = TPL_B.render(messages=[USER], bos_token=BOS, add_generation_prompt=True, reasoning_effort="low",
                         answer_route="user")
check("route render ends with ' to=user<|message|>'", gen_route.endswith("<|start|>assistant to=user<|message|>"))
check("route render is a prefix of the training render", train.startswith(gen_route))
check("training render continues with the answer right after the forced header", train[len(gen_route):].startswith("SR: yes"))
for kw in ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"}, {"answer_route": ""}):
    a = TPL_A.render(messages=[USER], bos_token=BOS, add_generation_prompt=True, **{k: v for k, v in kw.items() if k != "answer_route"})
    b = TPL_B.render(messages=[USER], bos_token=BOS, add_generation_prompt=True, **kw)
    check(f"no-kwarg render unchanged {kw}", a == b)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
msgs = [{"role": "user", "content": "Weather in Paris?"}]
check("tool prompt unchanged", TPL_A.render(messages=msgs, tools=tools, bos_token=BOS, add_generation_prompt=True)
      == TPL_B.render(messages=msgs, tools=tools, bos_token=BOS, add_generation_prompt=True))
probe_a = TPL_A.render(messages=[USER, {"role": "assistant", "content": "AFIB:"}], bos_token=BOS, add_generation_prompt=False, reasoning_effort="low")
probe_b = TPL_B.render(messages=[USER, {"role": "assistant", "content": "AFIB:"}], bos_token=BOS, add_generation_prompt=False, reasoning_effort="low")
check("probe render (continue_final_message input) unchanged", probe_a == probe_b)
# transformers' continue_final_message cuts after the final content; emulate: cut at last 'AFIB:'
cut = probe_b[: probe_b.rindex("AFIB:") + len("AFIB:")]
check("probe tail = '...<|start|>assistant to=user<|message|>AFIB:'", cut.endswith("<|eot|><|start|>assistant to=user<|message|>AFIB:"))
check("probe prefix (before AFIB:) == route generation prompt", cut[: -len("AFIB:")] == gen_route)

# ---- predict.py against a fake server ----
spec = importlib.util.spec_from_file_location("predict_b", PATCH / "b/inek3/ecg/predict.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
sent = []


def tok(t, yes_lp=None):
    d = {"token": t, "logprob": -0.01}
    if yes_lp is not None:
        d["top_logprobs"] = [{"token": " yes", "logprob": yes_lp}, {"token": " no", "logprob": math.log(1 - math.exp(yes_lp))}]
    return d


def fake_post(url, headers, body):
    sent.append(body)
    if body.get("continue_final_message"):
        name = body["messages"][-1]["content"][:-1]
        p = 0.8 if name == "NORM" else 0.1
        return {"choices": [{"message": {"content": " yes"}, "finish_reason": "length",
                             "logprobs": {"content": [{"token": " yes", "logprob": math.log(p),
                                                       "top_logprobs": [{"token": " yes", "logprob": math.log(p)},
                                                                        {"token": "yes", "logprob": -30.0},
                                                                        {"token": " no", "logprob": math.log(1 - p)}]}]}}]}
    # route leg: vLLM's muse_glimmer parser returns the whole header-less output as content
    toks = []
    for line in ANSWER.split("\n"):
        if ":" in line and line.split(":")[0] in P.STATEMENTS:
            name, val = line.split(": ")
            toks += [tok(name), tok(":"), tok(" " + val, math.log(0.7 if val == "yes" else 0.2)), tok("\n")]
        else:
            toks += [tok(line), tok("\n")]
    toks = toks[:-1]
    return {"choices": [{"message": {"content": ANSWER, "reasoning": None}, "finish_reason": "stop",
                         "logprobs": {"content": toks}}], "usage": {"prompt_tokens": 4214}}


P._post = fake_post
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    from PIL import Image
    Image.new("RGB", (64, 48), "white").save(d / "x.jpg")
    row = {"ecg_id": 1, "patient_id": 1, "variant": "clean",
           "prompt": json.dumps([{"role": "user", "content": [{"type": "image", "image": str(d / "x.jpg")}, {"type": "text", "text": Q}]}])}
    (d / "rows.jsonl").write_text(json.dumps(row) + "\n")
    for flags, out in ((["--answer-route", "user"], "route.jsonl"), (["--probe"], "probe.jsonl")):
        sent.clear()
        sys.argv = ["predict", "--rows", str(d / "rows.jsonl"), "--out", str(d / out), "--base-url", "http://x/v1",
                    "--model", "M", "--workers", "1", *flags]
        P.main()
        rec = json.loads((d / out).read_text().splitlines()[0])
        if out == "route.jsonl":
            check("route: one request with chat_template_kwargs answer_route=user, effort low",
                  len(sent) == 1 and sent[0]["chat_template_kwargs"] == {"reasoning_effort": "low", "answer_route": "user"})
            check("route: parsed 9 statements + HR + box", all(v is not None for v in rec["statements"].values())
                  and rec["heart_rate"] == 61 and rec["boxed"] == ["NORM"])
            check("route: inline P(yes) read on every line (SR .7, AFIB .2)",
                  abs(rec["statement_probs"]["SR"] - 0.7) < 1e-6 and abs(rec["statement_probs"]["AFIB"] - 0.2) < 1e-6)
            check("route: mode recorded", rec["mode"] == "route-user")
        else:
            check("probe: 9 requests, each continue_final_message with '<NAME>:' and no trailing space",
                  len(sent) == 9 and all(b["continue_final_message"] and not b["add_generation_prompt"]
                                         and b["messages"][-1]["content"].endswith(":") for b in sent))
            check("probe: logprob_token_ids = 8 yes/no ids incl 19690/916", all(19690 in b["logprob_token_ids"] and 916 in b["logprob_token_ids"] for b in sent))
            check("probe: top_logprobs=20 sent with logprob_token_ids", all(b.get("top_logprobs") == 20 and b["logprobs"] is True for b in sent))
            check("probe: no answer_route kwarg on probe requests", all("answer_route" not in b["chat_template_kwargs"] for b in sent))
            check("probe: P(NORM)=.8, P(MI)=.1 (yes spellings summed)", abs(rec["statement_probs"]["NORM"] - 0.8) < 1e-6
                  and abs(rec["statement_probs"]["MI"] - 0.1) < 1e-6)
# guard: a reasoning turn under --answer-route must stop the run (unpatched template on the server)
def fake_reasoning(url, headers, body):
    r = fake_post(url, headers, body)
    r["choices"][0]["message"]["reasoning"] = "SR: rhythm looks regular..."
    return r


P._post = fake_reasoning
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    from PIL import Image
    Image.new("RGB", (64, 48), "white").save(d / "x.jpg")
    row = {"ecg_id": 1, "patient_id": 1, "variant": "clean",
           "prompt": json.dumps([{"role": "user", "content": [{"type": "image", "image": str(d / "x.jpg")}, {"type": "text", "text": Q}]}])}
    (d / "rows.jsonl").write_text(json.dumps(row) + "\n")
    sys.argv = ["predict", "--rows", str(d / "rows.jsonl"), "--out", str(d / "g.jsonl"), "--base-url", "http://x/v1",
                "--model", "M", "--workers", "1", "--answer-route", "user"]
    try:
        P.main()
        raised = False
    except RuntimeError as e:
        raised = "reasoning turn" in str(e)
    check("route guard: a reasoning turn under --answer-route raises", raised)
    check("route guard: nothing written for the bad row", not (d / "g.jsonl").exists() or not (d / "g.jsonl").read_text().strip())
# ---- review 20 B1: probe reader = glimmer_serving.yes_no_prob rule; top_logprobs sent; S1: Halo template untouched
check("Halo's shipped template is byte-identical in the patched tree",
      (PATCH / "a/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_bytes()
      == (PATCH / "b/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_bytes())
ch = lambda entry: {"logprobs": {"content": [entry]}}  # noqa: E731
only_entry = {"token": " yes", "logprob": math.log(0.9), "top_logprobs": []}
check("probe reader: winning token only in the entry itself (empty top_logprobs) -> 1.0",
      P.probe_yes_prob(ch(only_entry)) == 1.0)
entry_not_in_top = {"token": " yes", "logprob": math.log(0.6), "top_logprobs": [{"token": " no", "logprob": math.log(0.3)}]}
check("probe reader: sampled yes missing from top_logprobs is still counted -> 0.6/0.9",
      abs(P.probe_yes_prob(ch(entry_not_in_top)) - 0.6 / 0.9) < 1e-9)
dup = {"token": " yes", "logprob": math.log(0.6), "top_logprobs": [{"token": " yes", "logprob": math.log(0.6)},
                                                                     {"token": " no", "logprob": math.log(0.3)},
                                                                     {"token": "No", "logprob": None}]}
check("probe reader: sampled token repeated in top_logprobs counted once; None logprob skipped -> 0.6/0.9",
      abs(P.probe_yes_prob(ch(dup)) - 0.6 / 0.9) < 1e-9)
check("probe reader: no yes/no anywhere -> None", P.probe_yes_prob(ch({"token": "**", "logprob": -0.1, "top_logprobs": []})) is None)
check("probe reader: no logprobs -> None", P.probe_yes_prob({"logprobs": None}) is None)

# ---- predict_lora smoke check (extracted from ecg_pipeline.py with ast; modal is not installed locally)
import ast  # noqa: E402
src = (PATCH / "b/inek3/modal/ecg_pipeline.py").read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_smoke_check")
ns = {"Path": Path}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "ecg_pipeline._smoke_check", "exec"), ns)
check("predict_lora serves the ECG route template", 'f"/repo/{ECG_ROUTE_TEMPLATE}"' in src and
      'ECG_ROUTE_TEMPLATE = "inek3/ecg/muse-glimmer-ecg-route.jinja"' in src)
good_route = {"ecg_id": 1, "content": ANSWER, "reasoning": None, "statement_probs": dict.fromkeys(P.STATEMENTS, 0.3),
              "usage": {"completion_tokens": 58}}
bad_route = {**good_route, "reasoning": "SR: rhythm looks regular", "content": "SR: yes"}
good_probe = {"ecg_id": 1, "statement_probs": dict.fromkeys(P.STATEMENTS, 0.3)}
bad_probe = {"ecg_id": 1, "statement_probs": {**dict.fromkeys(P.STATEMENTS, 0.3), "AFIB": None}}


def smoke(rows, mode):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.jsonl"
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        try:
            ns["_smoke_check"](str(f), mode)
            return True
        except RuntimeError:
            return False


check("serving image pinned to the plain vllm-0.32.0-1.3.0 tag, digest recorded in a comment",
      'VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"\n' in src
      and "sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db" in src)
serve_templates = {fn.name: [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.JoinedStr) and "/repo/" in ast.unparse(n)]
                   for fn in ast.parse(src).body if isinstance(fn, ast.FunctionDef) and fn.name in ("predict", "predict_lora")}
check("predict() and predict_lora() serve the same ECG route template",
      serve_templates.get("predict") == serve_templates.get("predict_lora") == ["f'/repo/{ECG_ROUTE_TEMPLATE}'"])
check("smoke: good forced-route rows pass", smoke([good_route] * 3, "route"))
check("smoke: a reasoning turn under forced route fails", not smoke([good_route, bad_route], "route"))
check("smoke: good probe rows pass", smoke([good_probe] * 3, "probe"))
check("smoke: a missing probe P(yes) fails", not smoke([good_probe, bad_probe], "probe"))
check("smoke: an empty file fails", not smoke([], "probe"))
print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAIL'}")
