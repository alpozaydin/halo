> Part of `inek3/ege/` (owner: Ege, @egemertbalcik). Written on 8 Dec 2026 by research agents under Ege's direction, supervised by a second agent. Paths in the text such as `research/deep/r2-serving/...` refer to this folder; `team-repos/halo-private` means this repository. Nothing here has run on a GPU unless the text says so.

# r2-serving: the Glimmer serving contract for the generator, the general-ability check and the demo

Agent `r2-serving`, round 2, 8 Dec 2026. Code: `research/deep/r2-serving/`. Running notes: `supervision/agent-notes/r2-serving.md` (its CONTRACT block is the short version of this page).

Tags: **[V]** checked now in source or files, **measured** (command given), **[inf]** my inference, **estimate**, **[relayed]** someone else's claim that I did not re-check. Round-1 claims keep their tags unless re-checked here. vLLM paths are inside the **vllm-0.32.0 PyPI sdist** (sha256 `d2c957d5eee3d0985012151315ddc62cbe0cd368fc96a5fc3510438d9dddf2ad`, checked against PyPI's JSON). They are written `vllm/...`. Team-repo paths are under `team-repos/`.

**Nothing here ran on a GPU or on a real vLLM.** "Verified" means read in the exact source version, or run on CPU with the real template, tokenizer and copied vLLM logic.

---

## Readiness

The serving contract is ready for the other agents to build on (`CONTRACT STATUS: READY-FOR-WAVE-2` in the notes).

What exists:
- the exact `vllm serve` line;
- request bodies for a plain ECG read, an exact P(yes) read, a teacher-forced P(yes) probe and a tool call;
- parsing rules, image rules, the default-effort answer, max_tokens and seed guidance, and a resource estimate.

Every flag and field is confirmed in the vLLM 0.32.0 source that the team's serving image ships. `glimmer_serving.py` encodes the contract and can be imported. `stub_server.py` mimics the response shape of vLLM 0.32 with the Glimmer parsers. The test suite runs **Alp's unmodified `predict.py`** against the stub and passes 37/37 (measured).

What is not ready, and cannot be without a GPU:
- the whole serve line has never started on the Halo vLLM image;
- vLLM has never served our LoRA;
- no reasoning length of the base model has been measured on vLLM;
- cold-start time is unknown.

The stub copies the response format, not the model's judgement. Its yes/no answers and reasoning lengths are made up.

Checklist against the brief:

| Item | Status |
|---|---|
| Serving contract on one page: command, request JSON for plain answer, P(yes) probe and tool call, parsing rules | done, below [V source; T GPU] |
| Q1 vLLM version and Glimmer registration | done [V] |
| Q2 LoRA modules, tower vs LM, `--max-lora-rank`, base and LoRA on one server | done [V source]; real serving [relayed, Halo, one run] |
| Q3 template, reasoning line, how `reasoning_effort` reaches it, parser and field names, what "low" does | done [V]; what "low" does to the model: measured only through OpenRouter (Alp's probe) |
| Q4 tool parser, format, `--enable-auto-tool-choice` | done [V source]; no Glimmer tool call has run anywhere [relayed] |
| Q5 logprobs through vLLM with images, LoRA and reasoning; pitfalls | done [V source + CPU test] |
| Q6 preprocessing, team render size, one shared resize function | done [V + measured]; `prepare_image()` |
| Q7 memory, max_model_len, H100 vs B200, load time, Modal snapshots | estimate + cited docs |
| Q8 seeds, batch invariance | done [V source]; batch invariance untested on Glimmer |
| Review 01 (a)–(d), default effort, image tokens per size | done (§3, §4) |
| Review 02 S1–S3, N1 | done (notes file, 2026-12-08 13:13 TR entry) |
| Request builder module + stub server + tests | done, 37/37 measured |

---

## Serving contract (one page)

**Image and engine.** `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, which runs vLLM 0.32.0 with transformers 5.19.0 and Model Runner V2. It is not the training image `halo:blackwell-1.3.0`, which has no vLLM. Set `VLLM_SERVER_DEV_MODE=0`.

**Command** (`glimmer_serving.serve_argv(halo_dir, lora_path)`):
```
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --served-model-name glimmer-base --dtype bfloat16 \
  --chat-template <halo>/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --chat-template-content-format openai \
  --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
  --max-model-len 8192 --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --gpu-memory-utilization 0.92 --max-num-seqs 64 --max-logprobs 20 --port 8000 \
  --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules ecg-lora=<adapter dir or hub id>
```
- For the general-ability check, use `--max-model-len 65536 --limit-mm-per-prompt '{"image": 8, "video": 0}'`.
- `"model": "glimmer-base"` runs the base and `"model": "ecg-lora"` runs the adapter.

**A. Plain ECG read, with exact P(yes)** (`ecg_request(model, jpeg, seed=request_seed(run_seed, ecg_id, variant, condition))`):
```json
{"model": "ecg-lora",
 "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<2016x1568 JPEG>"}},
    {"type": "text", "text": "<inek3.ecg.report.build_question(...)>"}]}],
 "temperature": 0.0, "max_tokens": 1536, "reasoning_effort": "low", "seed": 1177623737,
 "logprobs": true, "logprob_token_ids": [916, 1537, 3318, 3775, 8628, 15580, 17313, 19690]}
```
- For OpenRouter or a server older than vLLM 0.32, use `ecg_request(..., logprobs="top", openrouter=True)`. It sends `"top_logprobs": 20` and `"reasoning": {"effort": "low"}`.

**B. Teacher-forced P(yes) for one statement** (`statement_probe_request(model, jpeg, "STACH", answered={"SR": True, "AFIB": False})`):
```json
{"model": "ecg-lora", "messages": [<same user turn>, {"role": "assistant", "content": "SR: yes\nAFIB: no\nSTACH:"}],
 "temperature": 0.0, "max_tokens": 1, "reasoning_effort": "low",
 "logprobs": true, "logprob_token_ids": [916, 1537, 3318, 3775, 8628, 15580, 17313, 19690],
 "add_generation_prompt": false, "continue_final_message": true}
```
This renders `...<|start|>assistant to=user<|message|>SR: yes\nAFIB: no\nSTACH:` with no trailing `<|eot|>` (§3.4).

**C. Tool call** (`tool_request(model, messages, tools, reasoning_effort="high")`):
```json
{"model": "glimmer-base", "messages": [{"role": "user", "content": "Weather in Paris?"}],
 "tools": [{"type": "function", "function": {"name": "get_weather", "description": "...", "parameters": {...}}}],
 "tool_choice": "auto", "reasoning_effort": "high", "max_tokens": 4096, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 7}
```

**Parsing rules** (`parse_reply`, `statement_probs`, `yes_no_prob`, `probe_prob`):
1. **Answer and reasoning fields.**
   - `message.content` is the `to=user` answer only.
   - `message.reasoning` (not `reasoning_content`) is the `to=self` reasoning.
   - `message.tool_calls[*].function.arguments` is a JSON string.
   - `finish_reason == "length"` means truncated: log it and count it as unparseable.
2. **What the logprobs list covers.**
   - `logprobs.content` covers every generated token: reasoning, channel framing, the answer and the final `<|eot|>`.
   - Find the answer by the last `to=user<|message|>` in the joined token strings. Never fall back to offset 0.
3. **Per-statement P(yes).**
   - Take the first non-space token after `^NAME:` inside the answer.
   - Compute P(yes) = Σyes / (Σyes + Σno) over that entry's alternatives plus the sampled token, counting each string once.
4. **Effort and sampling.**
   - Send `reasoning_effort` on every request. When it is unset, the template writes `Reasoning strength: high.`
   - Send temperature, top_p and top_k explicitly. When they are unset, the request runs at T=1.0, top_p 0.95, top_k 64.
   - Send max_tokens explicitly. When it is unset, the limit is max_model_len minus the prompt.
5. **Images.**
   - Every image goes through `prepare_image()` and arrives at 2016×1568, which is 4,032 image tokens.
   - Send images as `image_url` data URIs. A Halo training-row part `{"type": "image"}` gets HTTP 400.
6. **No system message on ECG requests.**
   - The training rows have none (build_dataset.py:82-85), so the trained prompt includes the template's default system block: "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: low." (jinja:118-134).
   - A client system message replaces that whole block (jinja:139-162).

---

## Round-1 claim audit (serving-related claims in 03, 04, 05, 06, 07 and SUMMARY)

| # | Round-1 claim (where) | Tag then | Status now | Evidence |
|---|---|---|---|---|
| 1 | Serve from `halo:vllm-0.32.0-1.3.0` (06:269, serve_vllm.sh:3; 04:327) | relayed | **confirmed** | human-docs/modal.md:321,335; Dockerfile.vllm:14,21 |
| 2 | vLLM is 0.32.0 and registers Glimmer (04:77; 07:115) | V/relayed | **confirmed** | vllm/model_executor/models/registry.py:537 |
| 3 | `--max-lora-rank` default 16; values 1,8,16,32,64,128,256,320,512 (06:263) | relayed | **confirmed** | vllm/config/lora.py:26,33 |
| 4 | `--enable-tower-connector-lora` makes vLLM apply an all-linear adapter's tower weights (06 rec 10; serve_vllm.sh:17,37) | relayed | **corrected** | Glimmer does not set `supports_tower_connector_lora` (default False, vllm/model_executor/models/interfaces.py:200). With the flag on, vLLM logs "…does not support it. This will be ignored." (vllm/lora/model_manager.py:252-258). An all-linear adapter must be merged. 04:50,167-169 had this right. |
| 5 | vLLM 0.32 ignores tower/projector LoRA on Glimmer (04:50,167-169; SUMMARY:61) | V | **confirmed** | same lines as #4 |
| 6 | The template says "Reasoning strength: high" by default (06 rec 2) | V | **confirmed** | Halo jinja:79; rendered with probes/tok_probe.py |
| 7 | `--revision` is needed because vLLM ignores the adapter's recorded revision (06:265; serve_vllm.sh) | relayed | still relayed (Halo human-docs/checkpoints.md:162-164); harmless to pass | not traced in vLLM source |
| 8 | `--chat-template` is needed; vLLM never reads the template beside the adapter (serve_vllm.sh notes) | relayed | **confirmed in effect**: the template comes from the server flag (serving.py:192-202) | |
| 9 | Server flags `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice` (06, 07:173, 03:331, 04:329) | V/relayed | **confirmed**: both parsers are registered | vllm/reasoning/__init__.py:151; vllm/tool_parsers/__init__.py:177 |
| 10 | Without the reasoning parser the `to=self` header lands in the content (07:151, 03:151) | V (relayed Halo) | **confirmed** in parser code; also breaks predict.py's anchoring (§3.1) | muse_glimmer_reasoning_parser.py:125-136,243-275 |
| 11 | Reasoning segment `<|start|>assistant to=self<|message|>…<|eom|>`, answer `…to=user<|message|>…<|eot|>` (03:153) | V | **confirmed**; `<|eom|>` (200007) is not a stop token, only 200001/200008 are | tokenizer probe; generation_config.json |
| 12 | vLLM answers HTTP 400 to a training row's `{"type":"image"}` part (03:147) | relayed | **confirmed**: part types accepted are image_url, input_image, image_pil and image_embeds | vllm/renderers/chat_utils.py:1960-2012 |
| 13 | Images over 4,096 patches are scaled down (04:121); the brief's "only shrinks" | V/relayed | **corrected (detail)**: under the cap each side snaps to the nearest 28-px multiple and can grow by less than 28 px (300×200 → 308×196). It never enlarges toward the cap. | vllm/transformers_utils/processors/muse_glimmer.py:117-150; transformers image_processing_muse_glimmer.py:55-87; test |
| 14 | Render at exact multiples of 28 px so the resize is a no-op (04:15) | inf | **confirmed** | as #13 |
| 15 | 1680×784 crop = 1,680 tokens, shared `resize_for_glimmer` (SUMMARY:51; 02) | measured | arithmetic **confirmed**; **conflicts** with the team's 2016×1568 (Conflict C2) | glimmer_grid test |
| 16 | Answers end in `Answer: <CODE>`; parse the last `Answer:` line (03:305, 07:176, 04:234) | proposal | **superseded by the team format** (Conflict C1) | report.py:34-85 |
| 17 | H100 80 GB fits bf16 + LoRA, ~60 GB weights + ~15 GB KV (07:124) | inf | **confirmed (estimate)**: 59.55 GB weights; ~10 GB KV at 0.92 utilisation [estimate] | index metadata `total_size` |
| 18 | Cold start ~1.5–3 min (07:124) | estimate | **still open**. Weights alone need ≥24 s at the Volume's "up to 2.5 GB/s". | modal.com/docs/guide/volumes |
| 19 | Modal vLLM compile "about ten seconds when loaded from the cache" (07:124) | relayed | **confirmed quote** | modal.com/docs/examples/vllm_inference |
| 20 | Base and LoRA on one server under two names (06 rec 5, 07:14, 04:68, SUMMARY:84) | relayed | **confirmed** in source (`--lora-modules`); a Glimmer adapter served once [relayed, muse-glimmer.md:86] | |
| 21 | Sampling follows the card: T 1.0, top_p 0.95, top_k 64 (06 rec 5; 04:387) | V | **confirmed**; these are also what a request gets when it sends nothing | generation_config.json; vllm/config/model.py:354,1847-1890 |
| 22 | `--limit-mm-per-prompt '{"image": 8}'` (06:267) | relayed | **confirmed** flag; add `"video": 0` | |
| 23 | Eval decode ≤800 tokens per item at "low" (03:368) | estimate | **consistent** with Alp's probe (max 777 completion tokens at low); still unmeasured on vLLM | exp/ecg-baseline/run1/results/clean_full-low.jsonl |
| 24 | GRPO sampling `max_tokens 256` at T=1.0 (05:182) | proposal | **open risk**: fine for a LoRA that answers directly at "low". Without `reasoning_effort` the template says high, and 256 truncates. | §3.3 |
| 25 | vLLM serving the Glimmer LoRA was not measured (SUMMARY:118) | — | **still open**: only Halo's one-run note | |
| 26 | Wake the demo on intent, one H100, OpenRouter fallback for the base (07:14-35) | proposal | compatible. If GPU snapshots are used, note the DEV_MODE conflict (§2.3). | |

---

## Conflicts for Ege

| # | Round 1 says | Team code says | Recommendation |
|---|---|---|---|
| C1 | Single-label superclass and a final line `Answer: <CODE>` (research/03-question-generator.md:305; 07-demo.md:176; 04-training.md:234) | Nine yes/no lines, optional heart rate, sorted multi-label `\boxed{…}` (team-repos/halo-private/inek3/ecg/report.py:34-56, parse 72-85; DECISIONS.md D6/D10) | Build for the team format; `glimmer_serving` does. Alp's format also gives a P(yes) per statement from one generation, which round 1's format cannot. |
| C2 | Crop the blank band and render at 1680×784 = 1,680 tokens, 6.0 px/mm (SUMMARY.md:51; research/02-rendering) | Full page at 2016×1568 = 4,032 tokens (render.py:26, build_dataset.py:115 default `full`; pilot-lora.yaml:38 `max_length: 4608` sized for it) | Serve whatever was trained: **2016×1568** for the pilot. It is also the grid the processor picks for a raw 2200×1700 kit page, so even a client that forgets to resize lands on the same tokens. Round 1's resolution argument (more px/mm in fewer tokens) is a training choice for Ege and Alp. Changing it means re-rendering and retraining, and serving must follow. |
| C3 | — | `EVAL-PLAN.md:85-87`: a separate teacher-forced pass per class ("Is <class> present? Answer yes or no"). `predict.py:75-103`: P(yes) read inline from one free generation. | See §3.4. Recommendation: keep the inline read as primary (it is the trained format), add the trained-format teacher-forced probe as a check, and drop the separate-question pass or demote it to secondary. Ege and Alp decide, and EVAL-PLAN should be edited to match. |
| C4 | — | `predict.py:129` `--max-tokens` default 400 | Raise to **1536**. In Alp's probe, 18% of base answers on clean full-size ECGs at "low" spent more than 337 reasoning tokens (54/300), and 400 − 337 = 63 tokens is what the answer and framing need. Photo renders: 6%; low-res renders: 10% (measured on run1 jsonl; different prompt, so [inf] for ours). The LoRA should need ~65 tokens [inf: it trains without reasoning], so truncation falls on the base side and biases the paired AUROC in our favour (§3.3). |
| C5 | — | `predict.py:159-166` sends no per-request `seed`; `--seed` only feeds the shuffle control | Add `"seed": request_seed(args.seed, ecg_id, variant, condition)` and write it to the row. At T=0 it changes nothing, but sampled runs become reproducible and the jury's 3 seeds are honoured visibly (§3.2). |
| C6 | — | `predict.py:81` `answer_start = max(text.rfind(content.strip()), 0)` | Anchor on the last `to=user<|message|>` and return None when it is absent (`glimmer_serving.answer_start`). The current fallback to 0 reads statement lines out of the reasoning when generation stops inside it (§3.1, test-proven on the stub). |
| C7 | 06 rec 10: pass `--enable-tower-connector-lora` for plan B | — (not in team code) | The flag is ignored on Glimmer (audit #4). Plan B (`all-linear`) must be merged before serving. |
| C8 | Put the reasoning level in an explicit in-row system line, "…Reasoning strength: low." (04-training.md:30-33,44), partly because offline GRPO on images refuses `reasoning_effort_field` [relayed, 04:32] | No system message; the level goes through `reasoning_effort_field` (build_dataset.py:82-90, pilot-lora.yaml:15), so the default system block renders | Serving follows whatever trains. For the pilot that means **no system message** plus `reasoning_effort: low` (contract rule 6). If GRPO on images later forces a system line, every client (eval, generator, demo) must send that exact system text, and `glimmer_serving.ecg_request` must change with it. Ege and Alp decide before v1. |

---

## Decisions / recommendations

1. **Serve from `halo:vllm-0.32.0-1.3.0` with exactly the command above.** Both parsers and the Halo template are required. Pin `--chat-template-content-format openai`, so the image renders as `<|patch|>` followed directly by the text, as in training. Add a `serve` function to `inek3/modal/ecg_pipeline.py`, which has none today: gate D7 (Dec 9) needs one.
2. **Every request sends `reasoning_effort` explicitly:** `"low"` for every ECG read (generator, eval, demo), and the agreed level for general checks. A request without it runs at "high", with sampling at T=1.0. If the jury's general check sends none, that is the condition our model is judged in.
3. **Read P(yes) with `logprob_token_ids`** (exact, all 8 yes/no spellings) on our vLLM. Fall back to `top_logprobs: 20` only on OpenRouter. Anchor on the last `to=user<|message|>`.
4. **Set ECG `max_tokens` to 1536**, and store `finish_reason` in every output row. Count truncations as unparseable and report them per model.
5. **Images:** everyone calls `glimmer_serving.prepare_image()`. Files already at 2016×1568 pass through byte for byte; anything else is EXIF-rotated, then resized like render.py. Use `fit="pad"` for demo uploads with odd aspect ratios. **No system message** on ECG requests (C8).
6. **Seeds:** derive a per-request seed from the run seed and the item key, and record it. Keep T=0 for the primary ECG read: the jury's three seeds then give identical numbers, and that should be stated in the writeup as intended.
7. **P(yes) method (C3):** the inline read stays primary. Run the trained-format teacher-forced probe on fold 9 to check that the two agree.
8. **LoRA:** keep LM-only targets (pilot-lora.yaml:24). Plain `--enable-lora --max-lora-rank 64` serves them. Any tower or projector adapter must be merged first.
9. **GPU:** one H100 80 GB is enough for ECG serving and the demo. Use a B200 for the general check at 65k context, or run it on H100 with `--max-num-seqs` ≤ 16 [estimate].
10. **Demo cold start:** if Modal GPU snapshots are used, they need `VLLM_SERVER_DEV_MODE=1` and `--enable-sleep-mode`. Then never expose the raw vLLM port; proxy `/v1/chat/completions` only.
11. **First GPU minutes on Dec 9:** start the server and run `tests/test_e2e_stub.py`'s request builders against it. Five ECGs × {base, lora} × {inline, probe}, plus one tool call, settle every [T] here.

---

## 1. Engine, LoRA, template, parsers (Q1–Q4)

### 1.1 Engine (Q1) [V]
- The serving image is `halo:vllm-0.32.0-1.3.0` (human-docs/modal.md:321,335).
  - It is built from `vllm/vllm-openai:v0.32.0` (Dockerfile.vllm:14,21).
  - It ships transformers 5.19.0 (Dockerfile.vllm:9-10).
  - It pins `VLLM_USE_V2_MODEL_RUNNER=1` (Dockerfile.vllm:51).
  - It adds Halo patches through sitecustomize (Dockerfile.vllm:104-112).
- vLLM is not in the training image or the lockfile. pyproject.toml:64 says vLLM runs in separate containers, and uv.lock has no `vllm` package.
  - So `ecg_pipeline.py`'s `train_image` cannot serve.
- Glimmer is registered as `MuseGlimmerForConditionalGeneration` → `muse_glimmer.MuseGlimmerForCausalLM` (vllm/model_executor/models/registry.py:537).
  - The class supports LoRA, multimodal input, pipeline parallelism and Eagle3 (muse_glimmer.py:1377-1378).
  - `<|patch|>` (200092) is the image placeholder that vLLM expands into `<|image_start|>` + N×`<|patch|>` + `<|image_end|>` (muse_glimmer.py:128,398-422). The Halo template writes the same `<|patch|>` (jinja:12).

### 1.2 LoRA (Q2) [V source]
- `pilot-lora.yaml:24` targets `language_model.layers.N.(self_attn.(original_attention.)?(q|k|v|o)_proj | mlp.(gate|up|down)_proj)`.
  - That is 52 × 7 modules, 728 tensors, 383.4M parameters (muse-glimmer.md:84,88) [relayed].
  - Nothing in the tower or projector is adapted, and neither is the attention output gate.
- vLLM's mapper renames the adapter keys to its own modules: `model.language_model.` → `model.` (muse_glimmer.py:1419-1455; vllm/lora/utils.py:167-220; worker_manager.py:129-135).
  - q/k/v and gate/up pack into `qkv_proj` / `gate_up_proj` (packed_modules_mapping, muse_glimmer.py:1457-1460).
  - The attention gate is renamed `output_gate_proj`, which the adapter does not touch.
  - An unexpected module stops the server at startup (lora_model.py:240-275), so a wrong adapter fails loudly.
- `--max-lora-rank` choices and default are in vllm/config/lora.py:26,33.
- `--lora-modules name=path_or_hub_id` serves base and adapter from one server. Discord says loading by hub id works [relayed, sources/discord.md:24].
- Tower and connector adapters: see audit #4. A merge is required.

### 1.3 Template and reasoning effort (Q3) [V]
- The Halo template is the hub template, except that it reads `reasoning_effort` before `reasoning_strength` and falls back to `'high'` (jinja:78-84). It writes the line `Reasoning strength: <level>.` into the default system block (jinja:119-134).
  - If the caller sends its own system message, the line is appended unless the text already contains "reasoning strength"/"reasoning effort" (jinja:139-154).
- How `reasoning_effort` reaches the template:
  - `ChatCompletionRequest.build_chat_params` puts the top-level `reasoning_effort` into the template kwargs (vllm/entrypoints/openai/chat_completion/protocol.py:621-656).
  - `merge_kwargs` lets it override `chat_template_kwargs.reasoning_effort` unless it is None (vllm/renderers/params.py:36-48).
  - The server-wide `--default-chat-template-kwargs` fills in only when neither is sent (params.py:104-120; serving.py:192-202).
  - `resolve_chat_template_kwargs` keeps only the variables the template uses (vllm/renderers/hf.py:715-745). `reasoning_effort` is one of them (measured: `jinja2.meta` probe in probes/tok_probe.py).
  - So Alp's `chat_template_kwargs` form (predict.py:170) works.
- **Default when the request sends none: "high".** Rendered with the real template (probes/tok_probe.py):
  `<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients: "self", "user".<|eot|><|start|>user<|message|><|patch|>QUESTION<|eot|><|start|>assistant`.
- vLLM accepts `none/minimal/low/medium/high/xhigh/max` (protocol.py:252-264) and passes them through verbatim. The card names only low/medium/high/xhigh, so never send the others.
- **What "low" does.** It is a single system-prompt line; there is no budget. Base Glimmer at "low" on full ECGs (OpenRouter/DeepInfra, measured by Alp) used these token counts (`exp/ecg-baseline/run1/results/clean_full-low.jsonl`, summarised by my script):

  | Run | Reasoning tokens, median / p90 / max | Completion tokens, median / p90 / max |
  |---|---|---|
  | Base, effort low | 255 / 379 / 612 | 361 / 505 / 777 |
  | Base, effort high | 1,265 / 2,307 / 4,677 | 1,359 / 2,397 / 4,336 |

  Our ECG rows train at "low" with no `reasoning_content` (build_dataset.py:80-90). So training teaches ` to=user<|message|>SR: …` straight after `<|start|>assistant` (training render, probes/tok_probe.py). The tuned model should therefore skip reasoning at "low" [inf].
- **Parser** `--reasoning-parser muse_glimmer` (vllm/reasoning/muse_glimmer_reasoning_parser.py):
  - It sets `skip_special_tokens=False` (125-136).
  - The `to=self` bodies go to `message.reasoning`, and the `to=user` body becomes `content` (243-275).
  - The field name in 0.32 is `reasoning`. Clients should accept `reasoning_content` too (`parse_reply` does).

### 1.4 Tool calling (Q4) [V source]
- Use `--enable-auto-tool-choice --tool-call-parser muse_glimmer` (vllm/tool_parsers/muse_glimmer_tool_parser.py).
- **Format.** The model writes ATEM in a channel addressed to the tool:
  `<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>`.
- **What the parser returns.**
  - It keeps only invokes in tool channels, never in reasoning or answer channels (lines 115-156, 245-271).
  - Parameter values are JSON-decoded when possible, else kept as strings (104-112).
  - A doubled `name.name` is collapsed back to the registered name (317-342).
  - The result is OpenAI `tool_calls` with JSON-string arguments.
- **tool_choice.**
  - It defaults to `"auto"` when tools are present (protocol.py:951-954).
  - `required` and named choices are not grammar-constrained for this parser (tool parser 204-240).
- **Template.** It writes the tool schemas into the system block and raises if a history message's `arguments` is a JSON string (jinja:21-45). Clients replaying tool turns must pass arguments as objects.
- Halo: "no rollout made a tool call" through this parser [relayed, muse-glimmer.md:43]. The parser code is detailed and handles truncation, but no Glimmer tool call has been seen working. First GPU check: one BFCL-style call.

## 2. Logprobs, images, resources, seeds (Q5–Q8)

### 2.1 Logprobs (Q5) [V source + CPU test]
- **Chat endpoint, not completions.** Images go in through chat. `predict.py` uses chat.
- **What the list covers.** `logprobs.content` is built from all output token ids before the parser splits the text (vllm/entrypoints/openai/chat_completion/serving.py:984-995).
  - It covers reasoning, framing tokens (`<|message|>`, `<|eom|>`, `<|start|>`, ` to`, `=user`…) and the answer.
  - It also includes the final `<|eot|>` id, whose text is not in `output.text` (vllm/v1/engine/detokenizer.py:107-113).
  - If `include_reasoning: false`, logprobs are dropped entirely (serving.py:1003-1009).
- **Token strings.** They are decoded one id at a time into readable text (`" yes"`, not `"Ġyes"`; serving.py:1242-1333; base/serving.py:306-323; detokenizer_utils.py:143-170). Joined, they reproduce the raw text with special tokens.
- **Exact label scoring.** vLLM 0.32 adds `logprob_token_ids`. Traced end to end in source:
  1. request field (protocol.py:295-305);
  2. `to_sampling_params` sets `logprobs=None` when ids are given (protocol.py:758-766);
  3. `num_logprobs = len(ids)` (sampling_params.py:886-892);
  4. the V2 sampler computes logprobs when ids exist (v1/worker/gpu/sample/sampler.py:118-185);
  5. it uses a full-vocabulary log-softmax over the listed ids (v1/worker/gpu/sample/logprob.py:111-184);
  6. the output processor returns them (v1/engine/logprobs.py:54-70);
  7. the chat layer returns all listed ids as `top_logprobs` (serving.py:1323-1328, `return_all`).

  Limits: at most 128 ids (sampling_params.py:31), and do not also set a different `top_logprobs` (936-967). [T on GPU]
- **Logprob mode.** The default is `raw_logprobs`, i.e. before temperature and top-k (config/model.py:287). At T=0 that makes no difference.
- **Tokens** (measured on tokenizer.json @1297fd7, probes/tok_probe.py):
  - The word after `NAME:` is one token: `" yes"` 19690 or `" no"` 916. Other spellings: `"yes"` 8628, `" Yes"` 15580, `"Yes"` 17313, `"no"` 1537, `" No"` 3318, `"No"` 3775.
  - The whole answer with heart rate and box is 55 tokens.
  - Pitfall: names tokenise as several pieces (`S`,`BR`,`AD`,`:`), so anchor on characters, not on token boundaries. Both predict.py and `glimmer_serving` do.
- **LoRA.** Logprobs are computed on the served model's logits, so the adapter applies. There is nothing LoRA-specific in the path [inf from code].
- **`prompt_logprobs`.** predict.py does not use it. The chat endpoint exposes `prompt_logprobs: int` (top-k per prompt token; protocol.py:294) but not `prompt_logprob_token_ids`, which exists only in `SamplingParams` (sampling_params.py:350-360). Teacher forcing on the chat endpoint therefore goes through `continue_final_message` + `max_tokens: 1` (§3.4).

### 2.2 Images (Q6) [V + measured]
- **Processor.** patch 14 × merge 2 = 28 px per token side; cap 4,096 (dl-glimmer-meta/preprocessor_config.json).
  - The grid rule is in vllm/transformers_utils/processors/muse_glimmer.py:117-150. Training uses the same rule in transformers' `smart_resize` (image_processing_muse_glimmer.py:55-87). Resampling is LANCZOS on both sides.
  - Serving side [V]: vLLM's processor uses PIL `Image.resize` to the grid size (processors/muse_glimmer.py:193-201); at equal size PIL returns a copy.
  - Training side [inf]: transformers calls `tvF.resize` with no equal-size shortcut of its own (transformers 5.24.1 image_processing_backends.py:234-287). That it is a no-op at equal size depends on torchvision, which I did not check.
  - The same file also falls back from LANCZOS to BICUBIC on GPU or old torchvision (lines 251-259). That is one more reason to hand both sides images already on the grid.
- **One image costs N + 2 prompt tokens** (`<|image_start|>`, `<|image_end|>`).

| Size | Grid (h×w patches) | Image tokens | Use |
|---|---|---|---|
| 2016×1568 | 56×72 | 4,032 (+2) | **team training default** (render.py:26 `full`, build_dataset.py:115) |
| 2200×1700 (raw kit page) | → 56×72 | 4,032 (+2) | the processor resizes it to 2016×1568 itself |
| 1120×868 | 31×40 | 1,240 (+2) | render.py `low` |
| 1680×784 | 28×60 | 1,680 (+2) | round-1 proposal (C2) |

- Alp's probe measured prompt totals of 4,179 tokens for full images and 1,387 for low, consistent with the table plus ~145 text tokens.
- **Shared function:** `glimmer_serving.prepare_image()` (see Decisions 5).
- **Content format.** I ran vLLM's own content-format detector (renderers/hf.py:323-509, copied verbatim) on the Halo template. It detects `openai` (probes/content_format_probe.py, measured).
  - In that mode an `image_url` part becomes `{"type":"image"}` (chat_utils.py:2016-2024), and the template writes `<|patch|>QUESTION` with no separator, identical to the training render.
  - The `string` format would join parts with `"\n"` (chat_utils.py:1855,1872-1885). That is why the flag is pinned.

### 2.3 Resources (Q7) [estimate unless cited]
- **Weights:** 59.55 GB bf16 (model.safetensors.index.json `total_size`). The LoRA is 383M params, about 0.77 GB [inf].
- **KV cache per token:**
  - 13 full-attention layers × 2 KV heads × 128 × (K+V) × 2 B = 13 KiB;
  - the 39 sliding-window layers hold at most 2,048 tokens, about 80 MB per request (config.json; muse-glimmer.md:9);
  - so an ECG request (~4.2k + 1.5k tokens) needs about 0.15 GB, and a 65k general-eval sequence about 0.95 GB.
- **H100 80 GB** at 0.92 utilisation leaves about 10 GB of KV. That is plenty for ECG serving and the demo, but only about 10 concurrent full-length 65k sequences.
- **B200 180 GB** is comfortable for the general check.
- **max_model_len:** 8192 for ECG; 65536 for the general check (06's choice).
- **Load time:** a Modal Volume reads up to 2.5 GB/s (modal.com/docs/guide/volumes), so weights alone take ≥24 s. With engine init, torch.compile and CUDA graphs, expect a few minutes cold [estimate]. Modal's vLLM example says compile is "about ten seconds when loaded from the cache" (modal.com/docs/examples/vllm_inference).
- **GPU memory snapshots:**
  - They are alpha: `enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True}`. Modal reports "3-10x faster" (modal.com/docs/guide/memory-snapshot).
  - Modal's vLLM recipe uses `--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1`, warms up, sleeps, snapshots, then wakes on restore. It needs `modal deploy` and pays off after a few cold starts (modal.com/docs/examples/vllm_snapshot).
  - It conflicts with Halo's advice to set DEV_MODE=0 on reachable servers (human-docs/modal.md:348-352). See Decisions 10.

### 2.4 Seeds and determinism (Q8) [V source]
- The per-request `seed` is accepted (protocol.py:238).
- The V2 runner keeps one seed per request. A random one is drawn if none is given (v1/worker/gpu/sample/states.py:54-58).
- Sampling uses a counter-based RNG hashed on (seed, position) (v1/worker/gpu/sample/gumbel.py:66-140). A seeded request therefore draws the same random numbers whatever else is in the batch.
- The logits themselves can still differ in the last bits with batch composition. The result is rare divergence at sampled tokens, and at T=0 only at near-ties.
- `VLLM_BATCH_INVARIANT=1` exists. It works only on the flash_attn, flex and triton attention backends (vllm/envs.py:636; model_executor/determinism/batch_invariant.py:1429-1440; v1/attention/selector.py:244) [T: never tried with Glimmer's vision encoder].
- Not needed for us: report the noise floor instead (06's base-vs-base pass).

## 3. Audit of `inek3/ecg/predict.py` against vLLM 0.32 + Glimmer (review 01)

### 3.1 (a) Do the logprobs align with `content`?
- **Yes, when the server runs `--reasoning-parser muse_glimmer`.**
  - The joined token strings reproduce the raw output (§2.1), and `content` is a verbatim slice of it.
  - So `text.rfind(content.strip())` (predict.py:81) finds the answer after the reasoning, and the anchors `NAME:` resolve inside the answer.
  - Test-proven on the stub with Glimmer's real tokenizer: reasoning with decoy draft lines is skipped, and predict.py and `glimmer_serving.statement_probs` give identical numbers.
- **The failure case:** `answer_start = max(rfind, 0)`. When `content` is empty or not found, the search starts at offset 0, and `text.find(f"{name}:", 0)` is unanchored. Content is empty when generation stops inside the reasoning (max_tokens) or when the server runs without the reasoning parser.
  - Any `SR: yes`-like line in the reasoning is then read as the answer.
  - On the stub (reasoning with draft lines `SR: yes`, max_tokens 120), predict.py returned `content=""`, `statements.SR=None`, but `statement_probs.SR` set from the reasoning token. The fixture's arrival was asserted first (test 3b).
  - Fix: anchor on the last `to=user<|message|>` and return None otherwise (`glimmer_serving.answer_start`).
- **Second issue, top-5.** The top-5 list can drop `" no"` when the model is confident, which gives P(yes)=1.0 exactly. Ties hurt AUROC. Fix: `logprob_token_ids` (§2.1).

### 3.2 (b) No per-request seed
- predict.py:159-166 sends no `seed`. At `temperature: 0` that is harmless: the jury's three seeds (CONTEXT.md:59) will give the same rows up to batch numerics.
- For reproducible multi-seed eval:
  1. pass `"seed": request_seed(args.seed, ecg_id, variant, condition)`;
  2. store it, with `finish_reason`, in the output row;
  3. say in the writeup that the primary read is greedy, so the seeds differ only through item sampling (r2-generator) and batch numerics.
- If any eval is sampled (e.g. T=1.0 for a self-consistency variant), the per-request seed makes it reproducible across runs.

### 3.3 (c) `max_tokens=400`
- **Base model.** It needs reasoning (p90 379, max 612 at "low" in Alp's probe), plus the 55-token answer and about 8 framing tokens: about 445 at p90 and 680 at max [inf; the probe used a different, single-letter prompt].
  - At 400, a base answer survives only if reasoning ≤ ~337 tokens. Alp's probe exceeded that on 54/300 = 18% of clean full-size items (photo 6%, low-res 10%; measured on `exp/ecg-baseline/run1/results/*.jsonl`, different prompt). Those answers lose the statement lines and the box. predict.py would record them as all-None without a `finish_reason` (stub test 3, arrival asserted).
- **LoRA.** It trains on rows without reasoning (build_dataset.py:80-90), so it should need about 65 tokens [inf: not yet observed].
- **Bias.** Truncation therefore hits the base side only and inflates the paired difference.
- **Recommendation:** 1536, and log `finish_reason`. The stub shows the same p90 reasoning completes at 1536.

### 3.4 (d) EVAL-PLAN teacher-forced pass vs predict.py inline read

| Variant | What it asks | Pros | Cons |
|---|---|---|---|
| **EVAL-PLAN.md:85-87**: one pass per class, "Is <class> present? Answer yes or no" | 9 separate prompts per image | Matches TRIPOD-LLM wording; each class independent of the others' answers | A prompt the LoRA never trained on, so it measures a different behaviour than the trained read. Needs the answer channel prefilled, or the first token is ` to` and the reasoning; the plan does not say how. 9× the requests (the image prefix is cached) [inf]. |
| **Trained-format probe** (`statement_probe_request`): prefill `to=user<|message|>SR: …\nNAME:`, 1 token, yes/no ids | 9 requests per image, trained prompt | Trained format; no reasoning, so base and LoRA are scored alike; exact probabilities; independent of max_tokens. Verified on CPU that the prompt ends at `NAME:` with no `<|eot|>` (probes/continue_probe.py; transformers v5.19.0 chat_template_utils.py:545-610; vLLM calls `tokenizer.apply_chat_template`, renderers/hf.py:826). | Prefilling earlier lines with the model's own answers needs a first pass; prefilling with gold answers leaks labels across statements. Removes the base model's reasoning, which may be part of how it reads. |
| **predict.py inline**: one free generation, read P(yes) at each line | 1 request per image | Cheapest; exactly the trained behaviour; decision and probability come from the same pass | For the base model the probability is conditioned on its reasoning (fine, but then truncation matters, §3.3); the order of lines couples statements. |

Recommendation:
- Keep inline as primary and fix §3.1 and §3.3.
- Run the trained-format probe with the model's own greedy answers as prefix on fold 9 as an agreement check. For the LoRA it should match inline almost exactly [inf].
- Treat the EVAL-PLAN separate-question pass as secondary, or drop it, and edit EVAL-PLAN to match.
- Ege decides.

## 4. Code and tests

`research/deep/r2-serving/`:
- `glimmer_serving.py`: constants with sources, `serve_argv`, `glimmer_grid`, `prepare_image`, `image_part`, `ecg_question`, `ecg_request`, `statement_probe_request`, `tool_request`, `request_seed`, `parse_reply`, `answer_start`, `statement_probs`, `yes_no_prob`, `probe_prob`. Standard library only; Pillow is needed for `prepare_image`.
- `stub_server.py`: a standard-library HTTP stub of vLLM 0.32's chat endpoint for Glimmer.
  - It copies the reasoning-parser regexes and ATEM extraction from vLLM 0.32.0 (Apache-2.0).
  - Logprobs cover all tokens; it supports `logprob_token_ids`, `continue_final_message`, seeds, `finish_reason: length`, effort precedence with "high" as the default, and the HTTP 400/404 errors.
  - It uses Glimmer's real tokenizer when given `--tokenizer`.
  - Answers and reasoning lengths are invented (low 255, high 1,265 tokens by default; flags change them).
- `tests/test_e2e_stub.py`: 37 checks, including Alp's unmodified `predict.py` run as a subprocess with `PYTHONPATH=team-repos/halo-private` (read-only).
  - Command (measured, 37/37): `scratchpad/venv-r2-serving/bin/python -I research/deep/r2-serving/tests/test_e2e_stub.py --tokenizer scratchpad/dl-r2-glimmer-tok/tokenizer.json --halo team-repos/halo-private`.
- `probes/tok_probe.py` (token ids, template render, template variables), `probes/content_format_probe.py` (vLLM's detector on the Halo template), `probes/continue_probe.py` (teacher-forced prompt tail).

Downloads (scratchpad, ~150 MB total, under the 200 MB budget):
- `dl-r2-vllm032` (vLLM 0.32.0 sdist from PyPI, Python sources only, 49 MB);
- `dl-r2-glimmer-tok` (tokenizer.json and tokenizer_config.json from huggingface.co at revision 1297fd7, 28 MB);
- `dl-r2-tf519` (transformers v5.19.0 `chat_template_utils.py` from github.com, 40 KB);
- `venv-r2-serving` (tokenizers, jinja2, pillow, requests; 73 MB).

## 5. Not verified, and why
- The serve line, LoRA loading, the parsers and `logprob_token_ids` on a real GPU: no GPU by rule.
- Base reasoning length on vLLM, as opposed to OpenRouter/DeepInfra with another prompt: not run.
- That the tuned LoRA emits no reasoning at "low": inferred from the training rows. The stub only assumes it.
- Glimmer tool calls end to end: never observed by anyone [relayed].
- Cold-start and load times on Modal: estimates.
- Batch-invariant mode with Glimmer: untested.
- `--revision` being ignored for adapters: relayed from Halo docs.
