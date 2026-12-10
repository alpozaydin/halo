> Part of `inek3/ege/` (owner: Ege, @egemertbalcik). Written on 8 Dec 2026 by research agents under Ege's direction, supervised by a second agent. Paths in the text such as `research/deep/r2-geneval/...` refer to this folder; `team-repos/halo-private` means this repository. Nothing here has run on a GPU unless the text says so.

# r2-geneval · General-ability check, base vs LoRA (deliverable 2), round 2

Written 2026-12-08 by r2-geneval for Ege (inek[3]). Code: `research/deep/r2-geneval/` (round-1 copy, then changed; round-1 folder untouched). Notes log: `supervision/agent-notes/r2-geneval.md`. Built on r2-serving CONTRACT **v3** and r2-rules RULES v2.
Tags: **[V]** checked by me now (file:line or command), **measured** (I ran it; command given), **[inf]** my inference, **estimate**, **[relayed]** someone else's check, **[not opened]**.

---

## Readiness

**Verdict: ready to launch the first GPU probe, not ready to quote numbers.** Everything that can be done without a GPU is done and tested (the stub E2E finished; numbers in §4): pinned data for all four jury categories plus the vision guard is local, every test that was skipped now runs, and the whole chain (request building through r2-serving's contract module -> stub vLLM -> reasoning/tool parsers -> scorers -> paired stats -> compare -> pre-registered decision) ran end to end at real sizes (full tier, 3 seeds, base + LoRA, two effort legs, plus a base-vs-base noise floor), and caught both drops injected into the stub (tool on the default leg, math on the low leg) while the base-vs-base noise floor stayed clean; it also produced one chance SMALL DROP (IFEval), which is why that verdict exists. The one-command Modal runner exists and was reviewed against the installed Modal client source, but has never run on Modal or a GPU. Token counts per answer and B200 throughput are still estimates, so GPU-hours and dollars are ranges until the 20-item probe runs. The self-replay generator writes rows in the format Alp's config reads, and Halo's code path for mixing text-only rows with image rows was traced and supports it (code read, not run on Halo's image).

| # | Definition of ready (brief) | Status |
|---|---|---|
| 1 | Pinned data for instruction, knowledge, math, tool + vision guard downloaded; the 17 skipped tests run | **Done.** IFEval, MMLU-Pro, MMLU, GSM8K, MATH-500, AIME 2026, BFCL v3, MMMU-val, ChartQA local at pinned revisions (472 MB new incl. replay sources; budget 500). 17 previously skipped tests: 14 run and pass with `GENEVAL_NET=1` against the local cache the 3 that stream rows of the 0.7–1 GB optional sets (MMMU-Pro, DocVQA, ChartQA) pass behind `GENEVAL_NET_SLOW=1` (§3.3). Full suite: **69 passed, 3 skipped** (those 3) in 53 s; with the second flag they pass too. |
| 2 | Full pipeline end to end at real sizes through a stub; wall time per stage | **Done (measured).** §4. |
| 3 | Requests match what Glimmer under vLLM accepts/returns (template, reasoning_effort, reasoning field, tool parser) | **Done on CPU** via r2-serving's contract module and stub (regexes copied from vLLM 0.32.0). Hub-vs-Halo template difference found and tested (§2.2). Not run on a real vLLM. |
| 4 | One command (Modal) serving base + LoRA and running everything; reviewed vs current Modal/vLLM; GPU-h and $ | **Written + reviewed + unit/stub tested; not run on Modal.** `modal run modal_geneval.py::main …` (and `::replay`), modal 1.6.4 source cited per API (§5). Cost: §6 (estimate). |
| 5 | Pre-registered decision rule (margins, noise floor) as code + doc, power from real counts | **Done.** `geneval/decision.py` (§7), fixed 2026-12-08 (SMALL DROP added the same day on stub data). |
| 6 | Self-replay general mix in exact Halo SFT format, reasoning consistent with ECG rows | **Done on CPU** (`geneval/replay.py`, §8). Mixed text+image rows: supported in Halo's code path [V code, not run]. |

---

## Round-1 claim audit

Round-1 report: `research/06-general-eval.md` (R1). Status: confirmed / corrected / still open.

| # | Round-1 claim (tag) | Status | Evidence now |
|---|---|---|---|
| 1 | Biggest risk is behaviour drift, not lost knowledge [inf] | still open (strengthened) | ECG rows carry no `reasoning_content` (build_dataset.py:81-84) and train at `low` (report.py:27), so they render `<|start|>assistant to=user…` with no `to=self` (Halo jinja:186-212) [V]. Only a GPU run can show whether this transfers to `high`. |
| 2 | Halo template writes `to=self` only from `reasoning_content`; default "high" | confirmed | jinja:79-83, 187-189 [V] |
| 3 | Stock UltraChat rows contain no reasoning; don't use them as the mix | confirmed | Template needs `reasoning_content` (jinja:187); ultrachat_200k rows are role/content only [V via replay fork's loader] |
| 4 | Self-replay ≈ 8M tokens, ≈ $3 (estimate) | corrected | §8.4 (replay fork's estimate with measured prompt tokens) |
| 5 | MMLU-Pro is the knowledge set | corrected | Alp's EVAL-PLAN.md:145 names MMLU: both now pooled (Conflict G1) |
| 6 | MMMU-Pro (+ChartQA, DocVQA) is the vision guard | corrected | MMMU-Pro 682 MB, DocVQA 1,056 MB at pinned revs (HF tree API, measured) exceed the local budget; EVAL-PLAN.md:146 names MMMU-val -> MMMU-val (847 MC rows, 341 MB) + ChartQA (69 MB); MMMU-Pro/DocVQA optional, Modal-only (G2) |
| 7 | Serve flags in `serve_vllm.sh` | corrected | Now `glimmer_serving.serve_argv` (CONTRACT v3 item 2): adds `--chat-template-content-format openai`, `"video": 0`, `--max-logprobs 20` |
| 8 | Sampling T 1.0 / top_p 0.95 / top_k 64, effort "high" sent explicitly | confirmed + extended | CONTRACT v3 item 5: same values are vLLM's defaults from generation_config. New primary leg sends **nothing** (`--jury-default`) |
| 9 | `message.reasoning` (vLLM) vs `reasoning_content` (SGLang) | confirmed | CONTRACT item 6 [relayed V] |
| 10 | 3 seeds, paired bootstrap, margins 2/3 pt | confirmed + extended | decision.py adds noise-floor gate, two legs, ship call (§7) |
| 11 | Power simulation (measured simulation) | confirmed | Re-run not needed; closed-form power on real counts added (§7.2) |
| 12 | Final full run 96M tokens, $20–50; plan's "~1 h, ~$10" 3–5× low (estimate) | corrected upward | Two legs + MMLU + MMMU-val: 146M output tokens, $41–124 (central $70) for full base+LoRA; $61–186 with the noise floor (estimate, §6) |
| 13 | Throughput 4k–10k tok/s on one B200 (estimate) | corrected (still estimate) | 2.5k–8k, anchored on NVIDIA's TRT-LLM table for Llama 3.3 70B FP4 on B200 (3,270 tok/s/GPU at 1k in/8k out) [V by Modal fork, URL in §6] |
| 14 | B200 $7.49/h | confirmed | modal.com/pricing $0.002081/s, read 2026-12-08 [V by Modal fork] |
| 15 | `modal_app.py` draft (not run) | corrected | 8 defects fixed (§5.2); replaced by `modal_geneval.py` |
| 16 | No Halo rollout made a tool call through `muse_glimmer` parser | confirmed | agent-docs/models/muse-glimmer.md "Rollout engines" para [V] |
| 17 | Halo exam-QA grader scored all 48 Glimmer answers 0 | confirmed | muse-glimmer.md "Environmental GRPO" bullet [V] |
| 18 | "39 passed" locally | reconciled | 39 = with `GENEVAL_NET=1`; without it 22 pass / 17 skip [measured] |
| 19 | Jury's 2 h limit does not apply to the general check [inf] | still open [inf] | r2-rules Q2/Q3: limit stated for our eval command only |
| 20 | Per-row reasoning level across a concatenated dataset list (dataset-formats.md:113-119) | confirmed | dataset-formats.md:113-119; corpus.py:168-197 [V] |
| 21 | Adapter scaling = WiSE-style, linear in alpha | still open | not re-checked |
| 22 | Plan-B all-linear needs `--enable-tower-connector-lora` (R1 rec 10; checkpoints.md:177-184) | **corrected** [relayed from r2-serving, V in vLLM source] | Glimmer does not set `supports_tower_connector_lora`; vLLM ignores the flag with a warning (vllm/model_executor/models/interfaces.py:200, vllm/lora/model_manager.py:252-258; research/deep/r2-serving.md audit #4). An all-linear adapter must be **merged** before serving. The pilot adapter is LM-only, so plain `--enable-lora` suffices (CONTRACT item 3). |
| 23 | `dataset_ratio` is a kept fraction, not a weight (human-docs/data.md:53-60) | still open | not re-checked |
| 24 | BFCL `.`→`_` renaming because the template splits names on `.` | confirmed | jinja:56,99 (`fn.name.split('.')[0]` for namespaces) [V] |
| 25 | Per later candidate: LoRA side of quick tier ≈ 16M tokens, 45 min, $5 (R1:52, estimate) | corrected (still estimate) | Two legs now: quick base+LoRA 45.9M tokens ≈ $23 central → LoRA side ≈ $11; `--reuse-base-from` added so base is paid once (§5.1) |
| 26 | Jury may serve through our launch line or their own (R1:96, [inf]) | still open, sharpened | If they use vLLM's default (hub) template, `reasoning_effort` is ignored and the date line is added (§2.2) [V] |
| 27 | Template and parsers decide what the jury sees (R1:100, [inf]) | confirmed in part | Hub vs Halo render differences [V]; parser behaviour still only via copied regexes |
| 28 | AIME: 30 items, SE ≈ 4 pt, anchor only (R1:138, estimate) | confirmed | Stub E2E: AIME 95% CI ±10 pt at 30 × 3 [measured, stub]; left out of math pooling |
| 29 | lm-eval-harness reasoning/tool handling not verified; lighteval not inspected (R1:220-221) | still open (not needed) | Halo ships no general-eval suite to mirror (§1) [V]; custom client kept |
| 30 | Not executed: serve script, Modal draft, GPQA real rows, DocVQA memory (R1:335-341) | partly closed | Serve line = contract; Modal draft replaced; DocVQA now optional and read per parquet file (whole table in RAM on Modal, ~1 GB, fine at 64 GB) [inf]; GPQA still gated/untested |
| 31 | Throughput 4k–10k, LoRA/long contexts cut 3–8× (R1:384-386, estimate/[inf]) | corrected (estimate) | see row 13 |
| 32 | Tokens per request per bench (R1:392-406, estimate) | still open | stub cannot measure; first GPU probe (`--limit 20`) replaces them; `estimate --probe` reads them |
| 33 | Server start-up ≈ 10 min (R1:419, estimate) | corrected (estimate) | ~6 min warm / ~25 min cold incl. 59.55 GB download (CONTRACT item 14) |
| 34 | Reasoning-level binding is the most likely root cause (R1:438, [inf]) | still open | mechanism confirmed (per-row levels render; replay test), effect needs a GPU |
| 35 | All-linear adapters move vision more (R1:458, [inf]) | not applicable | pilot adapter is LM-only (CONTRACT item 3) |
| 36 | "Single-purpose" escape does not fit us (R1:98, [inf]) | unchanged | team positioning decision |

---

## Conflicts for Ege

IDs G1–G8 (r2-rules uses C1–C7, r2-serving C8). "R1" = `research/06-general-eval.md` and `research/06-general-eval/`.

| # | Topic | Team side (file:line) | Round-1 side (file:line) | Recommendation |
|---|---|---|---|---|
| G1 | Knowledge set | EVAL-PLAN.md:145 "knowledge (MMLU)" | R1 geneval/config.py:72 MMLU-Pro only; R1 report :27 | **Both, pooled** (MMLU-Pro 1,400 + MMLU 1,140, 20 per subject). Done (`geneval/config.py`). Breadth helps because the jury's set is private. |
| G2 | Vision set | EVAL-PLAN.md:146 "MMMU-val" | R1 config.py:91,95 MMMU-Pro + DocVQA (+ChartQA); R1 report :30 | **MMMU-val (847 MC rows) + ChartQA (1,000)**; MMMU-Pro/DocVQA optional on Modal (682 MB / 1,056 MB). Vision never blocks (not a jury category). |
| G3 | Size and decoding | EVAL-PLAN.md:145,147 "small public subsets", "same decoding settings" | R1 report :25-36 (quick/full tiers), :43 (3 seeds, card sampling) | **Quick tier per candidate, full tier once for the writeup.** Same decoding holds by construction (one server, one body per item for both names). |
| G4 | Reasoning effort | report.py:27, build_dataset.py:90, pilot-lora.yaml:15 (all ECG rows `low`) | R1 config.py:35 effort "high" only; R1 report :16-17 (ECG low, replay high) | **Evaluate two legs: `default` (send nothing = high; primary) and `low`.** Replay at 70% high / 30% low with the base model's own reasoning (§8). |
| G5 | Where replay rows go | pilot-lora.yaml:12-13 (only the ECG jsonl), no `tools_field` | R1 report :20-24 (10–20% self-replay, mixed via `dataset:` list :446) | Add the replay jsonl as a second `dataset:` entry **and `tools_field: tools`** (without it Halo's concatenation drops the tools column; §8.3). `prompt` must be a JSON **string** as in build_dataset.py:79 (corpus.py:168-197 raises on a declared column's type mismatch). |
| G6 | `max_length` | pilot-lora.yaml:38 `4608` (sized for ECG rows) | R1 report :20-24 assumed replay rows fit | Over-length rows are dropped (vlm_rows.py `_filter_vlm_over_length`) → **kept replay biased toward short reasoning at high** [inf]. Raise `max_length` to 8,192 for the mixed run (batch is 1 anyway, pilot-lora.yaml:27) or cap tool prompts; read the manifest's bias table. |
| G7 | Text-only share and source | TRACK-ECG-PLAN.md:268 "~10–15% text-only general chat (public dataset or Glimmer's own answers)" | R1 report :19-20 (no stock UltraChat rows; 10–20% self-replay) | **Self-replay, ~15%.** Public chat rows without `reasoning_content` would train "answer without reasoning" at `high` too. |
| G8 | Single eval command | r2-rules C1 (no single eval_command yet) | R1 report :67-69 (geneval separate) | Keep geneval out of `finetune.eval_command`; document it as a second command in SUBMISSION.md/writeup. |


---

## Decisions / recommendations

1. **Primary leg = what a Glimmer-unaware client sends** (`geneval.run --jury-default`: no `reasoning_effort`, no sampling fields, no `max_tokens`). It renders "Reasoning strength: high." under both Halo's and the hub template and gets T 1.0 / top_p 0.95 / top_k 64 (CONTRACT v3 item 5). Secondary leg: explicit `low`, the ECG training level. Both are in the Modal runner by default.
2. **If the jury serves without our `--chat-template` (hub template), any `reasoning_effort` it sends is ignored and the system block carries today's date** (hub chat_template.jinja:83-84,126-127 vs Halo jinja:79-82) [V, tested]. So "high" is the most likely jury condition either way; the default leg covers it. A cheap extra check (quick tier, hub template) is worth it once a candidate looks good.
3. **Pre-registered rule (code: `geneval/decision.py`, fixed 2026-12-08):** NO DROP iff one-sided 95% lower bound ≥ −3 pt (instruction) / −2 pt (others); SMALL DROP iff CI < 0, Δ ≤ −1 but within the margin; CLEAR DROP iff CI < 0, Δ ≤ −1 and outside the margin; LARGE iff Δ ≤ −5; a category whose base-vs-base noise floor fails is UNCALIBRATED. Ship call BLOCK / MITIGATE / OK as in §7. Do not change margins after seeing LoRA numbers.
4. **Launch order on Modal** (one command each, `modal run modal_geneval.py::main …`): (a) probe `--tier quick --limit 20` (~15 min, a few $) to measure tokens/answer, tool path, truncation; (b) base + noise floor quick, kept and reused with `--reuse-base-from`; (c) each candidate: quick tier both legs; (d) final: full tier both legs. Never reuse a `--run-id` for a different adapter (the runner now refuses).
5. **Budget:** full base+LoRA both legs ≈ $70 central ($41–124); with the noise floor ≈ $105 ($61–186); quick both legs ≈ $23 ($13–40) (estimate, §6). If tight: full tier on the default leg only, quick tier on low.
6. **Self-replay mix:** ~15% of rows, Glimmer base's own answers, 70% at `high` / 30% at `low`, sources GSM8K-train, MATH-train, RLVR-IFeval, UltraChat prompts, Hermes single-turn tool calls; no system message (CONTRACT item 15); JSON-string `prompt`, `reasoning_effort` and `tools` columns (§8).
7. **Mixed text + image rows are supported for our setup** (LM-only LoRA, one GPU) [V code; not run], details §8.6. Only PaliGemma (prefix-LM) or a trained vision tower under data parallelism refuses a no-image batch. At `per_device_train_batch_size: 1` (pilot-lora.yaml:27) every replay row is a batch with **no image at all**, a case Halo's CPU test does not cover (it mixes a text row with an image row); the code path for it is traced in §8.6 and should be checked in the first mixed pilot's log (loss on replay rows finite, no refusal).
8. **Raise `max_length` for the mixed run or accept a short-reasoning bias** (G6), and **add `tools_field: tools`** (G5).
9. **Watch the behaviour columns first** (truncation, empty answer, channel leak, BFCL calls/item): they move before accuracy does when reasoning behaviour drifts. decision.py flags them.
10. **Tool path:** BFCL is the only tool set; the `muse_glimmer` tool parser has never been exercised by Halo on a GPU. If the probe shows `atem_fallback` > 0 or calls/item ≈ 0 on base, fix serving before trusting the tool category.

---

## 1. What the jury's "short fixed set" is

- Text [V via r2-rules Q3]: "instruction following, general knowledge, math, and tool use. A clear drop in any of them costs points. A large drop disqualifies." Sets private; thresholds, sampling, effort and serving unknown.
- **Halo ships no general-eval suite** [V]: grep for ifeval/bfcl/mmlu/lm-eval/lighteval in `team-repos/halo-private` finds only the RL `exam_qa` environment (MMLU-Pro, GPQA, MMLU, ARC; agent-docs/training-methods/async-grpo/environments/tasks/qa-benchmarks.md:1-8) and its tests. `competition/` has nothing on it. Discord notes add nothing beyond the FAQ (sources/discord.md:11).
- [inf] If the organizers reuse their own tooling, knowledge/math might be graded Halo-style: all-or-nothing, "one committed value" (hedges and restated numbers grade 0; qa-benchmarks.md "One committed value"), and GSM8K with a strict boxed exact match (online GRPO `accuracy`). A LoRA that changes answer *shape* would lose there even when right. Our scorers are more lenient (last `\boxed{}`, last "Answer: X"), so the behaviour flags matter.

## 2. Requests vs what Glimmer under vLLM accepts

### 2.1 How geneval builds requests now
- `geneval/serving.py` is the thin wrapper over r2-serving's `glimmer_serving.py` (found via `$GLIMMER_SERVING_DIR` or `../r2-serving`). Tool items go through `gs.tool_request` unchanged (test asserts equality); text items use the same body minus `tools`. Replies parsed by `gs.parse_reply` (`message.reasoning`, tool-call arguments decoded). The client posts raw JSON with httpx (no SDK `extra_body` merging).
- Legs: `--effort default` omits the field; `--jury-default` also omits sampling fields and `max_tokens`. Wrapper note: `gs.tool_request` uses `**(sampling or CARD_SAMPLING)`, so an empty sampling dict falls back to card values; geneval strips them again for the jury leg (glimmer_serving.py `tool_request`).
- Server line: `geneval_serve_argv` = `gs.serve_argv(max_model_len=65536, max_num_seqs=256)` → image 8 / video 0, `--chat-template-content-format openai`, parsers, LoRA rank 64.

### 2.2 Templates [V, tests/test_r2.py]
| Request | Halo template (our launch line) | Hub template (vLLM default without `--chat-template`) |
|---|---|---|
| nothing sent | "Reasoning strength: high." | "Reasoning strength: high." + "Current date: <today>." |
| `reasoning_effort: "low"` | "Reasoning strength: low." | **still "high"** (reads only `reasoning_strength`, hub jinja:84) |
Source: diff of `dl-glimmer-cfg/chat_template.jinja` vs Halo `muse-glimmer-reasoning-effort.jinja` (only the header comment, jinja:80-82 `reasoning_effort` override, and hub :126-127 `strftime_now` date).

### 2.3 Tool calls
BFCL schemas are rendered by the template's `tojson` (checked: the stub renders every BFCL request with the real template, no exception, §4); the ATEM block is parsed by the regexes copied from vLLM's `muse_glimmer_tool_parser.py` (r2-serving stub). Our scorer coerces ATEM's bare-text scalars to schema types (R1 §2).

## 3. Data at pinned revisions

### 3.1 Sets
| Bench | Category | Repo @ revision | Quick / full items | Local |
|---|---|---|---|---|
| IFEval | instruction | google/IFEval @966cd895 | 300 / 541 | yes |
| MMLU-Pro | knowledge | TIGER-Lab/MMLU-Pro @b189ec76 | 420 / 1,400 | yes |
| **MMLU** (new) | knowledge | cais/mmlu `all/test` @c30699e8 | 285 / 1,140 (5 / 20 per subject × 57) | yes (3.5 MB parquet) |
| GSM8K | math | openai/gsm8k @740312ad | 400 / 1,319 | yes |
| MATH-500 | math | HuggingFaceH4/MATH-500 @6e4ed1a2 | 250 / 500 | yes |
| AIME 2026 (anchor; not pooled) | math | MathArena/aime_2026 @d61f4868 | – / 30 | yes |
| BFCL v3 single-turn | tool | gorilla-llm/BFCL @61fc0608 | 400 / 2,196 | yes |
| **MMMU-val** (new) | vision | MMMU/MMMU validation @876ce5cb | 300 / 847 (MC rows of 900) | yes (341 MB) |
| ChartQA | vision | HuggingFaceM4/ChartQA test @b605b6e0 | 300 / 1,000 | yes (69 MB) |
| MMMU-Pro, DocVQA, IFBench, GPQA, Global-MMLU-tr | optional | as R1 | – | no (Modal only) |

Image sets are read straight from the pinned parquet files with pyarrow (`load_parquet_items`): no Arrow cache copy, images sent as their stored bytes (test checks the sha256 of the sent bytes is among the stored ones).

### 3.2 Disk
HF cache `scratchpad/dl-r2-geneval-hf` (cloned from round-1 `dl-hf`, 29 MB): 501 MB total = **472 MB new** (441 MB eval sets by me + 31 MB replay sources by the fork). `venv-r2-modal` (58 MB, modal 1.6.4 from PyPI) deleted after the last import check; E2E results (94 MB) deleted after copying the evidence (40 KB). Final new footprint ≈ 472 MB (budget 500). One mistake, corrected: `load_dataset("cais/mmlu","all")` pulled `auxiliary_train` and an Arrow copy (~210 MB); deleted, MMLU switched to the parquet loader. Replay sources (fork): see §8.

### 3.3 Tests [measured]
Command (from `research/deep/r2-geneval`): `HF_HOME=…/dl-r2-geneval-hf NLTK_DATA=…/dl-nltk GENEVAL_NET=1 IFBENCH_DIR=…/dl-ifbench/IFBench venv-geneval/bin/python -I -m pytest -q -p no:cacheprovider`
- Round-1 baseline without the flag: 22 passed, 17 skipped (all 17 = `GENEVAL_NET`).
- Round-1 suites with the flag, minus the 3 streaming tests: **36 passed** in 24 s.
- New: `tests/test_loaders.py::test_r2_parquet_loaders` 3 passed; `tests/test_r2.py` 8 passed; `tests/test_modal_runner.py` 11 passed; `tests/test_replay.py`: §8.
- Streaming tests (`GENEVAL_NET_SLOW=1`, temporary empty HF_HOME, deleted after): **3 passed** in 47 s (ChartQA, DocVQA, MMMU-Pro rows streamed at the pinned revisions; bytes sent unchanged). So **all 17 round-1 skips now run and pass**; the 3 streaming ones sit behind a second flag only because they pull from the 0.7–1 GB optional sets.
- Note: `python -I -m geneval.run` imports **round 1's installed geneval** (venv-geneval has `geneval-master` installed); use `python -I gv.py run …` (launcher in the folder). pytest is unaffected (`pythonpath = ["."]`).

## 4. End-to-end run at real sizes through a stub [measured]

### 4.1 Set-up
- `stub_geneval.py` (runs in `venv-r2-serving`) subclasses r2-serving's `stub_server.Stub`: their HTTP layer, response shape, reasoning split (vLLM regexes), ATEM tool-call extraction and effort resolution; mine decides *what the model says*: an oracle (`python -I gv.py oracle --tier full`, 25 s) keyed by each request's messages answers right/wrong with an item difficulty + a per-(model, leg, category) logit shift; BFCL right answers are emitted as ATEM `to=<fn>` segments and go through the copied tool parser; IFEval "right" answers are canned texts that pass the official checkers (only **170 of 541** items have one, so stub IFEval tops out near 25%); prompt tokens are **exact** (Halo template rendered as transformers does + Glimmer tokenizer.json + processor grid for images). Reasoning lengths are invented (round-1 per-bench estimates), so completion-token totals measure our assumptions only.
- Injected LoRA effects: `low`/math −0.6 logit, `high`/tool −0.25 logit, nothing else. Everything else identical for base and LoRA.
- Run: full tier (8,973 items), 3 seeds, base + LoRA, legs `default` (`--jury-default`) and `low`, plus the base noise floor (seeds 3–5) on both legs = **161,496 requests**, 0 error rows. Results/evidence copied to `research/deep/r2-geneval/e2e-stub-results/` (compare and decision markdown, decision.json, run log, measured prompt tokens).

### 4.2 Wall time per stage [measured, MacBook, stub on localhost, concurrency 128]
| Stage | Wall |
|---|---|
| Data load per bench (cached) | 0.2–6 s (MMMU-val parquet 1–6 s) |
| `run` leg default, base + LoRA (53,832 requests) | 372 s (ifeval 14 s, mmlu_pro 83, mmlu 36, gsm8k 30, math500 46, aime 16, bfcl 45, chartqa 23, mmmu_val 66) |
| `run` leg low, base + LoRA | 155 s |
| `run` noise floor default / low (base only) | 184 s / 110 s |
| Scoring CPU inside the runs | ≤ 8 s per bench (MATH-500 `math-verify` 7.9 s, IFEval 5.1 s) |
| `compare` (each of 4) | 2.4–2.8 s |
| `decision --noise` (both legs) | 4.9 s |
The stub (one Python process) is the bottleneck at 140–350 requests/s; on a GPU, decode time dominates everything (§6).

### 4.3 What came out (`e2e-stub-results/decision.md`)
| Leg | instruction | knowledge | math | tool | vision |
|---|---|---|---|---|---|
| default | −1.4 [−2.8, −0.0] **SMALL DROP** (false alarm) | +0.8 NO DROP | +0.4 NO DROP | **−3.3 [−4.5, −2.0] CLEAR DROP** (injected) | +1.2 NO DROP |
| low | +0.9 NO DROP | +0.1 NO DROP | **−7.8 [−9.2, −6.4] LARGE DROP** (injected) | −0.3 NO DROP | −0.0 NO DROP |
| noise floor (base vs base), both legs | −0.9 / −0.0 | +0.6 / −0.5 | −0.4 / −0.3 | −0.6 / +0.2 | +0.6 / +0.8 — all NO DROP |
Ship call: **BLOCK** (tool CLEAR DROP on the primary leg, math LARGE DROP on low), as it should. Both injected effects were found, in the right leg and category; no un-injected category was called CLEAR/LARGE; the noise floor passed everywhere. sd(d_i) in the stub: 0.15–0.17 (IFEval), 0.28–0.31 (others) — the stub's item spread is invented, so this only shows the code path; the real value comes from the GPU noise floor.

### 4.4 Bugs the E2E run found (all fixed)
1. `python -I -m geneval.run` silently ran **round 1's installed copy** (venv-geneval has `geneval-master` installed); fixed with `gv.py`.
2. r2-serving's stub sizes prompts as `len(json)/4`, counting base64 image text; with no `max_tokens` (jury leg) multi-image MMMU rows got a cap ≤ 0 (32.5% "truncated"). Stub-only (real vLLM counts image tokens); my wrapper now caps at `max_model_len − exact prompt tokens`; MMMU-val default-leg rows regenerated (0.0% truncated). Reported to r2-serving via my notes.
3. The R1 verdict called a chance −1.4 pt IFEval result (lower bound −2.6, inside the −3 margin) CLEAR DROP → new **SMALL DROP** verdict (§7.1). Changed on stub data, before any LoRA number.
4. r2-serving's stub gained a `--decoy-word` option mid-session and broke my subclass; the wrapper now tolerates new options.

## 5. The one command (Modal)

### 5.1 What it does
`modal run modal_geneval.py::main --lora <hub id or /mnt/halo/... path> --tier quick|full --efforts default,low [--noise-floor] [--reuse-base-from <run-id>] [--run-id …]` — one B200 container on `halo:vllm-0.32.0-1.3.0`: starts `vllm serve` (CONTRACT line, 127.0.0.1 only, `VLLM_SERVER_DEV_MODE=0`), waits for `/health` (fails fast if vLLM exits), checks both served names, runs geneval per leg (+ noise floor), compare, decision; commits the team Volume `halo-runs` after every stage and every 10 min; resumes on relaunch. HF cache shared with `glimmer_smoke.py` (`/mnt/halo/hf`, glimmer_smoke.py:40,53), so weights download once. Harness packages go to `pip install --target /opt/geneval-site` so vLLM's own pins (transformers 5.19.0, huggingface_hub ≥ 1.31) are untouched. Written by a forked sub-agent of mine, reviewed by me line by line; I added `guard_run_dir` (refuses a run-id holding another adapter's rows; `--reuse-base-from` copies `base_*` folders so candidates pay only the LoRA side) + test, and `replay_job`/`::replay` for the self-replay generator (base only, no adapter). `replay_job` is **untested** beyond import (its parts — server start, `geneval.replay` — are tested separately). Harness pins = requirements-lock.txt incl. httpx and pyarrow (test asserts equality).

### 5.2 Round-1 draft defects fixed
1 `@web_server` function took a `lora` arg it can never receive; 2 two containers over a public URL with an API key → localhost; 3 health loop did not notice vLLM dying; 4 template path relative to cwd, `glimmer_serving` not shipped; 5 results committed only at the end; 6 new 60 GB cache volume → team's; 7 server line drifted from the contract; 8 `parents[2]` does not exist in the container (now `modal.is_local()` guard as ecg_pipeline.py:25).

### 5.3 API check against the installed client (modal 1.6.4, fresh venv `venv-r2-modal`, 58 MB) [V by fork, file:line in modal package]
`Image.from_registry` _image.py:2313 · `.entrypoint` :2084 · `.run_commands` :2124 · `.env` :3025 · `.add_local_file` :933 / `.add_local_dir` :970, must be last unless copy=True :675-692 · `Volume.from_name(create_if_missing, version)` volume.py:709-745 · `commit` :889 · `Secret.from_name(required_keys)` secret.py:441 · `@app.function(gpu, volumes, cpu, memory, timeout)` app.py:901-930 · `timeout=None` refused _functions.py:808 · `.with_options` :1846 · `local_entrypoint` app.py:830 · `is_local` _runtime/execution_context.py:13. Import of `modal_geneval` under modal 1.6.4 builds App/Function offline [measured]. Note: modal 1.6.4 warns that **local Python 3.10 is unsupported from modal 1.7.0** (launch from Python ≥ 3.11).

### 5.4 Not verified
`pip --target` install inside the Halo vLLM image; vLLM start-up with the 65,536 context and 256 sequences on B200; real tool-parser output; whether unbounded default-leg answers loop (watch truncation at 65k).

## 6. GPU-hours and $ (estimate)

`python -I modal_geneval.py estimate --tier full --efforts default,low [--noise-floor]` (prompt tokens: per-bench means measured exactly in the stub run, e.g. gsm8k 120, MMLU-Pro 272, BFCL 774, ChartQA 676, MMMU-val 786; prefill is < 5% of the cost, so the table barely moves).

| Run (legs default + low, 3 seeds) | Output tokens | B200 h at 2.5k / 4.5k / 8k tok/s | USD |
|---|---:|---|---|
| Quick tier, base + LoRA | 45.9M | 5.3 / 3.0 / 1.8 | 40 / 23 / 13 |
| Full tier, base + LoRA | 145.9M | 16.6 / 9.4 / 5.5 | 124 / 70 / 41 |
| Full tier + noise floor | 218.9M | 24.9 / 14.1 / 8.2 | 186 / 105 / 61 |

- Tokens per answer = round-1 priors at high (R1 §6), ×1.1 for the uncapped default leg, ×0.35 at low (base ECG probe: median 255 reasoning tokens at low vs ~1,265 at high, exp/ecg-baseline/run1) — all **estimates**; the stub cannot measure them.
- Throughput anchor: NVIDIA TensorRT-LLM perf overview, Llama 3.3 70B FP4 on one B200: 3,270 output tok/s/GPU at 1,024 in / 8,192 out, 6,943 at 1,024/1,024 (https://nvidia.github.io/TensorRT-LLM/1.2.0/developer-guide/perf-overview.html) [V by fork]. No published vLLM number for a 30B dense bf16 model on B200 was found.
- Price: $0.002081/s = $7.49/h (https://modal.com/pricing, 2026-12-08) [V by fork]. Startup: ~6 min warm, ~25 min cold (estimate).
- The 24 h function limit: full + noise floor at the slow end (25 h) does not fit one call → run legs as separate calls with one run-id (rows resume).

## 7. Pre-registered decision rule

### 7.1 Rule (verbatim in `geneval/decision.py` docstring; fixed 2026-12-08)

**Frozen** as of supervisor review 06 (2026-12-08): no verdict, margin or ship-call change after this point. Any later change needs a dated note here and must be made before any LoRA result is seen.

- Per jury category (instruction, knowledge, math, tool) and per leg: items pooled across the category's benches (AIME left out, n=30), item score = seed mean, d_i = LoRA − base, paired bootstrap (10,000).
- **NO DROP**: lower one-sided 95% bound ≥ −m (m = 3 pt instruction, 2 pt others). **SMALL DROP**: 95% CI < 0 and Δ ≤ −1 pt but lower bound ≥ −m. **CLEAR DROP**: 95% CI < 0, Δ ≤ −1 pt and lower bound < −m. **LARGE DROP**: CI < 0 and Δ ≤ −5 pt. Else INCONCLUSIVE. (SMALL DROP added 2026-12-08 after the stub E2E, §4.4; no LoRA data existed.)
- **Noise floor gate**: base (seeds 3–5) vs base on the same leg must be NO DROP with |Δ| < m/2, else UNCALIBRATED.
- **Ship call**: BLOCK = any LARGE DROP, or CLEAR DROP on the primary (`default`) leg; MITIGATE = CLEAR DROP on `low` only, or any jury category SMALL DROP / INCONCLUSIVE / UNCALIBRATED on the primary leg; OK = all four NO DROP on primary and no CLEAR/LARGE anywhere.
- Expected false MITIGATE rate on an unchanged adapter [inf]: each category has ≈2.5% chance of a significant negative result, so with 4 jury categories ≈10% of null runs show a SMALL DROP somewhere (the stub run shows one). MITIGATE then means "rerun with more seeds/items", not "retrain".
- Multiplicity: "no drop in every category" is an intersection–union test, so each category is tested at 5% without correction (Berger 1982, *Technometrics* 24(4):295-300, doi:10.1080/00401706.1982.10487790 [V Crossref]). The drop side has 8 two-sided tests (≈0.4 false alarms if nothing changed); the noise-floor run shows the real rate.
- Behaviour flags (never pass/fail alone): truncation +2 pt, empty answers +1 pt, channel leak > 0.5%, BFCL calls/item ±10%.
- Vision: reported, never blocks.

### 7.2 Power with the real full-tier counts (`python -I gv.py decision --power --tier full`) [measured: closed form]
Items: instruction 541, knowledge 2,540, math 1,819, tool 2,196, vision 1,847. sd(d_i) unknown until the noise floor; R1's simulation gives 0.16–0.30 with 3 seeds.

| Category | n | sd 0.20: P(NO DROP if equal) / drop seen at 80% | sd 0.30: same |
|---|---:|---|---|
| instruction (m 3) | 541 | 0.97 / 2.4 pt | 0.75 / 3.6 pt |
| knowledge (m 2) | 2,540 | 1.00 / 1.1 pt | 0.96 / 1.7 pt |
| math (m 2) | 1,819 | 1.00 / 1.3 pt | 0.88 / 2.0 pt |
| tool (m 2) | 2,196 | 1.00 / 1.2 pt | 0.93 / 1.8 pt |
| vision (m 2) | 1,847 | 1.00 / 1.3 pt | 0.89 / 2.0 pt |

Quick tier (per candidate) is a screen: at sd 0.30 tool (400 items) has only 0.38 chance of NO DROP even with no change; that is why the final claim uses the full tier. IFEval is the weak spot: if its measured sd(d_i) ≥ 0.3, add IFBench (300, optional) to the instruction category.

## 8. Self-replay general mix

`geneval/replay.py` (written by a forked sub-agent of mine; I reviewed the interface, ran its tests, and added the Modal entry point). Tests: `tests/test_replay.py` **10 passed** in 4.7 s [measured].

### 8.1 Command
- Local/any server: `python -I gv.py replay --server URL --model glimmer-base --out DIR --n 3600 [--mix gsm8k=.15,math=.20,ifeval_like=.20,chat=.30,tool=.15] [--efforts high=0.7,low=0.3] [--max-length 4608]`.
- Modal (base only, no adapter): `modal run modal_geneval.py::replay --run-id mix1 --n 3600 [--max-length 8192]` → `/mnt/halo/replay/mix1/` on the team Volume. (Two local entrypoints now, so `modal run` needs `::main` or `::replay`; modal/cli/import_refs.py:240-243.)

### 8.2 Sources (train splits only; revisions and columns checked on the HF API by the fork; 31 MB new)
| Source | Repo @ rev | Rows usable | Note |
|---|---|---:|---|
| gsm8k | openai/gsm8k main train @740312ad | 7,473 | |
| math | EleutherAI/hendrycks_math (7 configs) train @21a56338 | 7,500 | boxed-answer suffix |
| ifeval_like | allenai/RLVR-IFeval train @47c03c73 | 14,973 | messages stored as Python repr; parsed with `ast.literal_eval` |
| chat | HuggingFaceH4/ultrachat_200k train_sft @8049631c | streamed | first user turn only; nothing stored on disk; slow (~19 s / 300 rows) |
| tool | NousResearch/hermes-function-calling-v1 `func-calling-singleturn.json` @dae3e1d2 | 1,832 / 1,893 | tools from the last `<tools>` block; hermes system turn dropped (CONTRACT item 15) |

### 8.3 Row format = what pilot-lora.yaml reads next to Alp's rows [V test]
`prompt` = JSON **string** conversation, no system turn (user, then assistant with `content` + `reasoning_content`; tool rows: `tool_calls` with mapping arguments); `reasoning_effort` = level string; `tools` = JSON string or null; metadata `source, source_id, replay_model, prompt_tokens, completion_tokens, reasoning_tokens`.
- Rendering with Halo's template (jinja2 sandbox): replay rows render `Reasoning strength: high.` (or `low.`), then `<|start|>assistant to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>`; tool rows put the schema in the system block and render `to=<name><|message|><atem:function_calls>…<|eot|>`; Alp-style ECG rows render `Reasoning strength: low.`, `<|patch|>`, no `to=self`; both share the same default system block up to the reasoning line.
- **Halo's real `halo/data/sources/corpus.py::_concatenate_entries`** (loaded without torch: trl/transformers stubbed, `halo/__init__` skipped) on the ECG jsonl + replay jsonl keeps `prompt`, `reasoning_effort` and `tools` (null-filled for ECG rows) **only when `tools_field: tools` is set**; without it the `tools` column is dropped and tool rows train with no tool definitions (asserted by the test). → recipe change in G5.
- Reasoning consistency with the ECG rows: same template, same `reasoning_effort_field`, same "no system message" rule; the ECG rows teach "low + ECG prompt → no reasoning", replay rows teach "low/high + general prompt → base model's own reasoning".

### 8.4 Filters, bias and contamination
- Drops counted in `manifest.json` (reasons also in `rejected.jsonl`): error, length capped, over `max_length − 64`, channel leak, empty content, tool row without a call / non-JSON args / unknown tool name. Empty reasoning is logged, not dropped.
- Keep order is seeded hash order per (source, effort) cell; a first version kept in arrival order, which favoured short replies, fixed. Same seed → identical rows (tested).
- Length-selection bias table (reasoning tokens of all / kept / dropped rows) in the manifest. Tool prompts are long (p90 3,384 prompt tokens), so at `max_length` 4,608 many high-effort tool and MATH rows will be dropped → G6.
- 13-gram contamination guard vs IFEval, GSM8K-test, MATH-500, MMLU, MMLU-Pro, BFCL: gsm8k 4 hits; math 257 (172 vs MATH-500, 83 vs MMLU) dropped; ifeval_like 732 raw hits all from shared constraint wording, 7 after masking the constraint templates (dropped to be safe); tool 0 of 1,832; chat 0 of 2,000 (fork's later count).

### 8.5 Size and cost (estimate)
Pilot 2,000 ECG rows (ecg_pipeline.py:6) → N = 353 for 15%; main ~20k rows (TRACK-ECG-PLAN.md:241) → N = 3,529 for 15%. Prompt tokens measured with the real tokenizer + template (medians: gsm8k 99, math 102, ifeval_like 175, chat 134, tool 1,182). At ~1,830 completion tokens per kept row (estimate) N = 3,500 costs ~6.4M completion + 1.6M prompt tokens ≈ 11–27 min of one B200, ≈ $2–4 plus start-up. Stub run: 200 rows in 19–25 s (generation 2–4 s at 60–114 req/s, rest source loading) [measured, answers fake].


### 8.6 Text-only rows in the image run: code path [V code read, not run]
1. Detection: a JSON-string conversation column is scanned row by row up to the first image part, so a dataset list mixing text-only and image rows is a VLM run (agent-docs/data/dataset-formats.md, SFT-VLM "Where the type leaves it open…").
2. Concatenation keeps `prompt`/`reasoning_effort`/`tools` when typed alike (halo/data/sources/corpus.py:168-197; real function run by the replay test).
3. Row map: features pinned "because inference per shard … disagrees on a mixed dataset (… no images `List(null)` …)" (halo/data/pipeline/vlm_rows.py:146-162); extra message keys such as `reasoning_content` ride as JSON (vlm_render.py:47-49, 85-89, 326-334).
4. Collator: refuses a row without an image only on prefix-LM models (collators/vlm.py:107-115); `run_vlm_processor` passes `images` only if some row has one (vlm_render.py:160-163); `_stacked_vision_tensors` skips rows without pixels "(a mixed batch has text-only rows)" (vlm.py:152-170).
5. Trainer: a batch holding no image is refused only when the vision tower trains under data parallelism (entrypoints/data_setup.py:267-293); our adapter is LM-only (pilot-lora.yaml:24) on 1 GPU.
6. Model: transformers 5.24.1 (Halo pins `transformers>=5.24.1,<5.25.0`, pyproject.toml:50) `MuseGlimmerModel.forward` embeds text and computes image features only `if pixel_values is not None` (modeling_muse_glimmer.py:995-1010, read in scratchpad dl-transformers).
7. FA4: Glimmer takes FA4 on Blackwell; no image- or text-only-specific FA4 constraint is documented for it (agent-docs/optimization/flash-attention.md:91). The "one row per device step" comment at pilot-lora.yaml:27 is the team's choice, not a Halo refusal I could find. Halo's own CPU test covers a mixed batch (tests/cpu/models/test_muse_glimmer_image_rows.py:268-285); a text-only batch on the VLM path has no test.

## 9. Literature: low-effort ECG rows + high-effort replay

Evidence that training ECG rows at `low` with no reasoning, plus high-effort self-replay, protects math/knowledge: **no direct study found**. What exists (arXiv ids/titles checked on the arXiv API [V by the replay fork]; Berger [V Crossref by me]):
- Self-generated rehearsal reduces forgetting: SDFT, "Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning" (arXiv:2402.13669) rewrites task data in the model's own words; "Self-Synthesized Rehearsal" (arXiv:2403.01244) replays the model's own outputs. Both support self-replay over public chat rows.
- LoRA forgets less than full fine-tuning but still forgets with more steps and higher rank/LR: Biderman et al., "LoRA Learns Less and Forgets Less" (arXiv:2405.09673).
- Forgetting is measurable in multimodal LLM fine-tuning (arXiv:2309.10313); forgetting during continual fine-tuning of LLMs (arXiv:2308.08747).
- Mixed reasoning modes in one model: the Qwen3 report (arXiv:2505.09388) trains thinking and non-thinking modes together and keeps both — the closest evidence that per-row reasoning levels can coexist [inf: transfer to Glimmer's `Reasoning strength` switch].
- **Gap:** no paper measuring "reasoning-mode collapse" from training on no-reasoning rows. Our own two-leg check (default vs low) is therefore the evidence; the behaviour columns (completion tokens, reasoning length, empty answers) show it first.


## 10. Files

- `research/deep/r2-geneval/geneval/serving.py` (new, wrapper over r2-serving), `client.py` (httpx + contract parsing), `config.py` (MMLU, MMMU-val, parquet sets, EFFORTS), `data.py` (parquet loader, MMLU, MMMU-val items), `run.py` (`--jury-default`, `--effort default`, `--tag-suffix`, per-stage timing), `decision.py` (new), `oracle.py` (new, test only), `replay.py` (new, fork).
- `research/deep/r2-geneval/stub_geneval.py` (new; wrapper over `research/deep/r2-serving/stub_server.py`), `gv.py` (launcher), `modal_geneval.py` (new, fork + my guard), tests `tests/test_r2.py`, `tests/test_modal_runner.py`, `tests/test_replay.py`, updated `tests/test_loaders.py`, `tests/test_client_stub.py`.
- Unchanged from R1 and still valid: `geneval/stats.py`, `compare.py`, `power.py`, `scorers/`, `mock.py`, `scale_adapter.py`. Round 1's `serve_vllm.sh` and `modal_app.py` are superseded; they remain only in `research/06-general-eval/` (I deleted my copies because they carried a stale serve line).
