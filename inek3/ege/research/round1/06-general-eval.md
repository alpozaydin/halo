# 06 · General-capability check: base Glimmer vs our ECG LoRA

Written 2026-12-08 for Ege (inek[3]). Harness: `research/06-general-eval/` (package `geneval`). Throughout, **[inf]** marks my own inference, **measured** marks something I ran, and **estimate** marks a number I did not measure.

---

## Decisions / recommendations

1. **Plan for the check the jury actually runs.** It is a "short fixed set" covering four categories: instruction following, general knowledge, math and tool use. It is scored per category: "A clear drop in **any** of them costs points. A large drop disqualifies." (Post-training page, step 4.)
   - Vision is not on that list. We still measure vision, because our LoRA trains on images.
   - Our verdicts are therefore per category, never pooled across categories.
2. **The biggest risk is behaviour drift, not lost knowledge [inf]. Fix it in the training data before v1 (Wed).**
   - Halo's Glimmer template writes a `to=self` reasoning segment only from `reasoning_content`, and it states "Reasoning strength: high" by default.
   - ECG rows that answer directly, with no reasoning, can teach the model to skip reasoning at "high". That would show up as a drop in math and knowledge.
   - **Fix:**
     - give ECG rows `reasoning_effort: low` via `reasoning_effort_field`;
     - make every general replay row carry `reasoning_content` at `high`.
   - **Consequence:** if ECG rows train at `low`, the ECG eval command, the fresh-item eval and the demo must also send `reasoning_effort: low`, and the writeup must say so.
   - **Do not use the stock UltraChat rows as the general mix.** They contain no reasoning.
3. **The general mix should be Glimmer's own answers (self-replay), 10–20% of rows** (the plan says 10–15%).
   - Use prompts from *train* splits only: GSM8K/MATH train, IF-style prompts, and single-turn tool-call prompts with tools.
   - Generate the answers with base Glimmer on the same vLLM server.
   - List the generator in `generated_with`.
   - Cost: about 8M tokens, roughly $3 (estimate).
4. **Benchmarks, at pinned revisions** (§2). They are grouped into what the harness actually computes verdicts on, plus anchors and optional sets:
   - Instruction following: IFEval (541).
   - Knowledge: MMLU-Pro (1,400, stratified over 14 categories).
   - Math: GSM8K (1,319) and MATH-500 (500).
   - Tool use: BFCL v3 single-turn AST (2,196; 3 rows that no answer can pass are dropped).
   - Vision (our own guard): MMMU-Pro (800), ChartQA (1,000) and DocVQA (1,000).
   - Anchors, which check that our serving reproduces Glimmer's model card:
     - AIME 2026 (30): runs in the full tier, but at 30 items it is left out of the math verdict;
     - IFBench (300): optional, needs spaCy;
     - GPQA-Diamond (198): optional, gated;
     - MMMU-Pro (also counted in vision above).
   - Optional Turkish set: Global-MMLU `tr` (500).
5. **Serve base and LoRA from one vLLM server.** Use exactly the flags in `serve_vllm.sh`:
   - `--revision 1297fd7…`;
   - `--enable-lora --max-lora-rank 64` (the default of 16 refuses our r=64 adapter);
   - Halo's `muse-glimmer-reasoning-effort.jinja` template;
   - `--reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer`.

   Sampling follows the model card: T = 1.0, top_p 0.95, top_k 64, reasoning "high", 3 seeds, and a fixed per-(item, seed) request seed. `reasoning_effort`, `top_k`, `min_p` and `repetition_penalty` are sent the way Halo's own vLLM requests send them.
6. **Pre-registered rule, fixed today before any LoRA number exists:**
   - **NO DROP** in a category means the one-sided 95% lower bound of (LoRA − base) is ≥ −2.0 pt. Instruction following uses −3.0 pt, because IFEval is the smallest set.
   - **CLEAR DROP** means the 95% CI lies wholly below 0 and Δ ≤ −1 pt. **LARGE DROP** means Δ ≤ −5 pt.
   - Each item is averaged over its seeds first, then a paired bootstrap runs over items.
7. **Run a base-vs-base noise-floor pass first** (base seeds 0–2 vs base seeds 3–5, quick tier).
   - It measures the per-item spread that sets how many items we need. The simulation in §3 shows that the answer moves 3–4× with how consistent Glimmer is.
   - `geneval.compare` prints "items for 80% power at 2/3 pt" from the measured spread.
8. **Freeze the base results once and reuse them for every candidate.**
   - Each later candidate costs only the LoRA side of the quick tier: about 16M output tokens, about 45 min and $5 on one B200 (estimate).
   - The final full base+LoRA comparison is about 96M tokens, 2.7–6.7 h and $20–50 (estimate; central $33).
   - **The plan's "~1 h, ~$10" for this check looks too low by about 3–5×.** This rests on estimated tokens per answer; the 20-item probe settles it before money is spent.
9. **If a drop appears, try the cheap fixes first, in this order** (§7):
   1. Adapter scaling (`geneval.scale_adapter`, s ∈ {0.5, 0.75}). This needs no retraining.
   2. The data fix from point 2, or more replay.
   3. Lower LR, fewer steps or a lower rank.
   4. KL-regularised methods last.
10. **Plan B warning, which also affects Alp's ECG eval.**
    - An `all-linear` adapter adapts the vision tower.
    - vLLM applies tower adapters only with the experimental `--enable-tower-connector-lora`. Without it, the base tower runs **silently** (`human-docs/checkpoints.md:177-184`).
    - Either pass the flag or merge the adapter and serve the merged model. Otherwise every eval of plan B measures the wrong model.
11. **Probe the tool path before trusting BFCL.**
    - Halo's doc says "no rollout made a tool call" through the `muse_glimmer` parser, and Discord reports tool-call issues on Glimmer.
    - Run 20 items per benchmark first (`--limit 20`). Then check the "ATEM fallback", "channel leak" and "empty answer" columns in the compare output.
12. **Keep `geneval` separate from `finetune.eval_command`.**
    - The 2 h per-seed limit belongs to our ECG eval command.
    - `geneval` is our own evidence for the writeup. List it in SUBMISSION.md as a second, documented command.

---

## 1. What is known about the jury's general check

### What the sources say

| Fact | Source |
|---|---|
| "General check. We run a short fixed set on the base model and yours: instruction following, general knowledge, math, and tool use. A clear drop in any of them costs points. A large drop disqualifies." | Notion Post-training page, "What we do with your submission", step 4 (fetched 8 Dec through the public notion.site page API) |
| "What if my fine-tune gets worse at general tasks? It loses points. A good post-train leaves general capabilities alone or improves them. … the exact sets stay private." | Discord FAQ (Notion, updated Dec 5), "Post-training evaluation" |
| "My model is a classifier that only outputs labels … Case by case. Say in your writeup that the model is single-purpose." | Discord FAQ |
| "Can I start from a quantized model? Yes. The general check then compares against the quantized model you started from." | Discord FAQ, "Tracks and models" |
| "would receive way less points" (on general degradation) | apsys, #support, Dec 3 01:21 (`sources/discord.md:11`) |
| Eval time limit: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." | Discord FAQ |
| "We run your launch line and your eval command as written, so you define the URL form, any API key and the chat template yourself. Loading a LoRA by its Hub ID is fine." | Discord FAQ |
| "Stay on the 1.3.0 vLLM image … The one exception is the eval: it can serve from an upstream vLLM image pinned by digest." | Discord FAQ |
| Our own eval is rerun "with the same sampling settings and 3 seeds". | Post-training page, step 1 |

### What this means for us

- **Unknown:**
  - the sets themselves;
  - their size;
  - the reasoning strength and sampling the jury uses;
  - their numeric thresholds;
  - whether the jury serves our model through our launch line or through their own [inf].
- **Our base is BF16 Glimmer** at the pinned revision. We do not quantize, so the quantized-base rule does not apply.
- **The "single-purpose" escape does not fit us.** Our usefulness pitch is "still a full general and agentic assistant" (`ANALYSIS-2026-12-07.md` §4, correction 1). We should not claim it. [inf]
- **The jury's 2 h limit applies to our ECG `eval_command`.** It does not apply to the jury's general check or to our `geneval`. `geneval` can therefore be larger than 2 h, but it costs our credits (§6).
- **The template and parsers decide what the jury sees [inf].** If the jury uses our launch line, both models are served with our template. A LoRA that changes the shape of the answer then shows up as a drop in their instruction-following and tool sets, whatever it knows. Examples of such shape changes:
  - no reasoning;
  - ECG-style terse lines;
  - a leaked `to=self`.

  So we measure behaviour (answer length, truncation, empty answers, parse failures, tool-call path) alongside accuracy.

---

## 2. Benchmarks

Everything is loaded by Hub id at a pinned commit and never vendored into the fork. Several licences (GPL-3.0, CC-BY-NC-SA, gated CC-BY) do not fit an Apache-2.0 repo.

Subsets are chosen deterministically from `sha256("<bench>|<id>")`:
- they are the same for every model and seed;
- the quick subset is contained in the full one;
- MMLU-Pro is split equally across its 14 categories;
- BFCL uses fixed counts per category.

| Bench | Category | HF id @ revision | Licence | Quick / full items | Scoring | Glimmer card (High reasoning) |
|---|---|---|---|---|---|---|
| IFEval | instruction | `google/IFEval` @966cd895 | Apache-2.0 | 300 / 541 | Official Google checkers (vendored from lm-eval 0.4.9). Headline: prompt-level strict; loose and instruction-level are logged too | not on card |
| IFBench (optional) | instruction | `allenai/IFBench_test` @ed7c1245 | no licence on the HF card; code Apache-2.0 | – / 300 | AllenAI's own checkers from github.com/allenai/IFBench @36e538d6 (`$IFBENCH_DIR`, needs spaCy) | **77.0** |
| MMLU-Pro | knowledge | `TIGER-Lab/MMLU-Pro` @b189ec76 | MIT | 420 / 1,400 (30 / 100 per category) | 10-option MCQ; letter from the last "Answer: X" (fallbacks: `\boxed{X}`, "answer is (X)") | not on card |
| GPQA-Diamond (optional) | knowledge | `Idavidrein/gpqa` gpqa_diamond @83022cef | CC-BY-4.0, gated | – / 198 | 4-option MCQ, options shuffled once per item | **83.5** ("AA" harness) |
| GSM8K | math | `openai/gsm8k` main @740312ad | MIT | 400 / 1,319 | Last `\boxed{}` as a number (fallback: the last number) | not on card |
| MATH-500 | math | `HuggingFaceH4/MATH-500` @6e4ed1a2 | no licence on the HF card (MATH: MIT) | 250 / 500 | `math-verify` 0.9.0 equivalence; LaTeX-normalised string match as fallback | not on card |
| AIME 2026 (anchor) | math | `MathArena/aime_2026` @d61f4868 | CC-BY-NC-SA-4.0 (eval use only) | – / 30 | Integer match | **94.7** |
| BFCL v3 single-turn | tool | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @61fc0608 | Apache-2.0 | 400 (50 × 8 categories) / 2,196 | Simplified AST match (below) | not on card (the card has τ3-Banking 23.5 and MCP Atlas 75.5, both multi-turn agentic) |
| MMMU-Pro standard (10 options) | vision | `MMMU/MMMU_Pro` @0d7426df | Apache-2.0 | 300 / 800 | 10-option MCQ, all images before the text | **74** (the card does not say which setting) |
| ChartQA | vision | `HuggingFaceM4/ChartQA` @b605b6e0 | GPL-3.0 | 300 / 1,000 | Relaxed accuracy (5% numeric tolerance) | not on card (the card has CharXiv-R 78.8) |
| DocVQA (val) | vision | `lmms-lab-encoder/DocVQA` DocVQA @539088ef (`lmms-lab/DocVQA` redirects here) | Apache-2.0 on the HF card; DocVQA research terms | 300 / 1,000 | ANLS (τ = 0.5) | not on card (the card has OmniDocBench 75.8) |
| Global-MMLU `tr` (optional) | multilingual | `CohereLabs/Global-MMLU` tr @0e619dbe | Apache-2.0 | – / 500 | 4-option MCQ, Turkish prompt, "Cevap: X" | not on card |

### Why these benchmarks

- **IFEval** is deterministic, and the official checker exists. IFBench is the card's own instruction-following number, so it is our anchor.
- **MMLU-Pro** is large, cheap per item and stratified. GPQA-Diamond is only 198 items and gated, so it is an optional anchor.
- **GSM8K** is near the ceiling for this model, but it is very cheap and sensitive to format drift. MATH-500 carries the reasoning load. AIME is an anchor only: at 30 items its standard error is about 4 pt (estimate).
- **BFCL single-turn** scores without an executor or a user simulator, so it is deterministic and cheap.
  - τ-bench / τ3 needs an LLM user simulator and an environment. That costs more and is noisy, so we skip it.
  - The **irrelevance** categories catch a LoRA that starts calling tools when it should not.
- **Vision:** MMMU-Pro is the card's anchor. ChartQA and DocVQA test reading numbers and text from images, which is the skill our ECG LoRA pushes on.

### BFCL scorer

- **What it checks:**
  - function name;
  - required parameters present;
  - no extra parameters;
  - each value among BFCL's possible answers (strings normalised the way BFCL does);
  - parallel calls matched in any order;
  - irrelevance means no call at all.
- **Where it differs from the official checker** (identical for both models, so the difference cancels in Δ):
  - arguments are coerced to the schema type first, because ATEM writes scalars as bare text;
  - if the vLLM tool parser returns nothing, a raw `<atem:function_calls>` block in the content is parsed (logged as `atem_fallback`).
- **Rules checked against BFCL's own code** (gorilla @6ea57973: `bfcl_eval/eval_checker/ast_eval/ast_checker.py` and `constants/type_mappings.py`, fetched 8 Dec):
  - the required, unexpected and optional rules;
  - string standardisation (spaces and `,./-_*^` removed, lower case, `'`→`"`);
  - int accepted for float;
  - the type mapping.
- **Three ground-truth rows no answer can pass** under those rules are left out at load: a schema-required parameter whose only possible values are `[]` or `""` (e.g. `live_simple_112-68-0`). That is why the full subset is 2,196.
- **Self-check (measured):** answers built from the ground truth score **2,196 / 2,196** on the full subset.
  - The first run of this check found one scorer gap (`[]` possible values) and two gaps in the mock generator (nested option lists).

---

## 3. How many items: sample-size math

### Design and formula

- **Design:** the same items for both models, each answered under 3 seeds. The per-item score is the seed mean. d_i = LoRA_i − base_i.
- **Formula:** for a one-sided 5% test at margin m with 80% power,
  n ≈ ((1.645 + 0.842) · sd(d_i) / m)²
  The whole question is sd(d_i), which depends on:
  - accuracy p;
  - how consistent Glimmer is per item across samples (κ: small means items are always right or always wrong);
  - how much the LoRA churns items both ways (τ).

### Simulation

`python -m geneval.power` (**measured** simulation, 400–600 reps per cell, τ = 0.3 logit):

| Base accuracy | Consistency κ | Seeds | sd(d_i) | n for 80% "NO DROP" at 2 pt | n at 3 pt |
|---|---|---|---|---|---|
| 0.8 | 0.3 (very consistent) | 1 | 0.27 | 1,142 | 508 |
| 0.8 | 0.3 | **3** | 0.16 | **389** | 173 |
| 0.8 | 1 | 3 | 0.23 | 845 | 376 |
| 0.8 | 4 (noisy) | 3 | 0.30 | 1,344 | 598 |
| 0.9 | 1 | 3 | 0.17–0.18 | 467–471 | 210 |
| 0.9 | 4 | 3 | 0.22 | 751–755 | 336 |
| 0.6 | 1 | 3 | 0.29 | 1,266–1,270 | 565 |

Power to **detect** a true 3 pt drop with 3 seeds:
- 300 items: 0.30–0.81, depending on κ and p;
- 800 items: 0.62–1.00.

### Conclusions

- **3 seeds roughly halve to third the items needed,** compared with 1 seed (sd 0.40 → 0.23 at p = 0.8, κ = 1).
- **The full-tier sizes clear the 2 pt bar** unless Glimmer is very noisy (κ ≈ 4 at p ≈ 0.8):
  - knowledge: 1,400 items;
  - math: 1,819 items pooled, AIME excluded;
  - tool: 2,196 items;
  - vision: 2,800 items.
- **Instruction following** (541 items) supports 3 pt reliably and 2 pt only if Glimmer is consistent. Hence its 3 pt margin.
- **The quick tier** (250–420 items per set) is for screening at about 3 pt. It is not the final claim.
- **A −1.5 pt bound** (the example in the brief) would need about 1.8× the items of a 2 pt bound, i.e. 700–2,400 per category. That is only reachable with the full tier, and only if sd(d_i) is low. The noise-floor run (recommendation 7) tells us which.
- **Do not pool across categories.** The jury reads each category separately. Within a category the delta is item-weighted. Sets under 100 items (AIME) are reported separately.

---

## 4. Harness design

### Choice

**A thin custom client** (`geneval`, about 2,000 lines of Python plus the vendored IFEval checkers).

| Option | Verdict |
|---|---|
| lm-evaluation-harness | Has IFEval, GSM8K and MMLU-Pro. We **vendor its IFEval checkers only** (Apache-2.0 files from google-research). Its handling of a separate reasoning channel, of `tool_calls` and of BFCL, and the depth of its vision support, were **not verified**; we did not need them [inf]. |
| lighteval | Not inspected. Assumed to have similar gaps for tools and the reasoning channel [inf]. |
| Halo's own eval tooling (`halo/entrypoints/generic_env_eval.py`, `eval_contract.py`, `halo/environments/tasks/qa.py`) | Built for environment rollouts against a training YAML. Halo's Glimmer doc reports that the exam-QA grader scored **all 48 Glimmer answers 0**, cause unknown (`agent-docs/models/muse-glimmer.md:46`). Not trusted for this. |
| Custom vLLM OpenAI client | Full control over the template kwargs, reasoning channel, tool calls, seeds and logging. Chosen. |

### Glimmer specifics

**Chat template.** Halo's `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`, the recipe's template (`muse-glimmer.md:32`).
- It reads `reasoning_effort`, then `reasoning_strength`, and defaults to `high` (`.jinja:79-83`).
- We send `reasoning_effort: "high"` as a top-level request field, as Halo's own vLLM requests do (`halo/environments/rollouts/engine_wire.py:236-249`).
- Halo also states `top_k`, `min_p` and `repetition_penalty` on every request, because vLLM otherwise fills them from the model's `generation_config.json` (`engine_wire.py:200-210`; `agent-docs/infrastructure/rollout-servers.md:39-42`). We do the same, with min_p 0 and repetition_penalty 1.
- vLLM returns the reasoning as `message.reasoning`; SGLang uses `reasoning_content` (`halo/inference/response.py:54`). We read both.
- vLLM renders both served names with the same `--chat-template` file and never reads a template stored beside an adapter (`human-docs/checkpoints.md:165-169`).

**Reasoning channel.** Without `--reasoning-parser muse_glimmer`, "the `to=self` header lands in the content and short turns end before an answer" (`muse-glimmer.md:43`).
- We score `content` only.
- We log reasoning length and flag any `<|start|>`, `to=self` or `<|eom|>` in the content as a leak.

**Tool calls.**
- Pass `--enable-auto-tool-choice --tool-call-parser muse_glimmer`. The parser is unvalidated in Halo: "no rollout made a tool call" (`muse-glimmer.md:43`).
- BFCL names containing `.` are renamed with `_`, because the template splits names on `.` into namespaces. We map them back for scoring.
- BFCL types are mapped to JSON Schema (dict→object, float→number, tuple→array, any→string), as in BFCL's `GORILLA_TO_OPENAPI` (verified).

**Sampling.**
- Recommended preset (model card): T = 1.0, top_p 0.95, top_k 64.
- A `greedy` preset exists for debugging.
- Per request: `seed = H(bench, item, seed index)`, identical for base and LoRA.
- vLLM batching is not bit-deterministic even with seeds. That is one reason for 3 seeds and paired items.

**Max tokens per benchmark:**

| Benchmarks | max_tokens |
|---|---:|
| GSM8K, BFCL, ChartQA, DocVQA | 8k |
| IFEval, MMLU-Pro, MMMU-Pro | 16k |
| MATH-500 | 24k |
| GPQA | 32k |
| AIME | 48k |

- The server runs at `--max-model-len 65536`.
- `finish_reason=length` is logged as `truncated`. A LoRA that lengthens reasoning shows up there first.

**Serving base and LoRA together** (`serve_vllm.sh`, `modal_app.py`):
- One server: `--served-model-name glimmer-base`, `--lora-modules ecg-lora=<hub id or dir>`.
- `--max-lora-rank 64` (only 1, 8, 16, 32, 64, 128, 256, 320 or 512 are accepted; default 16) (`agent-docs/reference/checkpoints.md:359-362`).
- `--max-loras` is a real vLLM flag (`agent-docs/infrastructure/rollout-servers.md:319`). The JSON form of `--limit-mm-per-prompt` appears in `agent-docs/models/glm5-next.md:68`.
- `--revision 1297fd7dfeac4598948a5d15886968435c81c2b7`. vLLM otherwise loads the Hub default and ignores the adapter's recorded revision (`human-docs/checkpoints.md:162-164`).
- `--limit-mm-per-prompt '{"image": 8}'`, since MMMU-Pro has up to 7 images.
- `VLLM_SERVER_DEV_MODE=0`.
- Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`human-docs/modal.md:318-341`).
- With `--model base,lora` the harness interleaves both models' requests on the same server.

### Layout and commands

```
research/06-general-eval/
  geneval/config.py         benchmark registry: ids, pinned revisions, sizes, max tokens, scorer, licence
  geneval/data.py           loaders (HF rows -> Item), prompts, deterministic subsets, BFCL loader
  geneval/client.py         async OpenAI client for vLLM; request seeds; reasoning/tool parsing
  geneval/scorers/          ifeval.py (IFEval + IFBench), basic.py (MCQ, math, ChartQA, ANLS), bfcl.py, extract.py
  geneval/vendor/ifeval/    Google's IFEval checkers (Apache-2.0), from lm-eval 0.4.9
  geneval/stats.py          seed-averaged paired bootstrap, sign-flip test, McNemar, verdicts, margins
  geneval/power.py          sample-size simulation
  geneval/run.py            python -m geneval.run --model base|lora --seeds 3
  geneval/compare.py        python -m geneval.compare --a base --b lora
  geneval/cost.py           project time and cost from a probe run
  geneval/scale_adapter.py  WiSE-style adapter scaling
  geneval/mock.py           gold-derived answers for tests without a GPU
  serve_vllm.sh, modal_app.py (draft, not run), pyproject.toml, requirements-lock.txt, tests/
```

```bash
pip install -e research/06-general-eval            # Python >= 3.10
LORA=<hf-user>/<adapter> HALO_DIR=$PWD bash research/06-general-eval/serve_vllm.sh   # in Halo's vLLM image
python -m geneval.run --model base,lora --seeds 1 --limit 20 --out results_probe     # probe: tokens, tool path
python -m geneval.cost --probe results_probe --tier full --seeds 3 --models 2
python -m geneval.run --model base --seeds 3 --tier quick                            # freeze base
python -m geneval.run --model base --seeds 3 --seed-offset 3 --tag base_s3           # noise floor
python -m geneval.compare --a base --b base_s3
python -m geneval.run --model lora --seeds 3 --tier quick                            # each candidate
python -m geneval.compare --a base --b lora
python -m geneval.run --model base,lora --seeds 3 --tier full --out results_full     # final
```

- Results are written to `results/<tag>/<bench>.jsonl`, one row per (item, seed). Each row holds:
  - score;
  - finish reason;
  - token counts;
  - reasoning and answer length;
  - tool-call counts;
  - flags;
  - the first 4,000 characters of the answer.
- Runs resume. `meta.json` records the revisions, sampling, seeds and token totals.

### Local tests

All of this is **measured**, on Python 3.10, macOS, with no GPU.

- `pytest tests`: **39 passed**. This includes the network tests on real rows at the pinned revisions (`GENEVAL_NET=1`).
  - Every scorer has a pass case and a fail case, and asserts that something was parsed before checking the score.
  - Loaders: subsets are deterministic, quick ⊂ full, MMLU-Pro has 14 × 30, BFCL has 8 × 50.
  - Vision rows (MMMU-Pro, ChartQA, DocVQA) and Global-MMLU-tr are tested through 3 rows each from the HF datasets-server.
  - GPQA is tested on a synthetic row only, because it is gated.
  - Stats: the bootstrap flags a real 6 pt drop and clears a null.
  - Pipeline: run → resume → compare on mock answers.
  - **The real client path** runs against a stdlib stub that answers like vLLM:
    - `VLLMClient` → OpenAI SDK → HTTP → `parse_response` → scorer;
    - `geneval.run` without `--mock`;
    - the test checks that the request carries temperature, top_p, top_k, min_p, `reasoning_effort` and tools, and that `message.reasoning` and `tool_calls` are read.
  - **The production image path:** images are cast to `decode=False` and their original bytes are sent as a data URL with no re-encoding. Tested on 2 streamed rows each of ChartQA, DocVQA and MMMU-Pro.
- **The official checkers run without error on every real item:**
  - IFEval: 541 / 541;
  - IFBench: 300 / 300, with IFBench cloned at 36e538d6 and spaCy `en_core_web_sm` installed.
- **BFCL gold self-check:** 2,196 / 2,196 (see §2).
- **Real-data quirk found:** 4 `live_irrelevance` rows offer no function at all. They are handled: the item is sent without tools, and the right behaviour is no call.
- **Not executed:**
  - any real Glimmer generation;
  - the real vLLM server and its `muse_glimmer` parsers;
  - `serve_vllm.sh`;
  - `modal_app.py`, a draft that was never run;
  - GPQA on real rows (gated);
  - the memory use of a 1,000-page DocVQA load in production.

  The first GPU run must be the 20-item probe.

---

## 5. Statistics and the writeup table

**Per benchmark** (`geneval/stats.py`):
- Δ, the mean of per-item seed-averaged differences;
- a 95% paired-bootstrap CI (10,000 resamples over items);
- the one-sided 95% lower bound;
- a two-sided sign-flip p-value;
- pooled per-seed McNemar (descriptive only);
- the items needed for 80% power at 2 pt and 3 pt, from the observed sd(d_i).

**Per category:** the item-weighted delta with stratified bootstrap, and the verdict against the pre-registered margin.

**Dropped items:** `compare` prints, per benchmark, the items left out of the pairing and the error rows per side. An item counts only if every seed succeeded on both sides. A LoRA that times out on hard items therefore shows up in that column, not as a cleaner score.

**Writeup table** (`compare` prints it; fill it with the full tier). Template:

| Category (jury) | Benchmarks (items × 3 seeds) | Base | ECG LoRA | Δ (pt) [95% CI] | Verdict |
|---|---|---:|---:|---|---|
| Instruction following | IFEval prompt-strict (541) | … | … | … | NO DROP (margin 3 pt) |
| Knowledge | MMLU-Pro (1,400) | … | … | … | … |
| Math | GSM8K (1,319) + MATH-500 (500) | … | … | … | … |
| Tool use | BFCL v3 single-turn AST (2,196) | … | … | … | … |
| Vision (ours) | MMMU-Pro (800), ChartQA (1,000), DocVQA (1,000) | … | … | … | … |
| Anchors vs model card | AIME 2026 (30), IFBench (300), GPQA-D (198) | … | … | … | card: 94.7 / 77.0 / 83.5 |

Add one behaviour line under the table: mean completion tokens, truncation rate and tool-call parse path, base → LoRA. The writeup should state the following:
- the margins were fixed on 8 Dec, before any LoRA result;
- the noise-floor result (base vs base);
- why each benchmark was chosen;
- that the jury's sets are private, so these are proxies.

---

## 6. Cost and time on Modal B200 ($7.49/h)

### Throughput (estimate)

The throughput figure is an **estimate** of 4k–10k aggregate output tokens/s for 30B dense bf16 on one B200 with LoRA enabled, central value 6k:
- 60 GB of weights at about 8 TB/s caps decode at roughly 34k tok/s for a 256-sequence batch;
- LoRA kernels, long reasoning contexts and uneven lengths cut that by 3–8× [inf].

The probe measures it: `geneval.cost` reads tok/s from `meta.json`.

### Tokens per request (estimate)

Output tokens per request at "high", all **estimates** to be replaced by the probe:

| Bench | Tokens per request |
|---|---:|
| IFEval | 1.5k |
| MMLU-Pro | 3k |
| GSM8K | 1.2k |
| MATH-500 | 4k |
| AIME | 20k |
| BFCL | 0.8k |
| MMMU-Pro | 4k |
| ChartQA | 1k |
| DocVQA | 0.8k |
| GPQA | 8k |
| IFBench | 2k |

### Runs

| Run | Output tokens | Hours at 4k / 6k / 10k tok/s | USD (central) |
|---|---:|---|---:|
| Probe: 20 items × 1 seed × 2 models, all sets | ~0.5M | ~0.1 + start-up | ~$2 |
| Base, quick tier, 3 seeds (frozen once) | 15.8M | 1.1 / 0.73 / 0.44 | $5 |
| Noise floor: base seeds 3–5, quick | 15.8M | same | $5 |
| Each LoRA candidate, quick, 3 seeds | 15.8M | same | $5 |
| Final: full tier, base + LoRA, 3 seeds | 95.7M | 6.7 / 4.4 / 2.7 | $33 ($20–50) |
| Final + optional sets (IFBench, GPQA) | 116M | 8.1 / 5.4 / 3.2 | $40 |

- Add about 10 min of server start-up per job (weights load, CUDA graphs).
- **A realistic total is about $60 (range $40–90)** for: probe, base freeze, noise floor, three candidates and the final.
- **Biggest token items in the final:**
  - MMLU-Pro: 25M;
  - MMMU-Pro: 19M;
  - MATH-500: 12M;
  - BFCL: 11M.
- **If money is short:** cut MMLU-Pro to 700 and MMMU-Pro to 500. That saves about 25M tokens (about $9). Do not cut IFEval or BFCL: they are cheap and closest to the jury's categories.

---

## 7. Mitigations if a drop appears (cheapest first)

1. **Adapter scaling, WiSE-FT style. No retraining.**
   - `python -m geneval.scale_adapter --adapter A --scale 0.75 --out A-s075` multiplies `lora_alpha` by s. W = W0 + s·ΔW, because the LoRA scale is linear in alpha, rsLoRA included.
   - Serve s ∈ {0.5, 0.75, 1.0} as extra `--lora-modules`, with `--max-loras 3`.
   - Pick the largest s that keeps NO DROP everywhere and still passes the ECG target.
   - The scaling step then becomes part of the recipe: commit the script and the chosen s, since the top 5 are retrained from the recipe.
   - For one adapter this is the same as Halo's `merge_models.py --method task_arithmetic` with weight s, which needs two 60 GB checkpoints (`agent-docs/reference/model-merging.md`). Scaling is the cheap form.
2. **Reasoning-level binding [inf]: the most likely root cause.** Set `reasoning_effort_field` so that:
   - ECG rows render at `low`;
   - general rows render at `high` with `reasoning_content`.

   Halo supports per-row levels across a concatenated dataset list (`agent-docs/data/dataset-formats.md:113-119`). Inline `<think>` in `content` trains as answer text, so move it to `reasoning_content` (`muse-glimmer.md:34`).
3. **More or better replay.**
   - Raise Glimmer-generated general rows from 10% to about 20%.
   - Include tool-call rows. The template needs arguments as dicts, not JSON strings (`muse-glimmer.md`, "Tool calls").
   - Mix them with Halo's `dataset:` list. `dataset_ratio` is the fraction of each source kept, not a weight (`human-docs/data.md:53-60`).
4. **Train less.**
   - Lower the LR from 1e-4 (`examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml:34`) to 5e-5.
   - Run fewer steps or 1 epoch.
   - Use rank 16–32 instead of 64. Halo notes that "with a tuned learning rate, performance is largely rank-independent" (`agent-docs/optimization/peft.md:112`).
   - LoRA forgets less than full fine-tuning but still forgets with more steps (Biderman et al. 2024, "LoRA Learns Less and Forgets Less", arXiv:2405.09673).
5. **KL to the base.**
   - Halo's self-distillation trainer has a reference-KL term `alpha·L_ref` (`reference_kl_coef`, `agent-docs/training-methods/distillation/self-distillation.md:9,27`), but no Glimmer recipe ships for it (`muse-glimmer.md`, "Known limits").
   - In the optional GRPO stage, keep `beta > 0`; the Glimmer online GSM8K smoke recipe uses `beta: 0.0` (no reference model).
   - This is heavier, so use it only if steps 1–4 fail.
6. **Plan B adapters (`all-linear`).**
   - Evaluate only with `--enable-tower-connector-lora`, or with the merged model (§4).
   - Expect vision-set changes to be larger there, since the tower itself moves [inf].

---

## 8. Environment note (affects everyone)

During this task, files under `~/Desktop/halo-competition` turned **dataless**: macOS evicted them to iCloud while the disk was 97% full (16 GB free). Reads then failed with "Resource deadlock avoided". This happened even to files written 10 minutes earlier, including `CONTEXT.md`, `ANALYSIS-2026-12-07.md` and other agents' reports.

- `brctl download <path>` **failed** (exit 1). `brctl status` shows the iCloud Drive client as "blocked-app-uninstalled / SYNC DISABLED".
- I rebuilt the harness in the scratchpad. The working copy is `/private/tmp/claude-501/s/393081859589/scratchpad/geneval-master/`, which is what the tests ran against.
- I copied it and this report to the Desktop paths at the end.
- **If those reads fail, use the scratchpad copy. Freeing disk space is the real fix.**

---

## Sources

- **Notion Participant Guide pages**, fetched 2026-12-08 through the public notion.site page-chunk API, read-only:
  - Post-training, block 426c3dbe-9790-812f-b3bd-c4af48a98549;
  - Discord FAQ, 42bc3dbe-9790-81fe-b05f-ee9b655d328c.
- **`sources/discord.md`:** lines 11 and 24.
- **Halo repo**, `competition` branch e29d6fc:
  - `agent-docs/models/muse-glimmer.md`: lines 32, 34, 43, 45–46 and the Status section;
  - `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`: lines 78–84;
  - `human-docs/checkpoints.md`: lines 147–186;
  - `agent-docs/reference/checkpoints.md`: lines 347–377;
  - `human-docs/modal.md`: lines 318–350;
  - `examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml`;
  - `examples/grpo/online/muse_glimmer/online-grpo-muse-glimmer-30b-gsm8k-smoke.yaml`: header with the vLLM flags;
  - `agent-docs/data/dataset-formats.md`: lines 113–131;
  - `human-docs/data.md`: lines 53–60;
  - `agent-docs/optimization/peft.md`: lines 109–138 and 571+;
  - `agent-docs/reference/model-merging.md`;
  - `agent-docs/training-methods/distillation/self-distillation.md`;
  - `halo/entrypoints/generic_env_eval.py`;
  - `halo/environments/rollouts/engine_wire.py`: lines 200–249;
  - `halo/inference/response.py`: line 54;
  - `agent-docs/infrastructure/rollout-servers.md`: lines 39–42 and 319.
- **Glimmer model card:** https://huggingface.co/meta-models/Muse-Glimmer-30B/raw/1297fd7dfeac4598948a5d15886968435c81c2b7/README.md (benchmarks table, Best Practices).
- **HF dataset API metadata** (sha, licence, gated) for every dataset in §2, fetched 2026-12-08.
- **Third-party code and tools:**
  - IFBench code: https://github.com/allenai/IFBench @36e538d6 (Apache-2.0);
  - IFEval checkers: lm-evaluation-harness 0.4.9 `lm_eval/tasks/ifeval/` (files Apache-2.0, Google Research);
  - BFCL: https://github.com/ShishirPatil/gorilla @6ea57973, `ast_checker.py` and `type_mappings.py`, read for the rules (our scorer is a reimplementation, not a copy);
  - math-verify 0.9.0 (HF, Apache-2.0).
- **Papers** (titles checked against the arXiv API, 8 Dec):
  - Biderman et al., "LoRA Learns Less and Forgets Less", arXiv:2405.09673;
  - Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT), arXiv:2109.01903.
