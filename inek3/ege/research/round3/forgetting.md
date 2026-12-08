# r3-forgetting: why the pilot LoRA collapses on general tasks, and how to stop it

> **Note added at push (8 Dec):** `forgetting/forced_prefix.py` is superseded by the harness's `geneval/forced.py` (`--force-prefix`, route mode), applied in `inek3/ege/general-eval` on this branch.

Agent F (`forgetting`), round 3, 8 Dec 2026. Scripts: `inek3/ege/research/round3/forgetting/`. Notes: `supervision/agent-notes/r3-forgetting.md`.

## Answer in 10 lines

1. **Cause:** the SFT loss trains the single token that picks the channel. Every pilot row renders `…<|eot|><|start|>assistant to=user<|message|>SR: …`. The loss starts at `<|start|>assistant`, so the token `=user` (id 76976) after ` to` is trained on all 2,000 rows. Base picks `=self` there (reason first) or a tool route (`=` (41) or a merged `=<prefix>` token such as `=get` 61320, then the rest of the name). The adapter learned "always `=user`" at every effort level. Confidence: **high (~85%)** that this is the main cause.
2. **Second, smaller cause:** a terse answer body. When the LoRA skips reasoning, it also skips the working that "Please reason step by step" asks for: 45 of 60 GSM8K answers are a bare `\boxed{N}`. Smaller bleeds: "Answer: A, G" on 4 of 60 MMLU-Pro rows, and invented tool results on BFCL. Confidence: medium.
3. **Weight damage is not the main driver, but it is not ruled out.** When the LoRA writes an equation in its answer it is usually right: GSM8K 7/7 against 15/53 without, MATH 3/4 against 12/56 (tiny n, mostly a GSM8K signal). Its scores match published direct-answer (no chain-of-thought) numbers for strong models: GSM8K 0.37 against 0.37–0.62, MATH 0.25 against 0.23–0.39.
4. **Changing the config alone cannot fix it.** With `assistant_message_template: "<|start|>assistant to=user<|message|>"`, the marker is itself trained, so `=user` stays in the loss. A reasoning replay row then trains only its final answer, and a tool row trains 0 of 438 tokens.
5. **Fix 1:** a small Halo patch, off by default, that drops the turn-opening `=user` label on image rows only (`mask-turn-start-route.patch`, applies cleanly, not run). `=self`, tool routes, the `=user` that follows reasoning and every text row still train. **Main risk:** a masked adapter will reason first on an ECG in free generation, then answer in a state it was never trained in. ECG evaluation must pre-fill `to=user`, and the free-generation ECG read must be checked (stage 4).
6. **Fix 2:** self-replay at 20–25%: base Glimmer's own reasoning, tool and single-letter multiple-choice rows, at high and low effort, with `max_length` raised so long reasoning is not filtered out. Replay without the mask is also the fallback if the masked adapter's free ECG read fails: it trains conditional routing (ECG image → `=user`, everything else → base's route).
7. **Fix 3 (fallback):** scale the adapter at serve time (`scale_adapter.py`), choosing the scale from a routing probe plus ECG AUROC.
8. **Discriminating run:** about $5–8 on one B200, run as a single job. It measures P(`=self`/`=user`/tool) directly, scores the LoRA forced to reason first, scores base forced to answer bare, runs the low leg, and tests scales 0.5 and 0.25. Exact commands are in §4. With 20 items it separates "recovers most of the gap" from "recovers little"; it cannot see a residual drop of a few points.
9. **v2 recipe:** pilot hyperparameters, plus 25% replay (with a multiple-choice slice and tool rows that make no call), plus a unified image/text schema. Train two adapters on the same data, with and without the route mask, and let stage 4 choose. Stages 0–4 cost about $42–73 with both adapters (screened cheaply first), or $29–54 for the masked adapter alone, to a go/no-go on the frozen rule on both legs. The full tier for the writeup adds $34–101.
10. **Could not check:** base routing at `low` on general prompts, what the 65k-token IFEval row spent its tokens on, and that the unmerged and merged adapters behave the same on general prompts.

## 1. Evidence: what the adapter learned

### 1.1 The rendered row and the loss (measured)
Script: `inek3/ege/research/round3/forgetting/render_rows.py`. It uses Halo's template with HF's jinja settings, the offline tokenizer (`halo-competition-backup/r2-data/dl-r2-glimmer-tok/tokenizer.json`), and a transcription of Halo's span logic. Output: `render_out.txt`.

- **Pilot ECG row.** `reasoning_effort: low`, no `reasoning_content`, as built by `inek3/ecg/build_dataset.py:83-95` with `report.py:27`. The system block holds "Reasoning strength: low." The assistant turn renders as `<|start|>assistant to=user<|message|>SR: yes … \boxed{NORM}<|eot|>`, because the template uses recipient `user` when there is no reasoning or tool call (`muse-glimmer-reasoning-effort.jinja:200-212`).
- **What the loss covers.** `pilot-lora.yaml:61` sets `assistant_message_template: "<|start|>assistant"`. The VLM collator uses `PADDED_SPAN_POLICY` with `include_marker: True` (`halo/data/collators/vlm.py:49,136`; `completion_spans.py:25-29`). The loss therefore covers `<|start|>` `assistant` ` to` **`=user`** `<|message|>` + answer + `<|eot|>`: 61 of 135 tokens, with one `<|patch|>` standing in for the image. Halo's own test says the same: "A turn trains the marker and what the model writes after it: its recipient…" (`tests/cpu/models/test_muse_glimmer_support.py:497-504`).
- **The routing choice is one token.** After ` to` (328) comes `=self` (19669), `=user` (76976), or a tool route: `=` (41) followed by the name, or a token where `=` and the start of the name merge (`=get` 61320, `=find` 112202, `=list` 104084, `=default` 183168; review 14 B2). The generation prompt ends at `<|start|>assistant` (`jinja:216-217`), so the model makes this choice itself on every request.
- **The pilot targets contradict base.** Base reasons on 100% of ECG rows at `low` (`review-alp-pilot.md` item 7; median 255 reasoning tokens, `glimmer_serving.py` comment at `ECG_MAX_TOKENS`). Each of the 2,000 rows therefore pushes this one token away from base's choice. No row shows any other route, so the cheapest solution is an unconditional `=user`, and the adapter learned exactly that. It skips reasoning at the default (high) effort too. `[hypothesis]` A token whose base probability is near 0 and whose target never varies is learned within the first few dozen steps; no per-token loss log exists to show it.
- **The level line cannot be dropped, and ECG rows at `high` would not help.** The template always writes "Reasoning strength: …" (`jinja:126` in the default system block; `jinja:151-154` adds it to a caller's system prompt unless that prompt already says "reasoning strength"). An untrained level such as "none" would be off-distribution. Training ECG rows at `high` would put `=user` in the loss at high too, which is the default leg. The route token is trained whatever the line says.
- **Same tokens under the hub template.** Halo's template differs from the hub's only in the date line and the effort precedence ("Everything else is the hub's, tool and channel spellings included", `jinja:1-5`). The finding therefore holds whichever of the two templates the jury uses.
- **Halo trains multi-segment turns whole.** `<|eom|>` is the segment closer (`completion_spans.py:51-61,249-265`; `test_muse_glimmer_support.py:513`), so a replay row trains `=self`, its reasoning, and the later `=user` or tool call.

### 1.2 Config-only masking fails (measured; supervisor review 12 B1.1)
Output: `render_out_marker_touser.txt`, using marker `<|start|>assistant to=user<|message|>`.
- ECG row: 61 tokens are still in the loss, and **`=user` is still trained**, because the marker itself is inside the span (`include_marker: True`).
- Replay row with reasoning: 11 of 73 tokens trained. The `to=self` segment and the reasoning drop out.
- Tool row: **0 of 438** tokens trained.

So a global marker change both fails at its goal and switches off the replay anchors. No config knob adds ignored label ids either: the VLM collator masks only image tokens (`vlm.py:79,141`; `vlm_render.py:285`). Per-row masking needs a patch (§3, fix 1).

### 1.3 Probe rows: routing plus terse body, little sign of lost skill (measured)
Scripts: `probe_stats.py` and `probe_mechanism.py` over `inek3/ege/research/round3/data/geneval-probe/` (20 items × 3 seeds, default leg). Base and LoRA saw the same items and seeds with identical prompt tokens.

| Bench | Base score / rows that reason / median completion tokens | LoRA score / rows that reason / median completion tokens |
|---|---|---|
| GSM8K | 1.00 / 60 of 60 / 454 | 0.37 / 0 / 10 |
| MATH-500 | 0.90 / 60 / 794 | 0.25 / 0 / 9 |
| MMLU | 0.95 / 60 / 424 | 0.83 / 0 / 7 |
| MMLU-Pro | 0.87 / 60 / 955 | 0.75 / 0 / 7 |
| IFEval | 0.93 / 60 / 1,250 | 0.87 / 0 / 159 |
| BFCL (all `simple`) | 0.80 / 60 / 197, 59 calls | 0.00 / 0 / 47, 1 call in 57 rows |

- **Worked vs bare answers (`probe_mechanism.py` §6, revised after review 14 S1).** "Worked" = the answer writes an equation (`=`) and is longer than 40 characters. My first rule (length > 40 only) counted three bare matrix answers (`math500 precalculus/881`, all seeds) and one-sentence answers as worked; I checked every row over 40 characters by hand. The table counts rows; "paired" uses only items that have both kinds among their 3 seeds, which removes item difficulty.

  | Bench | Whole set: worked | Whole set: not worked | Paired: worked | Paired: not worked |
  |---|---|---|---|---|
  | GSM8K | 7/7 | 15/53 | 4/4 (3 items) | 1/5 |
  | MATH-500 | 3/4 | 12/56 | 3/4 (4 items) | 0/8 |

  On GSM8K, when the LoRA writes its working it gets the arithmetic right. The MATH numbers are too small to carry weight: 4 worked rows. Treat this as supporting evidence, not proof; arm B of §4 is the real test.
- **Difficulty (weak evidence, 10 items per half).** The LoRA does worse on items where base reasoned longer: GSM8K 0.47 on the easy half against 0.27 on the hard half. This is what a model without chain of thought looks like.
- **Multiple-choice audit (all 60 + 60 rows, both arms; review 12 B1.2).** Multi-letter answers appear only on LoRA MMLU-Pro: 4 of 60 (`2935` "A, G", `3417` "H, I, J", `2821` "C, I" twice; 2 of the 4 scored 1). MMLU: 0 of 60. Base: 0 on both. This is the ECG multi-label format bleeding through.
- **BFCL.** The LoRA answers in prose with invented results ("The density is 3 kg/m³.", "Sam won the poker game."). It acts as if the call had already happened.
- **Anomaly.** One LoRA IFEval row (id 3540, seed 1) ran 65,413 completion tokens but has 232 content characters and 0 reasoning characters. Those tokens went somewhere the parser does not report. `[hypothesis]` The LoRA closed its answer with `<|eom|>` (not a stop token) and kept writing segments. The raw tokens were not kept.

### 1.4 Base without reasoning: reference numbers (literature; estimate for Glimmer)
The Glimmer model card reports only AIME 2026 (94.7) and GPQA-Diamond (83.5), in a "High Reasoning" column. It gives no no-reasoning numbers (https://huggingface.co/meta-models/Muse-Glimmer-30B). Sprague et al., *To CoT or not to CoT?*, Table 7, zero-shot, CoT / direct answer (https://arxiv.org/abs/2409.12183):

| Model | GSM8K | MATH | MMLU | MMLU-Pro |
|---|---|---|---|---|
| Llama 3.1 70B | 85.6 / 37.0 | 64.4 / 22.8 | 85.0 / 83.2 | 64.9 / 55.0 |
| Qwen 2 72B | 94.6 / 40.1 | 63.5 / 23.8 | 81.3 / 77.8 | 62.8 / 44.3 |
| GPT-4o | 95.8 / 58.8 | 73.3 / 35.2 | 87.5 / 83.4 | 72.1 / 55.0 |
| Claude 3.5 Sonnet | 96.1 / 62.2 | 63.8 / 34.6 | 87.2 / 84.0 | 73.4 / 57.2 |
| Gemini 1.5 Pro | 92.7 / 52.4 | 62.1 / 39.4 | 81.3 / 81.1 | 65.3 / 57.4 |

The table was read through a page summariser, not checked cell by cell against the PDF.

- The LoRA's 0.37 GSM8K and 0.25 MATH sit inside this direct-answer band (37.0–62.2 and 22.8–39.4).
- The MMLU-Pro ratio LoRA/base is 0.86 here; the papers give 0.71–0.88.
- MMLU 0.83/0.95 = 0.87 is lower than the papers' 0.95–1.00. With 20 items that gap is within noise (the probe's knowledge CI spans about ±10 pt), so it is weak evidence of some extra loss.
- The pattern is "base without chain of thought", not broad damage. It is an estimate borrowed from other models. Arm C of §4 measures Glimmer directly.

### 1.5 Ruling on the three hypotheses
- **(a) Channel shortcut: confirmed as the mechanism.** The loss trains the route token directly. All reasoning and tool turns are gone. The scores fit no-CoT numbers.
- **(b) Format bleed: present, secondary.** Bare `\boxed{}` despite "reason step by step", multi-letter MCQ answers, and prose instead of tool calls. It mostly matters once reasoning is skipped; after a reasoning turn the answer body is graded on its final line anyway.
- **(c) Weight damage: not shown, not excluded.** Signs that would point to it: the slightly larger MMLU drop, the runaway IFEval row, and invented tool results. Arm B of §4 (the LoRA forced to reason) settles it.

**Alp's stated cause is right, with one refinement.** The problem is one trained token at turn start, and it ignores the reasoning-strength line because no training row ever showed a different route.

## 2. Constraints that shape the fix
- **Frozen rule.** `geneval/decision.py`: per jury category, the one-sided 95% lower bound must be ≥ −2 pt (−3 pt for instruction) on the primary leg (default = high), with no CLEAR DROP on any leg. Organisers have said nothing about effort or template (supervisor Discord delta), so v2 must pass both legs. Matching "base without CoT" is not enough: the LoRA must match base.
- **ECG scoring.** Inline P(yes) saturates after reasoning (Neon review). A fix that restores reasoning on ECG prompts needs the ECG evaluation to pre-fill the answer channel. `statement_probe_request` already renders `…<|start|>assistant to=user<|message|>SR:` via `continue_final_message` (`r2-serving/glimmer_serving.py:244-266`).
- **Mixing image and text rows.** Halo's concatenation drops `images` unless one unified schema is used (Neon; agent R's S1). Replay tool rows need `tools_field: tools` (`replay.py` header).
- **KL / self-distillation (review 12 B1.3).** `scripts/training/distillation/self_distill.py` exists, says "text or VLM", and builds `SelfDistillVLMDataCollator`. Its KL anchor (`reference_kl_coef`; `sdpg_beta_base: 0` is allowed, `configs/distillation.py:87`) loads a **second, frozen, full reference model** (`load_frozen_reference_model`, `self_distill.py:233-254`) that is never parallelised (`agent-docs/optimization/peft.md:375`). No Glimmer recipe ships; only a 10-step text LoRA was tried (`agent-docs/models/muse-glimmer.md:96`). `[hypothesis]` The KL also covers the ECG answer tokens, where it would pull against the task. **Status: present in code, unverified for Glimmer VLM. Not recommended.**
- **DoRA.** Halo accepts `use_dora: true`, but for attention only. It is rejected next to expert projections (`agent-docs/optimization/peft.md:28`). DoRA changes how the update is parameterised, not which tokens are trained, so it would not stop the routing token from being learned. Not a fix here.
- **gpt-oss / harmony.** Glimmer's `to=self` / `to=user` channels play the role of harmony's analysis and final channels (https://cookbook.openai.com/articles/openai-harmony). The generic lesson there: fine-tune with the reasoning channel present in the rows. That is fix 2 (replay) or fix 4 (own reasoning). I did not find a published Glimmer-specific rule.
- **A short templated reasoning turn** (`to=self` "Reading the trace." on every ECG row). It fixes the route token but teaches very short reasoning. `[hypothesis]` That could carry over to general prompts as shorter, worse reasoning. Fix 4 (base's own reasoning) avoids this.

## 3. Fixes, ranked

| # | Fix | Targets | Cost | Risk | How to verify |
|---|---|---|---|---|---|
| 1 | **Mask the turn-opening `=user` label on image rows** (`inek3/ege/research/round3/forgetting/mask-turn-start-route.patch`: a real `diff -u` that `git apply --check` accepts on a scratch copy of 524a49a6; env `HALO_MASK_TURN_START_ROUTE=76976`). Hooked at the end of `mask_batch_to_completion_spans`, it covers the runtime VLM collator (the pilot's path), the padded and packing text collators and the offline bake, but not tree packing or the self-distill scan. Text rows are untouched, so replay rows where base itself opens with `=user` still anchor that route. **Precondition (review 14 S2): one conversation per sequence** (`packing: false`, no padding-free, as in the pilot). Under mixed image+text packing, one ECG row's image would also mask the `=user` of every text row packed with it. The patch therefore raises on a sequence holding more than one run of `<|begin_of_text|>`. If packing is ever wanted, mask by an explicit per-row column (e.g. `mask_route: true` on ECG rows, carried through the unified schema) instead of by image presence. | (a) | $0; patch + CPU test (`test_mask_turn_start_route.py`, written, not run: no torch locally) | (1) **ECG in free generation:** the masked adapter will reason first like base, then answer in a state it was never trained in. Free ECG quality is unknown, and the jury may read ECGs that way. (2) The adapter can still drift at that position through other tokens, since hidden states change everywhere. | `render_out_masked.txt` (measured): ECG row 60/135 tokens, `=user` at turn start untrained; reasoning row unchanged at 23/73 with `=self` trained; tool row 56/438 with `=` + name trained. On GPU: LoRA route probe P(`=self`) ≈ base, plus the stage 4 free-ECG check. |
| 2 | **Self-replay 20–25%** (`geneval/replay.py`), efforts high 0.6 / low 0.4. Add: (i) a **single-letter MCQ slice** (~15%). Unpinned candidates: ARC-Challenge, OpenBookQA, SciQ train splits (pin revisions before use), in the harness MCQ format with 4–10 options. Contamination: the 13-gram guard indexes the full MMLU and MMLU-Pro splits (`replay.py:219-264`), but it cannot flag stems under 13 words, so add an exact normalised-stem match against both. (ii) Tool rows **with and without** a call: `reject_reason` drops prose answers to tool prompts (`replay.py:384-386`), which would teach "always call". (iii) `--max-length 16384` for generation, so long reasoning is kept. The 4608 default drops rows over length (`replay.py:379`) and biases replay toward short reasoning; compare kept vs dropped reasoning lengths in `manifest.json`. | (a)(b) | ~$3–4 generation (~700 rows); training +~40% tokens `[estimate]` | Unified schema needed; replay at `low` depends on how base routes at low (unknown) | The replay manifest; the general check on both legs |
| 3 | **Adapter scaling** at serve time (`geneval/scale_adapter.py`, WiSE-FT style, https://arxiv.org/abs/2109.01903) | (a)(c) partly | $0 training; ~$2 per scale for evaluation | `[hypothesis]` costs ECG skill roughly in proportion; a big shift on one token may need s < 0.5 | §4 arm D + ECG AUROC at that scale |
| 4 | ECG rows carry base's own `low` reasoning as `reasoning_content`, so the route is `=self` as in base (in the spirit of SDFT: train on the model's own distribution, https://arxiv.org/abs/2402.13669) | (a) | ~$3 base generation over 2,000 ECGs | Base's ECG reasoning is often wrong yet would be trained; inline P(yes) saturates; needs a teacher-forced probe | Only if the jury reads ECG answers in free generation |
| 5 | Lower LR (5e-5) / rank 16–32 / fewer steps | (c) | Retrain | Weakens ECG. `[hypothesis]` It does not remove the routing pressure, only slows it. | Only if arm B shows real damage |
| 6 | KL to base (self_distill) | (a)(c) | Second 60 GB model, ~+50% step time `[estimate]` | Untested Glimmer VLM path; KL fights the ECG targets | Not recommended |

Literature, briefly:
- **Spurious forgetting** (Zheng et al., ICLR 2025, https://arxiv.org/abs/2501.13453): drops after fine-tuning are often lost task alignment, not lost knowledge. That matches the worked-vs-bare split (mainly the GSM8K part).
- **"LoRA Learns Less and Forgets Less"** (Biderman et al. 2024, https://arxiv.org/abs/2405.09673): the pilot already uses LoRA, and LoRA did not save it, because the forgetting sits in one heavily trained token.
- **Qwen3** (https://arxiv.org/abs/2505.09388) trains thinking and non-thinking samples together. Non-thinking samples keep an empty think block, so mode is a trained, conditional switch. That only works when both modes appear in training, which is what replay provides.
- **Rehearsal** works even at small shares (Scialom et al. 2022, https://arxiv.org/abs/2205.12393).
- **SDFT** (above): train on the model's own outputs to keep its distribution.

## 4. The discriminating run (design only; not launched)

**Goal.** Separate (a) routing from (c) damage, size the terse-body effect (b), test scaling, and get the low leg. Use the same 20 first-after-stratification items × 3 seeds as the probe, so the probe's `base_default` and `lora_default` rows are reused (copied by hand, see below).

**Server.** One B200 serving base plus three adapters. Make the copies in the container first, on the volume, never locally (disk is 95% full):
```bash
python3 -m geneval.scale_adapter --adapter /mnt/halo/checkpoints/ecg-pilot-lora/checkpoint-123 --scale 0.5  --out /mnt/halo/checkpoints/ecg-pilot-lora/ckpt123-s050
python3 -m geneval.scale_adapter --adapter /mnt/halo/checkpoints/ecg-pilot-lora/checkpoint-123 --scale 0.25 --out /mnt/halo/checkpoints/ecg-pilot-lora/ckpt123-s025
```
- Serve with `geneval_serve_argv(HALO_DIR, None, extra=[...])`, i.e. `lora_path=None`, so `serve_argv` adds no LoRA flags of its own. Pass them all in `extra`: `--host 127.0.0.1 --enable-lora --max-lora-rank 64 --max-loras 3 --lora-modules ecg-lora=/mnt/halo/checkpoints/ecg-pilot-lora/checkpoint-123 ecg-lora-s050=/mnt/halo/checkpoints/ecg-pilot-lora/ckpt123-s050 ecg-lora-s025=/mnt/halo/checkpoints/ecg-pilot-lora/ckpt123-s025`. `check_models` must show all four names before any arm runs.
- This needs a new Modal function cloned from `geneval_job` (`modal_geneval.py:343-387`): the same image, volume and committer, with the command list below in place of `run_all`. Agent R or Claude writes it (~40 lines). Set a 75-minute timeout.
- Before running, copy the probe rows by hand: `cp -r /mnt/halo/geneval/pilot123-quick/base_default /mnt/halo/geneval/pilot123-quick/lora_default $O/` (`--reuse-base-from` copies only `base_*`).
- `forced_prefix.py` is new (my folder). It renders offline, sends token ids to `/v1/completions` with `skip_special_tokens: false`, and parses client-side. The offline self-test passes (rendering and parsing). That `/v1/completions` accepts token-id prompts with a LoRA name is standard vLLM but unverified on 0.32.
- **Smoke first.** Run 3 items in mode `self` and assert that each row's `prompt_tokens` equals the probe row's `prompt_tokens` for the same item plus 3. That proves the offline render matches the server's chat render. The smoke also proves that `tokenizers` and `jinja2` import under `harness_env()` and that the cached `tokenizer.json` exists. If they fail, pass `--tokenizer-json`, or try `--use-transformers` and check it imports.

**Commands.** In the container, run each under `modal_geneval.harness_env()`, i.e. `PYTHONPATH=/opt/geneval-site:/opt/geneval`, **without `-I`** (review 14 B1). `-I` would drop `PYTHONPATH`, and httpx, datasets and math_verify live only in `HARNESS_SITE`. Mount `forced_prefix.py` into `/opt/geneval/` (`add_local_file`). It renders with `tokenizers` + `jinja2` (vLLM's site-packages) on the HF-cache `tokenizer.json` of revision 1297fd7, not with `transformers`, which would sit next to HARNESS_SITE's `huggingface_hub==2.6.0`. `S=http://127.0.0.1:8000/v1`, `O=/mnt/halo/geneval/forget1`, `PY='env PYTHONPATH=/opt/geneval-site:/opt/geneval python3 /opt/geneval/'`. Arms B and C pass `--sampling jury`, the same (empty) sampling body the probe's `--jury-default` rows used (review 14 N1).
```bash
# A. Routing probe: 1 token per request, greedy (T 0, top_p 1, top_k -1, forced in route mode), P(=self / =user / tool)
#    after "<|start|>assistant to"; tool = any top-20 piece starting with "=" other than =self/=user; raw top 5 kept per row
for M in glimmer-base ecg-lora ecg-lora-s050 ecg-lora-s025; do for E in default low; do
  ${PY}forced_prefix.py --server $S --model $M --mode route --effort $E \
    --bench gsm8k,math500,mmlu,mmlu_pro,ifeval,bfcl --limit 20 --seeds 1 --out $O --tag route_${M}_${E}; done; done
# B. LoRA forced to reason first (knowledge intact?)
${PY}forced_prefix.py --server $S --model ecg-lora --mode self --effort default \
  --bench gsm8k,math500,mmlu_pro,bfcl --limit 20 --seeds 3 --max-tokens 16384 --sampling jury --out $O --tag lora_self_default
# C. Base without a reasoning turn: free answer body, and bare answer
${PY}forced_prefix.py --server $S --model glimmer-base --mode user        --effort default \
  --bench gsm8k,math500,mmlu,mmlu_pro --limit 20 --seeds 3 --max-tokens 16384 --sampling jury --out $O --tag base_user_default
${PY}forced_prefix.py --server $S --model glimmer-base --mode user_direct --effort default \
  --bench gsm8k,math500,mmlu,mmlu_pro --limit 20 --seeds 3 --max-tokens 2048  --sampling jury --out $O --tag base_userdirect_default
# E. Low leg, free generation (before D, so a timeout cuts D, not E). Benches named: the quick tier also holds chartqa and mmmu_val
python3 -m geneval.run --model base,lora --effort low --max-tokens 16384 --tier quick --limit 20 --seeds 3 \
  --bench gsm8k,math500,mmlu,mmlu_pro,ifeval,bfcl --server $S --out $O --tag-suffix _low
# D. Scaled adapters, free generation, default leg (jury sampling, capped)
python3 -m geneval.run --model ecg-lora-s050,ecg-lora-s025 --effort default --sampling jury --max-tokens 16384 \
  --tier quick --limit 20 --seeds 3 --bench gsm8k,math500,mmlu,mmlu_pro,ifeval,bfcl --server $S --out $O --tag-suffix _default
# Compare (base_default and lora_default come from --reuse-base-from / the probe)
python3 -m geneval.compare --results $O --a base_default --b lora_self_default
python3 -m geneval.compare --results $O --a base_default --b ecg-lora-s050_default
python3 -m geneval.compare --results $O --a base_low --b lora_low
```
Optional A′: the same routing probe on 50 fold-9 ECG images, via the chat endpoint (`max_tokens: 2`, `top_logprobs: 20`, read token 2), base and LoRA at `low`. This shows whether base routes `=self` on ECGs at low (expected from Alp's probe).

**Expected outcomes.** There are only 20 items per bench (3 seeds of the same item are not independent). The probe's own bootstrap CI was about ±10 pt for 40 pooled knowledge items and ±18 pt for 20 tool items. So the run can only separate **"recovers most of the gap" from "recovers little"**. That is enough here, because the gaps are 63 pt (GSM8K), 65 pt (MATH) and 80 pt (BFCL). It cannot see a residual drop of a few points; stage 4 does that.

| Arm | (a) routing only, skill intact | (c) real damage |
|---|---|---|
| A, LoRA, both legs | P(`=user`) ≥ 0.95 on every bench | same (routing is learned either way) |
| A, base, default | P(`=self`) ≈ 1 (100% reasoning observed); low leg unknown | — |
| B, LoRA forced `self` | Recovers ≥ 75% of the base–LoRA gap on GSM8K, MATH and BFCL (GSM8K ≥ 0.85, MATH ≥ 0.75, BFCL ≥ 0.60, with calls after reasoning) | Recovers < 50% of the gap, or degenerate reasoning (loops, very short) |
| C, base `user_direct` | Within the noise of LoRA free (GSM8K 0.3–0.5, MATH 0.2–0.4, MMLU-Pro 0.6–0.8) | LoRA free ≥ 20 pt below base `user_direct` |
| C, base `user` | Above LoRA free if base writes working in the body; the gap sizes the terse-body effect (b) | — |
| D, s=0.5 | P(`=self`) back above 0.9 and scores recover most of the gap: scaling is a cheap safety net | Scores stay low |
| E, low | LoRA ≈ default-leg LoRA; base low is the reference | — |

**Decision.**
- B recovers most of the gap: v2 = fix 2, with and without fix 1 (§5).
- B recovers little: add fix 5 (lr 5e-5, replay 30%) and keep fix 3 in reserve.

**Cost.**
- About 1.0M output tokens: B ~0.25M, C ~0.1M, D ≤ 0.5M, E ~0.15M; A is negligible.
- The probe made 0.48M tokens for ~$5, including a 19-minute runaway row. Wall time follows the longest row of each bench in each invocation, not the token total. At the 16k cap one row can take ~5 min `[estimate]`, and there are 9 invocations.
- Estimate: ~40–60 min of B200 at $7.49/h ≈ **$5–8**. A 75-minute Modal timeout caps it at ~$9.5, and the order above puts D (the least critical arm) last.

## 5. v2 recipe (recommended) and staged verification

**Data.**
- ECG rows as now (low, answer only; v2 data and class work per the other agents).
- **25% self-replay rows** by row count (e.g. 2,000 ECG + ~670 replay; scale with the ECG set). Efforts high 0.6 / low 0.4. Mix: gsm8k 0.15, math 0.15, **mcq 0.15 (new, single letter)**, ifeval_like 0.15, chat 0.20, tool 0.20 (one quarter of them rows where base answers without a call).
- Generate replay with `--max-length 16384`.
- One unified schema with `images: []` on text rows, plus `tools` and `reasoning_effort` (agent R, S1).

**Two adapters on the same data.** The only difference is one environment variable, so this costs one extra training run (~$8–10).
- **v2-M:** route mask on (`HALO_MASK_TURN_START_ROUTE=76976`).
- **v2-R:** replay only. It learns conditional routing by contrast: ECG image rows open with `=user`, replay rows with base's route. The precedent is the Qwen3 mode fusion.
- If the budget allows only one, train v2-M. The general check is the disqualification risk.

**Loss.** `assistant_message_template: "<|start|>assistant"` unchanged.

**Hyperparameters.** As the pilot (r64/α128, lr 1e-4, 1 epoch, cosine). `max_length` must cover the longest replay row kept; batch is 1, so cost tracks actual lengths.

**ECG evaluation, two modes for each adapter.**
- (1) Pre-filled answer channel: `predict.py` with `continue_final_message`, which renders `to=user<|message|>SR:`. This gives AUROC.
- (2) Free generation at default effort, as a client that knows nothing about Glimmer sends it. AUROC saturates after reasoning, so score this mode on parsed answers: per-statement balanced accuracy, Jaccard of the boxed set and HR MAE, against the pilot's free answers on the same fold-9 rows.

**Stages.**

| Stage | What | Cost | Pass condition |
|---|---|---|---|
| 0 | CPU: apply the patch on a branch, run `test_mask_turn_start_route.py`, render 5 unified v2 rows through `VLMDataCollator` | $0 | Tests pass; labels as in `render_out_masked.txt` |
| 1 | Discriminating run (§4) | $5–8 | Tells whether replay ± mask can suffice (B recovers most of the gap) |
| 2 | Replay generation, base only, `replay_job` with the new MCQ source and `--max-length 16384` | $3–4 | Manifest: kept-vs-dropped reasoning median within 10%; contamination 0 |
| 2.5 | **Length and VRAM check before training** (review 14 S2). `VLMDataCollator` raises on an over-length batch instead of truncating (`vlm.py:113-117`, `reject_over_length_vlm_batch`). (a) From the stage 2 rows, compute p95/p99/max of prompt + completion tokens and the share above 8,192. Probe base medians are 454–1,250 tokens; the p99 is unknown. (b) Set `max_length` to the smallest of 8,192 / 12,288 / 16,384 that holds every kept row, or drop the few rows above 8,192 and record the share. (c) Run a 2-step smoke train (`--max_steps 2`) on the single longest kept replay row plus one ECG row, with r64 LoRA and gradient checkpointing on one B200, and record peak memory. If 16k OOMs, regenerate or filter at 8,192 and check that the kept-vs-dropped reasoning medians stay within 10%. | ~$1 | Longest kept row trains without OOM; drop share recorded |
| 3 | Train v2-M and v2-R at the pilot's size + replay | $16–20 (one: $8–10) | Eval loss is sane |
| 4a | Screen both adapters: route probe + `--limit 60` with stratified sampling (agent R request 5), both legs, 1 seed, base rows at the same items; ECG fold-9 in both modes | ~$3–5 per adapter + ECG ~$2–4 per adapter | Pick the adapter with LoRA P(`=self`) within 0.05 of base and no category more than ~10 pt down; ECG: superclass AUROC ≥ 0.75 in mode (1), and in mode (2) no parsed-answer metric worse than the pilot's free answers |
| 4b | Chosen adapter: quick tier, **both legs**, base reused, no `--limit` | $8–23 (`modal_geneval.py estimate --tier quick --efforts default,low` on the probe rows; a reasoning LoRA sits at the top of that range) | `decision.py`: no CLEAR or LARGE drop on either leg |
| 5 | Full tier with noise floor for the writeup, chosen adapter only | $34–101 (`estimate --tier full --efforts default,low --noise-floor`, 2.5k–8k out tok/s) | `decision.py` OK |

- **Stages 0–4:** about $42–73 for both adapters, or $29–54 for v2-M alone (same stages without the second train and screen). Stage 5 comes on top. Against a ~$200 total budget, the full tier may need fewer seeds or one leg at full size; decide after 4b.
- **If v2-M fails mode (2) on ECG but passes the general check:** keep it if the jury is known to pre-fill or read only answers. Otherwise ship v2-R if it passes the general check.
- **If both fail:** fix 4 (ECG rows carrying base's own reasoning, ~$3 generation + one retrain, ~$12) or fix 3 (scaling).

## 6. Open questions / could not check
- **How base routes at `low` on general prompts.** No data exists. Arm A/E measures it. It decides how much low-effort replay is needed.
- **The 65k-token IFEval row.** Its raw tokens were not kept. Request 4 to agent R (notes file) asks to keep them.
- **Unmerged vs merged.** The general probe used the unmerged vLLM adapter; the ECG numbers used the merged checkpoint. Equivalence on general prompts is untested.
- **Untested items.** vLLM `/v1/completions` with token-id prompts and LoRA names on 0.32; that `tokenizers` and `jinja2` import under `harness_env()` in the image (the §4 smoke checks it); whether Glimmer's processor adds a second BOS (the packing guard tolerates a doubled BOS); the patch on real Halo (CPU tests written, not run: no torch locally); peak VRAM of a 16k replay row (stage 2.5).
- **Indirect drift.** Whether masking one label is enough against drift through hidden states. Stage 4's route probe answers it.
- **The jury's ECG reading.** With fix 1, free-mode ECG answers come after a reasoning turn that was never trained. ECG quality in that mode must be measured (stage 4).
