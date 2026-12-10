# r4-recipe (agent G): the Gate 1 recipe — R, M, or M with an analysis turn

First cut 9 Dec 2026, 04:15 TR; revised 04:30 TR after review 20 (probe reader, template isolation, smoke step, adopt rule, fairness 2×2); vLLM image pinned to the `vllm-0.32.0-1.3.0` tag (digest recorded) after agent W's tag finding. Scripts and outputs: `round4/recipe/`. Live log: `supervision/agent-notes/r4-recipe.md`.

## Answer in 10 lines

1. **Train arm M's recipe** (25% replay + route mask, `HALO_MASK_TURN_START_ROUTE=76976`). Score ECG with the answer channel opened by the eval command (`--answer-route user`), for base and for us alike. Report a 2×2 (base and M, free and forced) and claim our gain against the **stronger** of base's two modes. This is the Gate 1 recommendation if one ~$3-4 GPU run confirms it.
2. The fold-9 numbers for R and M were most likely taken at **low** effort, not "default" (`predict.py:165` defaults to `low`; the predict command passes no effort flag; not confirmed from the outputs). So M reasons on 100% of ECG prompts even at low.
3. M's final answer is a copy of a draft it writes in its reasoning. Agreement is ≥ 99% per statement where the draft decides (e.g. STTC 493/493, CD 485/486, NORM 489/493), and its HR equals the rate it stated in 496/499 rows (`a2_m_reasoning.out`). So M's ECG score is the score of base-style reasoning, not of the direct read it learned.
4. That reasoning has visible faults: M never states or outputs a rate under 60 on clean fold 9 (0/500; truth 102/500), so SBRAD is impossible. It names a conduction finding in 1/500 rows and a wide QRS, long PR or axis deviation in 0/500 (CD sensitivity 0.19). It calls STACH for rates near 100 (39 false positives, true HR median 97).
5. M's loss against R is real, not a saturation artefact. Decision-only, paired by patient (clean): Jaccard −0.072 [−0.111, −0.035], superclass balanced accuracy −0.069 [−0.091, −0.048], HR MAE +1.36 bpm [+0.99, +1.73]. M's inline P(yes) is saturated (2.8% of values in (0.02, 0.98) vs R 49.5%), so its AUROC 0.733 is close to a decision metric.
6. M and R differ only in the label of one token, so with the answer channel forced open, M should read like R [hypothesis]. Experiment 1 tests exactly that.
7. Base loses little by being forced to answer directly [hypothesis, literature-backed]. Its own reasoning is unreliable: stated rate MAE 15.1 bpm vs 12SL, worse than always saying 72 (12.4). Several fetched studies find chain-of-thought lowers accuracy on visual perception and medical VQA.
8. **Option 2 (analysis turn from 12SL or base reasoning) is not worth Gate 1.** It turns the mask into a no-op, saturates inline P(yes), makes the answer copy whatever the analysis says, and fetched work shows rationale-then-label SFT is about equal to label-only SFT. Base rationales are unfaithful (above).
9. **Option 3 (R plus more tool rows) is dominated.** R's BFCL drop is fully explained by the 36% of tool items where it skips reasoning: 0.64×60.0 + 0.36×25.2 (pilot) = 47.5, vs 46.1 measured. The mask removes that cause at no data cost.
10. The run that could change the recipe: Experiment 1 (`predict_lora`, one B200, ~$3-4). If forced-route M is clearly below forced-route R (Jaccard ≤ 0.55, or more than 0.05 below forced-route R), the mask costs ECG skill itself, and the fallback is Experiment 3 (a "stub analysis" retrain, ~$15).

## Ranked experiments

### 1. Forced answer channel on M, R and base (the discriminating run) — ~$3-4, ~30 min, one 1×B200

**Hypothesis.** M's ECG deficit comes from the reasoning it writes before answering, not from its weights. With the answer channel forced open, M scores like R.

**Change.** Patch `round4/recipe/patch/r4-recipe-route-probe.patch` (against `halo-private` `work` @ dbe1ceff; it touches only `inek3/`; `patch -p1` applies cleanly and reproduces `patch/b`; CPU-tested, 36/36 checks pass in `recipe/tests/t1_patch_cpu.out`; the existing `predict()` also serves the ECG route template, so `--answer-route` works through either function (review 25 S1):
- `inek3/modal/ecg_pipeline.py:30`: the serving image is pinned to the release tag `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Its expected digest, `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`, is recorded in a code comment and should go on the result card. A `tag@digest` reference was avoided because it has never been tested on Modal (review 21 S2). The floating `vllm-0.32.0` tag now resolves to the Halo 1.3.1 build (`sha256:6494286c…`, measured by agent W, `win.md` line ~151). The stored pilot/R/M predictions ran on 1.3.0, so Experiment 1 must too, to compare with them. The pin also covers the existing `predict`.
- New `inek3/ecg/muse-glimmer-ecg-route.jinja`, the ECG serving template. It is Halo's template plus one optional request kwarg, `answer_route`. **Halo's shipped template is not touched** (tested byte-identical), so SFT and the general check keep it.
  - With `answer_route="user"` the generation prompt ends `<|start|>assistant to=user<|message|>`. That is byte-for-byte the prefix of the training render, so the model continues straight into `SR: …`.
  - Without the kwarg the two templates render identically. Tested: no kwarg, low, high, a tool prompt, and the probe render.
- `inek3/ecg/predict.py`:
  - `--answer-route user` adds the kwarg next to `reasoning_effort`. The run stops if a forced ECG reply still has a reasoning turn.
  - `--probe` is agent Q's independent per-class probe, design (b): assistant prefill `<NAME>:` with no trailing space, `continue_final_message`, one token, `logprob_token_ids` = the 8 yes/no ids, plus `top_logprobs: 20`.
  - The probe reader follows `glimmer_serving.yes_no_prob`: it reads the sampled token and its alternatives, counts each token string once, and skips missing logprobs.
  - In vLLM 0.32 source, column 0 of the token-id logprobs is always the sampled token, and every listed id comes back (`v1/worker/gpu/sample/logprob.py::compute_topk_scores`; `chat_completion/serving.py:1323-1328` `return_all`). `top_logprobs` is ignored when ids are given (`protocol.py:760-766`), so sending it is harmless.
- `inek3/modal/ecg_pipeline.py::predict_lora`: one base server, serving the ECG template, with the R and M adapters attached. The flags (`--enable-lora --max-loras 2 --max-lora-rank 64 --lora-modules …`) are the ones the general check already ran with these adapters on GPU.
  - **Before any pass it runs a 3-row smoke test:** forced route on M, probe on M, probe on base. `_smoke_check` stops the run if a forced reply has a reasoning turn or does not start with `SR:`, if any P(yes) is missing, or if a forced answer is longer than 120 tokens. A wrong template or probe shape therefore fails a few minutes after server start, not after 20 minutes of passes.
  - Each pass writes its own file, so one pass is never skipped as "done" by another.
- vLLM's `muse_glimmer` reasoning parser returns header-less output as `content` (`vllm/reasoning/muse_glimmer_reasoning_parser.py::extract_reasoning`, the `else` branch, read in the 0.32.0 sdist). So a forced `to=user` reply arrives as normal content with logprobs. Read in source, not yet seen on GPU.

**Command** (from the repo root, patch applied):
```bash
modal run --detach inek3/modal/ecg_pipeline.py::predict_lora \
  --rows /mnt/halo/ecg/pilot/val.jsonl --out-dir /mnt/halo/preds/r4-recipe \
  --loras "R=/mnt/halo/checkpoints/ecg-pilot-replay-lora/checkpoint-164,M=/mnt/halo/checkpoints/ecg-pilot-replay-mask-lora/checkpoint-164" \
  --passes "parity-R|R|--variant clean --limit 50 ; parity-M|M|--variant clean --limit 50 ; route-M|M|--variant clean --answer-route user ; route-R|R|--variant clean --answer-route user ; route-base|base|--variant clean --answer-route user ; route-M-ctrl|M|--variant clean --answer-route user --conditions blank,text_only ; high-M|M|--variant clean --limit 50 --reasoning-effort high ; high-base|base|--variant clean --limit 50 --reasoning-effort high ; probe-M|M|--variant clean --probe ; probe-R|R|--variant clean --probe ; probe-base|base|--variant clean --probe"
```
The 3-row smoke runs first by default (`--smoke-model M`). All passes except `high-*` run at predict.py's default effort, `low`, the effort the ECG rows were trained at. Tier 1 is the first eight passes. The two `high-*` passes (50 rows each) check that the effort kwarg reaches the template: their reasoning should be clearly longer than at low. They also give the first high-effort ECG reads. The three probe passes are tier 2 and can be dropped to save ~$2.

**Cost.** Modal B200 is $0.002081/s = $7.49/h (https://modal.com/pricing). Estimate: server start 3-4 min (general-check card), the two parity passes ~2 min, three 500-row route passes ~15-20 min (one earlier 1,000-row pass took ~20 min with its controls), probes ~15 min with prefix caching (Q's estimate was $2-4 for two models). Tier 1 ≈ 25-30 min ≈ $3-4; with probes ≈ 45 min ≈ $5.5-6. LoRA serving may be 20-50% slower than merged weights; budget $7 to be safe.

**Read-out** (local, free): run `inek3.ecg.evaluate` and `round4/recipe/a1_decision_metrics.py` with the new files added to `PRED_FILES`.
- **Mechanism check.** Forced-route R must match the existing R predictions closely (R already picks `=user` itself). A gap means the forced header is not rendering as trained. `predict.py` now also stops the run if a forced-route ECG reply carries a reasoning turn (the server is not serving the ECG route template), so a silent fall-back to free generation cannot happen (tested on CPU).
- **Parity.** Unmerged R on 50 clean rows should give the same answer as the merged-R predictions in ≥ 45/50 rows (R's answers are short, and the general check already served these adapters). M parity is noisier (it reasons, and base-like reasoning is not reproducible at T=0): ask for ≥ 95% agreement per statement. If parity fails, rerun with the merged checkpoints via the existing `predict` (+ ~$2 per extra server start).
- **Decision statistic.** Paired patient bootstrap of forced-route M minus forced-route R, on the same server and the same rows, with both unmerged. Do not compare against R's old merged numbers, which mix in serving differences.
- **Adopt "M + forced route"** if all of these hold:
  - forced-route M is within 0.03 of forced-route R on Jaccard (R's old value was 0.606), within 0.02 on superclass balanced accuracy, and within 0.4 bpm on HR MAE;
  - inline P(yes) is graded again (≥ 40% of values in (0.02, 0.98));
  - **M's known failure modes are gone.** The HR floor breaks: HR < 60 on at least 8% of clean rows (free M 0%, old R 13.6%, truth 20.4%), so SBRAD is possible again. STTC and CD sensitivity come within 0.05 of forced R (free M 0.09 and 0.19; old R 0.50 and 0.45).
- **Kill it** if forced-route M has Jaccard ≤ 0.55 (pilot level), or trails forced-route R by more than 0.05. Then the mask costs ECG skill itself. Go to Experiment 3.
- **In between** (M trails by 0.03-0.05): still adopt M for Gate 1, since the general check outweighs a few points of Jaccard, and R is BLOCKed. Queue Experiment 3 for Gate 2.
- **Base (fairness gate).** Fill the 2×2 below and apply the rule in "Is a forced answer channel fair?". Base free (low) is Jaccard 0.194, superclass balanced accuracy 0.537, HR MAE 15.1.
- **Also read.** `route-M-ctrl` tells the abstention agent what forced M says on blank input. The probes give the AUROC comparable with the literature (PULSE-7B, image-based, PTB-XL super AUC 82.4: https://arxiv.org/html/2410.19008 Table 3).

**First GPU test of a forced prefix in our stack.** The chat-template route and `continue_final_message` with an image have both only been checked on CPU. Look at 3 rows by hand before trusting the totals: the content must start `SR:` and `usage.completion_tokens` must be ~55-60.

**Interactions.** Abstention (blank rows) and rare-class fixes (SBRAD relabel, HYP) train into the same answer format, so they carry over to forced-route scoring unchanged. The probe numbers are the AUROC every other agent should quote.

### 2. Rerun the general check on M with more items before the full run — ~$8-10 [estimate: the n=115 run took 29-34 min on one B200, ≈ $4]

**Hypothesis.** M's "MITIGATE" (no drop found, most verdicts INCONCLUSIVE at n=115, one seed) holds with more power.

**Change.** Ege's harness v3, same command as the card `2026-12-09-pilot-replay-geneval.md`, on `ecg-pilot-replay-mask-lora/checkpoint-164`, with `--limit 300` (or 2 seeds) and BFCL weighted up, since tool use is the category R lost. Optionally add the harness's forced-route probe (`--force-prefix route`, text-only, never run on GPU) on BFCL to measure P(=user) at the turn start directly.

**Adopt** if no category shows a CLEAR or LARGE DROP. **Kill** (rethink the mask) if BFCL or math drops by more than 3 pt. This is needed whatever Experiment 1 says, so it can run in parallel. It is the forgetting agent's area; I list it because the recipe depends on it.

### 3. Fallback only: M plus a "stub analysis" turn on ECG rows — ~$15, ~2 h (train + merge + predict + general check)

Run this only if Experiment 1 kills "M + forced route", or if the team rejects a forced answer channel as the scoring condition.

**Hypothesis** [new, untested]. Give every ECG row a fixed one-sentence `reasoning_content` that contains no draft answer, e.g. `"Reading the 12-lead ECG directly."`. Free generation then opens `=self` (the base route, so tools are unharmed), writes the stub, and answers from the direct-read skill. No draft means nothing to copy, so inline P(yes) should stay graded. The base comparison then runs under plain free generation, which avoids the fairness question.

**Change.** `inek3/ecg/build_dataset.py::build_row`: the assistant message becomes `{"role": "assistant", "reasoning_content": STUB, "content": build_answer(...)}`. The template renders `<|start|>assistant to=self<|message|>STUB<|eom|><|start|>assistant to=user<|message|>SR: …<|eot|>`; replay rows already use `reasoning_content` the same way (`geneval/replay.py:431`). Train ECG rows at both `low` and `high` effort (half each) so the habit holds at the template default. The route mask becomes a no-op on these rows (they open with `=self`, not `=user` 76976); keep the env var anyway, it does no harm. Token cost: about 15 tokens per row [estimate, not tokenised].

**Adopt** if free-generation Jaccard ≥ 0.58 at both low and high effort, P(yes) is graded, and the general check shows no drop. **Kill** if the general check shows shorter reasoning or lower math scores: 17k rows of a ~15-token "analysis" may teach the model to stop thinking early everywhere. That is the same failure as `=user`, moved one step later.

### 4. Gate 2 at the earliest: a short 12SL-grounded analysis turn — ~$15 + build time

Only if Experiments 1 and 3 both fail, or as a writeup-oriented variant after Gate 1.

**Design.** `reasoning_content` written from the 12SL numbers only, never from 12SL statements: "Rate 61 bpm, regular. PR 146 ms, QRS 92 ms, QTc 436 ms, axis +18°." Numbers come from PTB-XL+ `12sl_features.csv` (CC BY 4.0): HR, QRS and QTc are present for all 17,084 train records with a superclass, PR for 15,702, axis for 17,083 (`a4_12sl_coverage.out`). About 40-50 tokens per row [estimate, not tokenised]. 12SL *statements* must stay out: 12SL says SBRAD on 2,699 train records and PTB-XL on 508, so a statement-based analysis would contradict its own target.

**Why not first.** (a) M shows the answer copies the analysis, so every misread number becomes a wrong label. (b) Inline P(yes) saturates; only the probe gives AUROC, and the probe is then off-distribution for a model trained to reason first (Q's note). (c) In the fetched literature, rationale-before-label SFT is about equal to label-only SFT. Distilling step-by-step, T5-Base, single-task rationale vs label-only: 88.88/43.50/61.37/63.00 vs 88.38/43.58/62.19/62.63 (https://ar5iv.labs.arxiv.org/html/2305.02301 Table 2). LLaVA-CoT gains sit in math and logic, not fine-grained perception: 46.8 with CoT training vs 48.0 direct (https://arxiv.org/html/2411.10440 Table 3). (d) The current SR-under-60 label convention would be written into the rows ("rate 55 bpm" next to "SBRAD: no"), which is the rare-class agent's open problem.

**Base reasoning as a source (STaR-style) is out.** Its rate claims have MAE 15.1 bpm vs 12SL (a constant 72 gives 12.4). "Irregular" is right about AFIB 7% of the time (12 of 179). "Wide QRS / bundle branch" is right 25% of the time against QRS ≥ 120 ms. "PR prolonged" is right 5% of the time (`a3_reasoning_grounding.out`). Filtering on the final answer does not fix this. STaR's authors note that binary, high-chance settings "yield many poor rationales" (https://arxiv.org/html/2203.14465 Sec. 6). A paid teacher is outside our no-spend rule. The competition rules do allow API teachers if they are documented and the outputs published (FAQ, 5 Dec, per review 19).

## Rejected options

**Hybrid: some ECG rows direct, some with an analysis turn (review 19, S2).** With the mask, free generation still opens `=self` (the base route, which the mask leaves alone). The model then writes the analysis style it learned and copies it into the answer, so free generation behaves like Option 2. Under the forced route it behaves like M. It gains nothing over Experiment 1 and keeps Option 2's risks. Without the mask, the direct rows teach `=user` again, and the tool drop returns (R). Not worth a run.

**R plus more tool rows.**

R's drop is a route choice, not lost skill. From the cards, R reasons on 64% of BFCL items (default) and 63% (low). If R's reasoning items score like base and its direct items score like the pilot (0% reasoning, BFCL 25.2/26.1): default 0.64×60.0 + 0.36×25.2 = 47.5 (measured 46.1); low 0.63×69.6 + 0.37×26.1 = 53.5 (measured 52.2). So the whole drop fits "R skips reasoning and calls on 36% of items" [inference from aggregates; the row files are on Modal, not local]. BFCL parse failures (no call at all) rose from 0.9% to 23.5%.

At full scale the pressure grows. 17,084 ECG rows each train `=user` at the turn start, against ~850 tool rows at a 25% replay share with 15% tools. Countering that needs a tool share we cannot test before Gate 1, and each test costs a full general check. The mask removes the `=user` label on image rows at zero data cost, and M's BFCL held (58.3 → 58.3 default; 66.1 → 62.6 low). Only revisit this if Experiment 2 shows the mask itself hurts.

## Is a forced answer channel fair? Recommendation: same forced command for both, a 2×2, and a hard threshold

**The 2×2 to report** (clean fold 9, low effort; free numbers measured, forced from Experiment 1; base over 3 seeds in the final eval):

| | Free generation | Forced answer channel |
|---|---|---|
| Base | Jaccard 0.194, sup. bal. acc 0.537, HR MAE 15.1 (measured) | Experiment 1 |
| M | Jaccard 0.534, sup. bal. acc 0.619, HR MAE 4.92 (measured) | Experiment 1 |

**Rule.** Claim the headline gain as forced M against **max(base free, base forced)**, per metric. A judge then cannot say forcing handicapped base.
- If base forced is at most 0.03 below base free on Jaccard and on superclass balanced accuracy: lead with the forced command and show the 2×2.
- If base forced falls more than 0.03 below base free on either: do not lead with the forced condition alone. Report free and forced with equal weight, say plainly that forcing hurts base, and escalate Experiment 3 (stub analysis). Experiment 3 aims at R-level reads under plain free generation, with no template kwarg.


- **Legal.** The jury runs our eval command "as written" on base and on ours (J1, J3 in `r2-rules.md`), so a per-request kwarg in that command is part of the condition, and base gets the same.
- **What base loses** [hypothesis until Experiment 1]. Probably little:
  - Base's free low-effort read is weak (Jaccard 0.194, HR MAE 15.1), and its reasoning's measurement claims are mostly wrong (above).
  - Chain-of-thought tends to hurt visual perception. Fine-grained visual classification, answer-only vs CoT: Qwen2-VL-7B 61.2 vs 57.8 (https://arxiv.org/html/2601.06993v1 Table 1). Medical VQA: CoT is below direct for all 7 models, e.g. Lingshu-7B by 8.54 points (https://arxiv.org/html/2603.06665 Table 1). Facial recognition: GPT-4o 64.0 → 51.2 with CoT (https://arxiv.org/html/2410.21333 Table 2).
  - Outside math and symbolic tasks, CoT barely helps: 56.8 vs 56.1 averaged (https://arxiv.org/html/2409.12183 Sec. 3).
  - Experiment 1 measures it directly.
- **Why it is also the better metric.** Under the forced channel, P(yes) is read in the trained format and stays graded, so AUROC is valid. Under free generation, every reasoning model (base, M) is saturated, and its AUROC is not comparable (`a1_decision_metrics.out`: base 0.3% graded, M 2.8%).
- **Writeup (25 pts).** Lead with the forced command for both models, state it plainly, and add a second table with free generation for both. If base drops a lot when forced, give both tables equal weight.
- **Usefulness (20 pts).** A demo user in free chat gets M's reasoning path, which reads worse (Jaccard 0.534). The demo client should send `answer_route: "user"` when an ECG image is attached. That is a per-request setting; it must not go into the server's `--default-chat-template-kwargs` (vLLM 0.32 has that flag, `entrypoints/launchers/cli_args.py:104`), because the jury's general check runs through the same launch line.

## Evidence

All counts are on PTB-XL fold 9 (n = 500 records, clean unless noted), from the team's existing predictions, at the effort they were made with (low). Analysis scripts run with `python3 -I`; the patch test `tests/t1_patch_cpu.py` runs without `-I`, because jinja2 sits in the user site-packages (it reads only team files, nothing downloaded). Outputs sit next to the scripts in `round4/recipe/`.

### A. Effort of the existing predictions
- `predict.py:165` defaults `--reasoning-effort` to `"low"`; `predict.py:207` sends it as `chat_template_kwargs`. The R/M command in `2026-12-09-pilot-replay-ecg-eval.md` passes no effort flag. The card's "default effort" therefore almost certainly means low. Review 19 (B2) reached the same reading. It rests on the code path, not on the outputs (see "What I could not check").

### B. Saturation and decision-only metrics (`a1_decision_metrics.out`)
| | P(yes) in (0.02, 0.98) | Jaccard | Superclass bal. acc | Rhythm bal. acc | HR MAE |
|---|---|---|---|---|---|
| base | 0.003 | 0.194 | 0.537 | 0.589 | 15.10 |
| pilot | 0.520 | 0.546 | 0.645 | 0.565 | 4.04 |
| R | 0.495 | 0.606 | 0.688 | 0.606 | 3.56 |
| M | 0.028 | 0.534 | 0.619 | 0.642 | 4.92 |

Paired patient bootstrap, M − R, clean: Jaccard −0.072 [−0.111, −0.035]; superclass balanced accuracy −0.069 [−0.091, −0.048]; rhythm balanced accuracy +0.036 [−0.010, +0.082]; HR MAE +1.36 [+0.99, +1.73]. Photo: −0.053, −0.052, +0.042 [+0.005, +0.079], +1.19. M's rhythm gain is STACH (balanced accuracy 0.90 vs 0.71). It loses AFIB (0.53 vs 0.60), STTC (0.54 vs 0.69) and CD (0.57 vs 0.68).

### C. What M writes and whether its answer follows (`a2_m_reasoning.out`, `a3b_hr_floor.out`)
- Every reasoning opens with a verbatim echo of the instruction (500/500). Base also echoes it, plus the statement list (500/500). The median length is 884 characters.
- The final answer is in the exact trained format in 498/500 rows, so it is not off-distribution in format. Its content is a copy:
  - Statement agreement with the draft (clean), where the draft decides: SR 495/496, AFIB 497/498, STACH 497/497, SBRAD 496/497, NORM 489/493, MI 493/495, STTC 493/493, CD 485/486, HYP 487/487. Photo is the same (SR 490/490, NORM 479/485). A first, looser regex gave NORM 362/459. I printed the disagreeing rows: it had read "NORM: looks normal, no ST changes, normal QRS. Yes." as no. The segment rule now in `draft_decisions` fixes this.
  - The final HR equals the last stated rate in 496/499 rows.
- **Heart rate floor at 60.**
  - M's final HR is exactly 60 in 39.8% of rows (R 14.0%; truth in [58, 62] 12.0%).
  - On clean rows the minimum is 60: 0 of 500 rows below 60, against R 13.6% and truth 20.4%.
  - For true HR < 60 (n = 102): M averages 60.0, R 56.2, truth 53.8 (MAE 6.17 vs 2.96).
  - SBRAD yes: M 1, R 0. (The SR-under-60 label conflict keeps R at 0 too.)
- **STACH.** M says yes 55 times: 16 true positives and 39 false. The false positives have a true HR median of 97 (85% ≥ 90). In 42% of M's STACH-yes rows, M's own stated HR is ≤ 100; that is never the case for R. One draft reads "100 is not tachycardia … So no", while other rows call it yes.
- **Missing findings.** Wide QRS, bundle branch, PR or axis: 0 mentions in M's reasoning (`a3_reasoning_grounding.out`). M's reasoning asserts "no ST change / normal ST" in 341 rows, 65 of them STTC-positive. STTC yes appears 16 times in M against 127 positives.

### D. Is base's own reasoning usable? (`a3_reasoning_grounding.out`; claims found by regex after removing the echoed prompt)
| Claim in base reasoning | Claims | Reference positives | Precision | Recall |
|---|---|---|---|---|
| rate < 60 vs 12SL HR < 60 | 145 | 102 | 0.34 | 0.48 |
| rate > 100 vs 12SL HR > 100 | 1 | 29 | 1.00 | 0.03 |
| "irregular" vs AFIB | 179 | 30 | 0.07 | 0.40 |
| wide QRS / BBB vs QRS ≥ 120 ms | 52 | 38 | 0.25 | 0.34 |
| PR prolonged vs PR > 200 ms | 19 | 43 | 0.05 | 0.02 |
| left axis deviation vs axis < −30° | 29 | 57 | 0.55 | 0.28 |
| LVH / hypertrophy vs HYP | 468 | 64 | 0.13 | 0.98 |
| T inversion / ST depression vs STTC | 380 | 127 | 0.28 | 0.85 |
| pathologic Q vs MI | 27 | 122 | 0.52 | 0.11 |

The stated rate has MAE 15.06 bpm and correlation 0.44 with 12SL. M's reasoning rate is much better (MAE 4.90, correlation 0.93), so SFT taught rate reading, but M's reasoning never goes below 60. The regexes are crude, and hedged mentions ("LVH?") count as claims. The table supports "not a faithful source", not exact rates.

### E. General check (from the cards; row files not local)
- R BFCL: 60.0 → 46.1 at default, 69.6 → 52.2 at low. Reasoning share 0.64 / 0.63. Calls per item 0.87 → 0.59. Parse failures 0.9% → 23.5% (`pr-g1-R/compare_base_default_lora_default.md`).
- M BFCL: 58.3 → 58.3 at default, 66.1 → 62.6 at low. Reasoning share 0.95 / 0.96.
- Pilot BFCL: 59.1 → 25.2 at 0% reasoning (`2026-12-09-pilot-replay-geneval/summary.txt`).

### F. Literature (full list with tables in `round4/recipe/lit/literature.md`)

A fetcher subagent pulled these pages. I re-fetched the three that carry the argument myself and confirmed the numbers: Distilling step-by-step Table 2, the medical VQA Table 1 ("Better Eyes, Better Thoughts: Why Vision Chain-of-Thought Fails in Medicine": Lingshu-7B direct 70.41 vs CoT 61.87, Qwen3VL-8B 62.43 vs 59.10), and PULSE Table 3 (82.4 / 74.8). The rest are as the subagent extracted them. It flagged one conflict: GEM's table lists PULSE at 83.4 AUC.

- PULSE trains mostly direct labels; step-wise reasoning data is future work (https://arxiv.org/html/2410.19008 Sec. 4.6). PULSE-7B, image-based, PTB-XL super: AUC 82.4, F1 74.8 (Table 3).
- GEM builds grounded rationales from machine measurements plus the true report, written by GPT-4o (https://arxiv.org/html/2503.06073 Sec. 4.1). It has no ablation of rationale vs none.
- For classification, no-thinking RFT beats thinking RFT: Qwen2-VL-2B, 11 datasets, 84.39 vs 81.25 (https://arxiv.org/html/2503.16188v6 Table 5).

## What I could not check
- Anything on GPU: forced-route behaviour, `continue_final_message` with an image, `logprob_token_ids` on the chat endpoint, LoRA vs merged parity. The template change is tested on CPU by string identity only. No local `tokenizers` install (disk), so token ids rely on Q's `q1_probe_design.out`, which shows the same tail tokenising as `<|start|>`, `assistant`, ` to`, `=user`, `<|message|>`.
- R's BFCL rows split by reasoning (row files are on Modal). The split above is inferred from aggregates.
- Base at `high` effort on ECG. No ECG prediction at high exists for any model.
- That the existing predictions really ran at low. The evidence is the code default plus a command with no effort flag. `prompt_tokens` (4,214) cannot tell low from high, since the system line has the same length either way. Alp's OpenRouter baseline used a different prompt (`exp/ecg-baseline/probe.py:58`), so its reasoning lengths are not a reference. The `high-*` passes in Experiment 1 settle it.
- Seed noise for M vs R: one training run each.
- Whether the jury's general check includes image prompts (it would see M reason on them, as base does).

## Open questions for the team
1. Will the team accept a forced answer channel in the ECG eval command, given that base gets the same? If not, Experiment 3 replaces Experiment 1 as the decider and costs ~$15.
2. Should the demo send `answer_route: "user"` whenever an ECG image is attached? I recommend yes.
3. Experiment 1 should run before 21:00 so Gate 1 can use it: about 30 min of wall time plus 10 min to score.

## Recommended Gate 1 recipe, and the cheapest run that would change it

**Recipe.** Arm M's training recipe at 2016×1568 (arm A at 1344×1008 lost 0.083 Jaccard to R, per its card): 25% self-replay, route mask on (`finetune.command` sets `HALO_MASK_TURN_START_ROUTE=76976`), answer-only ECG targets at low effort, plus whatever abstention and rare-class rows the other agents add. Score ECG with `--answer-route user` at low effort, for base and for us. Report the 2×2 (base and M, free and forced) and claim the gain against the stronger base mode. If forced base falls more than 0.03 below free base, give both conditions equal weight and escalate Experiment 3. The demo sends `answer_route: "user"` per request when an ECG image is attached; the writeup calls this "direct reading mode".

**Cheapest run that would change it.** Tier 1 of Experiment 1, about $3-4 on one B200. If forced-route M trails forced-route R by more than 0.05 Jaccard, the recipe becomes Experiment 3 (M plus a stub analysis turn, ~$15) for Gate 2. Meanwhile the Gate 1 choice stays M, because R fails the general check on tools.
