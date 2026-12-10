# r4-scale (agent S): the full run, forgetting at scale, and post-SFT tricks

Revised first cut, 9 Dec 2026 ~04:25 TR (system clock). Scripts and outputs: `round4/scale/`. Notes: `supervision/agent-notes/r4-scale.md`.
Nothing was launched. No money was spent.

## 10-line answer

1. Keep the recipe's numbers: LoRA r64, α128, lr 1e-4, cosine, effective batch 16, 1.0 epoch, `max_length` 8192, all 7 LM linear layers. The literature puts lr 1e-4 at α = 2r at the low, safe end. Every change on my list is mechanical (seed, explicit dropout, checkpoints, eval split, paths).
2. 1.0 epoch, not 1.5. One epoch is already ~1,455 steps, 8.9× the pilot. Forgetting grows with training length (Biderman et al.). The extra $27 buys more from better targets than from repeats.
3. Replay: keep 25% of rows, but **generate ~5,800 fresh replay rows (`--n 6000` = rows kept, ~$5)**. Do not repeat the 666 pilot rows ~8.7 times. On Glimmer every row weighs the same in the loss (code read, below), so 25% of rows is 25% of the gradient at any scale.
4. Vision tower and projector LoRA: no. vLLM 0.32 ignores them unless the weights are merged (A13). With adapters Halo freezes the base anyway.
5. Safety net: kill gates at 1/8 and 1/2 epoch (BFCL calls per item plus reasoning share, ~$4 and ~45 min each; by 1/2 epoch the run has used ~82% of its cosine lr integral). After the run, pick between the final adapter and a scaled copy (s = 0.85, WiSE-FT style) on BFCL and a 200-row fold-9 check. Then run the full general check on the pick only.
6. Do not average checkpoints. PEFT's exact `cat` method makes a rank-128+ adapter. Our own launch line could serve that, but how the jury serves the general check is unknown (`r2-rules.md:70`), so rank > 64 is a risk we should not take. The `linear` method is "a very rough approximation" (PEFT docs).
7. Best cheap accuracy lever in my area: numeric **measurement lines before the class lines** (QRS duration and axis for CD, with heart rate first): R misses 13 of 34 wide-QRS CD records; ~16 tokens a row; CPU-tested patches ready (`measurement-lines-on-rare.patch` applies after L's diff); best run as L's L-HR arm ("L-meas") at no extra cost, and never ahead of the Gate 1 critical path; the AFIB part is descriptive only.
8. Post-SFT ranking: (a) offline GRPO with a label reward, only after Gate 2 and only for the White Circle partner prize (~$25, ~3 h GPU plus a day of work; accuracy gain likely ≤1 pt: ECG-R1 gets +0.96 pt from RL over SFT); (b) rejection-sampled analysis turns, only if option 2 wins (~$7 on 2k images); (c) DPO: no; (d) merging: alpha scaling only.
9. ECG MLLMs that set the state of the art (PULSE, GEM, ECG-R1) trained on ~1.16M+ instruction rows. They fully fine-tuned the LLM and projector with the vision encoder frozen, used several ECG layouts and ~1:1 augmented images, and ran 1–3 epochs. We cannot match their scale. Their two cheap tricks are measurement-grounded targets (item 7) and layout/augmentation diversity (agent A's area). W owns their numbers.
10. Not checked on GPU: the per-row loss weighting, a fold-9 `test` split loaded from `save_to_disk`, and whether adapter scaling buys back BFCL at a small ECG cost. Each needs a few dollars or a 2-step dry run.

---

## Ranked experiments (four)

### E1. Full-run prerequisites: fresh replay rows + a 2-step dry run of the exact config (must do, ~$5.5)

- **Hypothesis.** The full run fails or forgets for mundane reasons: a new loader path, a reused replay pool, an eval split that re-splits. A dry run on the exact files catches these for cents.
- **Exact change.**
  1. Generate replay rows: `modal_geneval.py::replay --run-id replay-full --n 6000 --max-length 8192`, same default mix. `--n` is the number of rows to **keep** (`replay.py:662`); the script drafts spares itself (p1: 1,171 drafts for 900 kept). 5,822 rows are needed (`s2_scale_math.out`), and 6,000 leaves a ~3% buffer. With L's oversampling, use `--n 6900` (6,300–6,700 needed).
     - The tool pool is 1,893 hermes rows (`replay.py:82-85`), so tool rows can be at most ~33% of the replay without repeats. This limits Alp's option 3 ("more tool rows").
     - The MCQ slice still needs the licence call (ARC is CC-BY-SA-4.0, OBQA has none: `replay.py:86-97`).
  2. Write the config from the diff below.
  3. Repeat Umut's 2-step dry run (card `2026-12-09-u02-launcher-dry-run`) on the exact dataset and config, into a throwaway `output_dir`. Check the log lines in Umut's handoff §3: `Filtered out 0/N`, trainable parameters 383,385,600, the mask log line if M, and a non-empty eval split of the expected size.
- **Cost.** Replay ~$4.6, ~40 min for 5,822 kept rows (~$5.3 for 6,900) (`s2_scale_math.py`: 900 rows took 288 s of generation plus ~6 min load, from the p1 card). Dry run ~$1.5, ~12 min: ~8 min of tokenisation on 23k rows (Umut's handoff: 54 s per 2,666 rows) plus start-up.
- **Adopt** if the dry run shows all the expected lines. **Kill/fix** on any mismatch, before the $53 launch.
- **Interactions.** Abstain rows (agent A) and relabels and oversampling (agent L) change N and the class mix.
  - L's oversampling plan adds +1,416 to +2,528 ECG rows (`r4-rare` notes). At 25% replay that is ~25,200–26,700 rows: ~1,580–1,670 steps, ~7.7–8.2 h, ~$58–61 for 1.0 epoch, and ~6,300–6,700 replay rows to generate.
  - Recompute `s2_scale_math.py` and `save_steps` (1/8 epoch) from the final N.

### E2. Measurement lines before the class lines (a secondary lever; best merged into agent L's L-HR arm, ~$0 extra; must not delay Gate 1)

- **Priority (review 22 S1).** E2 is a secondary lever. It must not delay the Gate 1 critical path: G's Exp 1, L's relabel and oversampling, A's abstain rows. If it cannot report before 21:00 TR, the full run goes without it; after Gate 1 it could only enter through a second full run, which the budget does not allow.
- **Merge it with L's L-HR arm.** L's E4 already plans two pilot arms, L (rate labels + oversampling) and L-HR (the same plus HR as the first line, `research/deep/r4-rare.md` E4). This patch also puts HR first, inside the measurement block.
  - So run **L-meas = L + `--measurement-lines`** in place of L-HR. Same price as L-HR, and it saves my separate R + lines arm (~$9).
  - The cost: HR-first and the QRS/axis lines are confounded in one arm. They target different classes (HR: STACH/SBRAD; QRS/axis: CD), so read them by class [hypothesis].
  - If L's E4 is not approved, fall back to the stand-alone R + lines vs R arm below.
- **Guards that must change if E2 ships.** The answer then opens with `Heart rate:`, not `SR:`.
  - G's smoke check (`round4/recipe/patch/b/inek3/modal/ecg_pipeline.py:222`, `_smoke_check`) stops on a forced reply that does not start with `SR:`. Change it to `startswith(("SR:", "Heart rate:"))`. Its 120-token cap still holds: ~59 + ~16 tokens.
  - Agent A's first-token abstention score already compares `Unread` with `Heart` (60207) as well as `SR` (19663) (`supervision/agent-notes/r4-abstain.md`, 04:01).
  - Q's probe (b) self-check on SR (`r3-ecg-quality.md:143`) needs the same review.
  - Class lines conditioned on generated measurement lines may saturate inline P(yes) for rate- and P-dependent classes and pass measurement errors into labels. The decision-only adopt rule and the QRS-MAE kill rule below are the guards.

- **Hypothesis.** Make the model write the numeric measurements that define CD before it writes the class lines: QRS duration (≥ 120 ms means a bundle branch block) and QRS axis (fascicular blocks). Decoding is autoregressive, so the CD line is then conditioned on its evidence.
  - The mechanism is plausible because R already reads one number well: HR MAE 3.56 bpm.
  - Target: raise CD sensitivity (R .45, M .19, arm A .13).
- **What it will not do.**
  - STACH: R's STACH line already follows its own heart rate, 24 of 24 (agent L, `supervision/agent-notes/r4-rare.md`). The STACH errors come from the AFIB-vs-sinus call.
  - AFIB: the `P waves` line is close to restating the AFIB label (P absent on 1,127 of 1,159 AFIB training records and on 320 others; `s4_test_measurement_patch.out`). Nothing shows the model reads P absence better than it reads AFIB. Agent L found that R calls AFIB mostly when the rate is fast (1/18 under 90 bpm vs 6/12 at ≥ 90), while RR irregularity separates AFIB at AUROC 0.953. Keep the P line as a descriptive readout and report AFIB descriptively.
  - SBRAD and HYP: not at all (label convention; no global voltage measurement).
- **There is room for it** (measured, `round4/scale/s3_room_for_e2.py`, R's fold-9 clean predictions, 12SL measurements):

  | Class (positives in the 500) | Slice by the measurement | R says yes | pilot | M |
  |---|---|---|---|---|
  | AFIB (30) | no P waves (28) | **6/28** | 6/28 | 1/28 |
  | AFIB negatives | no P waves (10) | 5/10 | 3/10 | 1/10 |
  | CD (110) | QRS ≥ 120 ms (34) | 21/34 | 11/34 | 11/34 |
  | CD (110) | QRS < 120 ms (76) | 28/76 | 22/76 | 10/76 |
  | STACH (18) | HR > 100 (18) | 8/18 | 2/18 | 16/18 |
  | STACH negatives | HR > 100 (12) | 1/12 | 3/12 | 9/12 |
  | SBRAD (17) | HR < 60 (16) | 0/16 | 0/16 | 0/16 |

  - R misses 22 of 28 P-absent AFIB records. A `P waves: absent` line would help only if the model can see P absence when it cannot see AFIB. That is untested, so AFIB stays a descriptive readout. Note also the 10 P-absent non-AFIB records (diagnoses not checked).
  - R misses 13 of 34 wide-QRS CD records. Narrow-QRS CD (76, e.g. fascicular blocks and AV block) needs the axis or PR, not the QRS width.
  - SBRAD is 0 everywhere because of the SR-under-60 label conflict (86 negatives under 60 bpm). Measurement lines cannot fix that; agent L's relabel can.
- **Evidence for the signal** (measured, `round4/scale/s1_aux_signal.py`, 12SL global features, Alp's labels, folds 1–8, n = 17,418; fold 9 replicates). Univariate AUROC; below 0.5 means "lower value = class":

  | Measurement | AFIB | STACH | SBRAD | CD | HYP | MI |
  |---|---|---|---|---|---|---|
  | `P_Found_Global` | **0.031** | .521 | .544 | .477 | .477 | .478 |
  | `HR_Ventr_Global` | .734 | **.976** | **.028** | .554 | .561 | .542 |
  | `QRS_Dur_Global` | .541 | .372 | .548 | **.780** | .631 | .597 |
  | \|R axis − 30°\| | .569 | .549 | .469 | **.748** | .522 | .635 |
  | `PR_Int_Global` (missing on 9.3%) | .646 | .419 | .559 | .643 | .594 | .600 |

  HYP has no strong global measurement (best .63). Its criteria are voltage criteria, which 12SL's global set does not hold. So do not expect HYP to move.
- **Exact change for the pilot arm: rewrite the existing rows, do not rebuild.** The pilot's photo renders are unseeded (pilot and arm A cards), so a rebuild would change the images. `round4/scale/s5_rewrite_rows.py --rows <train|val>.jsonl --features 12sl_features.csv --out <...>-meas.jsonl` keeps every image path and replaces only the question and answer.
  - The val rows need it too: `predict.py` takes the question from the row (`predict.py:89-97`).
  - Rows without all three measurements are dropped and counted: 1 of 17,084 training records, none in folds 9–10.
  - Self-test: 3,000 rows rewritten, image part unchanged, both parsers round-trip (`s5_rewrite_rows.out`).
  - It also holds the parser for the new lines (`parse_measurements`: P line, QRS ms, axis deg) that the kill criteria and an `evaluate.py` extension need.
- **Exact change for the full run: `round4/scale/measurement-lines.patch`** (against dbe1ceff `inek3/ecg/{labels,report,build_dataset}.py`).
  - It adds `build_dataset.py --measurement-lines`, which reads `HR_Ventr`, `P_Found`, `QRS_Dur` and `R_AxisFrontal` from the 12SL table already passed as `--heart-rates`.
  - The answer opens with `Heart rate: N bpm` / `P waves: present|absent` / `QRS duration: N ms` / `QRS axis: N deg`. The nine statement lines and `\boxed{}` follow unchanged. The question asks for the measurements first.
  - PR is left out (missing on 9.3% of records).
  - **CPU-tested** (`round4/scale/s4_test_measurement_patch.py`, `.out`):
    - With the flag off, question and answers are byte-identical to dbe1ceff on all 21,388 labelled records.
    - With the flag on, `parse_answer` recovers every statement, HR and boxed set on 21,387 of 21,387 records.
    - `predict.resolve_statement_probs` (dbe1ceff, unchanged) still finds every statement's yes/no token.
    - Coverage is 17,083/17,084 records on folds 1–8, all of folds 9 and 10.
  - The parser needs no change: `STATEMENT_LINE` only matches `<NAME>: yes|no`, and the heart rate is read anywhere.
  - `evaluate.py` should add MAE on QRS and axis and accuracy on the P line, using `s5_rewrite_rows.parse_measurements`. Not wired in yet.
  - Agent L's patch (`round4/rare/r4-rare-patch.diff`) also edits `labels.py` and `build_dataset.py`. Checked on a fresh dbe1ceff copy:
    - With L's patch applied first, `measurement-lines.patch` fails on `build_dataset.py` (5/5 hunks).
    - So I wrote **`round4/scale/measurement-lines-on-rare.patch`**, rebased on L's tree. The measurement filter runs after L's rate filter and before oversampling, and the `measurements` dict rides along with L's `rate_rhythms`.
    - On the L + mine tree: the team and L tests pass 43/43 (`python3 -m unittest`; `-I` breaks the local `requests` import in both trees). The S4 checks re-run as `s6_test_on_rare.py`: flag off identical on 21,388 records, round trip 21,387/21,387 (`s6_test_on_rare.out`).
    - **Apply order: L's diff, then `measurement-lines-on-rare.patch`.** Use `measurement-lines.patch` only on a tree without L's patch.
  - The eval prompt changes for base too: same command for both models.
  - If G's option 2 wins, the same facts become the templated analysis turn (G's source (a)). Then this experiment is the "inside the answer" placement and G's is the "analysis turn" placement. Run one arm per placement, not both on their own.
- **Stand-alone fallback (only if L's E4 is not run). Control: R + lines vs R.** R is the best ECG reader, and M's reasoning-first answers would confound where the lines act. Same 2,000 rows and images (rewritten by `s5`), same replay rows, seed 42 and config. Compare against R's stored predictions, with the VLLM image pinned as agent G's patch does. If the Gate 1 recipe is M or option 2, the lines carry over unchanged.
  - Inline AUROC is not comparable between R and R + lines, because the class lines sit after different text. The adopt rule uses decisions only.
- **Cost.** ~$6.5 and ~50 min train, ~$2.5 and ~30 min merge plus predict (cards), plus a CPU rebuild of the 2,000 rows. Tokens: about 5.4 tokens per line, measured from R's 59-token target of 11 lines. The net 3 new lines are ~16 tokens per row, +0.4% of a 4,273-token row.
- **Adopt** if, on fold 9 clean, all of these hold:
  - paired Jaccard Δ CI lower bound > −0.02;
  - CD: more paired flips no→yes on CD positives than yes→no, with no rise in CD false positives over +10 of 390;
  - HR MAE within +0.3 bpm.
  - Report AFIB descriptively. There are only 30 positives, so +0.10 is 3 records.
- **Kill** if the Jaccard Δ CI is entirely below 0, or QRS duration MAE is > 25 ms (parsed with `s5_rewrite_rows.parse_measurements`). A QRS line that is often wrong would drag the CD line.
- **Interactions.** Agent G (option 2, target format), agent L (HR first, label rules), and `predict.py`'s inline P(yes) reader. With answer-only targets, the class lines still sit at fixed positions, so the reader works if it searches by line name. Check this.

### E3. Kill gates and checkpoint/scale selection in the full run (~$13 total, ~3 h of side GPU)

- **Hypothesis.** The 2k-row result (R and M) predicts the 17k-row result on general ability only to first order. Forgetting grows with training length (Biderman et al., below). A cheap probe at ~pilot scale and a final choice between the full adapter and a scaled copy keep a bad run from shipping.
- **Protocol.**
  1. **During training (free):** `save_steps = eval_steps = 181` (1/8 epoch), `save_total_limit: 9`. The in-run eval split is ECG rows only (see the config diff). Do not present the eval-loss curve over checkpoints as a data-scale curve. The lr is not annealed at the early checkpoints, so data and lr schedule are confounded.
  2. **Kill gate at checkpoint-181 (~1 h in, ~$7 spent; the probe costs ~$4 and ~45 min on a second B200).**
     - Serving: the general leg serves the adapter by `--lora-modules` (harness v3). For the ECG leg, use G's `predict_lora` (`round4/recipe/patch`), which serves our LM-only LoRA unmerged (`--enable-lora --max-lora-rank 64`; `FT-PIPELINE.md:507`). That skips the 6–25 min CPU merge and the 60 GB Volume copy.
       - This holds once G's Exp 1 has verified unmerged-vs-merged parity. Until then, fall back to merge then predict (`inek3/modal/ecg_pipeline.py:9-12`; 6 min on the arm A card, ~25 min on the R/M ECG-eval card).
     - **Under recipe M, the ECG leg runs with `--answer-route user`** (G's forced route). Otherwise it measures M's free-generation reasoning path, not the path we serve.
     - Run harness v3 on **BFCL only**, `--limit 115`, default effort. Also run the ECG predict at low effort with `--limit 200` on the fold-9 clean split (`predict.py:168`).
     - **Stop the run** if BFCL calls per item < 0.85 (base 0.97, R 0.63), or the BFCL reasoning share < 0.85 (base 0.97, R 0.64, M 0.95). Both are strong signals at n = 115, unlike the accuracy deltas (base varies up to 3.5 pt between servers).
     - These thresholds are calibrated on M. Under recipe R, the 2k adapter already sits at 0.63/0.64, so this gate fires by construction. Under R the gate becomes: stop if checkpoint-181 is below R-2k's 0.63 calls per item. R as a recipe already fails the general check (BLOCK), which is the team's call at Gate 1.
     - Remember that checkpoint-181 is not annealed (cosine lr still near peak), so its ECG numbers will be below the final ones. Use them only to catch collapse (Jaccard < 0.45).
  3. **Repeat at checkpoint-724 (1/2 epoch), always.** Under the cosine schedule, the lr integral reaches ~25% of the run's total by 1/8 epoch (2.2× the whole pilot run's integral) and ~82% by 1/2 (cosine arithmetic, warmup ignored). So 1/2 epoch is where drift from scale shows, with ~$26 still unspent. Same probe and thresholds, ~$4.
  4. **After the run (~$5, ~1.5 h):** candidates are the final adapter at s = 1.0 and s = 0.85 (`geneval/scale_adapter.py`, which edits only `lora_alpha`, so the rank stays 64).
     - General leg: serve both adapters with `--max-loras 2` and run BFCL + IFEval at n = 115.
     - ECG leg: run `scale_adapter.py`, then serve the scaled copy through `predict_lora` (vLLM reads `lora_alpha` from `adapter_config.json`), with `--limit 200` and, under M, `--answer-route user`. Without Exp 1's parity check, merge the scaled copy on CPU first (6–25 min) and confirm on the merge log that it read the scaled `lora_alpha`.
     - Choose s = 1.0 unless it has a CLEAR/LARGE DROP that s = 0.85 removes, and s = 0.85 loses < 0.02 Jaccard.
     - Then run the full general check (all benches, more items or seeds) on the pick only. Picking among many candidates on n = 115 would select noise.
- **Reproducibility.** The final checkpoint is what `finetune.command` reproduces. A scaled adapter needs `scale_adapter.py --scale s` appended to the command and stated in the manifest. Whether the jury accepts a two-step command is open (`r2-rules.md:135-136` recommends a plain `halo launch sft` line). An intermediate checkpoint-K is also reproduced by the same command as a save, but it must be named in the manifest.
- **Adopt** the protocol as written. **Kill** E3's scaling step if s = 0.85 costs ≥ 0.02 Jaccard without a measured general-check gain.
- **Interactions.** Agent W (gate thresholds, eval command) and r3's F discriminating run. That run already designs scaled-adapter legs on the 2k adapters; if it runs before the full run, it tells us whether scaling helps at all.

### E4. Offline GRPO with a label reward (stage 2, after Gate 2 only, ~$25; mainly for the White Circle partner prize)

- **Hypothesis.** A short RL stage on the SFT model, with reward = Jaccard + rhythm-line accuracy + an HR band, sharpens decisions slightly. If a White Circle term is in the scoring config, the run also makes the entry eligible for the WC partner prize ("post-trained a model with Halo, with White Circle scoring its RL trajectories"; `halo run score-offline-grpo` qualifies: `r2-rules.md:229`).
- **Expected accuracy gain: small.** ECG-R1 (Qwen3-VL-8B; full SFT, then DAPO on 3,948 samples, lr 1e-6) gains +0.96 pt diagnosis accuracy over its own SFT model (79.33 → 80.29, Table 1). With the GLM-5 judge the gain is +0.22 (Table 4). Both are on ECG-Grounding, not PTB-XL (https://arxiv.org/html/2602.04279).
  - The big RL gains in the literature come without a prior SFT stage and on tiny data: Visual-RFT +24.3% in one-shot classification (https://arxiv.org/abs/2503.01785), MedVLM-R1 55→78% from ~600 VQA samples (https://arxiv.org/abs/2502.19634). Chu et al. say SFT is still needed first to fix the output format (https://arxiv.org/abs/2501.17161).
- **Halo support at dbe1ceff.**
  - Offline GRPO has an image path (`scripts/training/grpo/offline.py:150-166`). It refuses the effort and tools template columns on image data (`offline.py:162-166`); a system-message effort line renders the same (SUMMARY-R3 §3).
  - Halo's built-in accuracy term is an exact string match on the last `\boxed{}` (`halo/rewards/graders/verifiable.py:53-75`), so our multi-label reward must be written into the `rewards` column by our own script. `WhiteCircleTerm` (`halo/rewards/terms.py:444-480`) is a text-only policy check; WC never sees the image.
  - Halo will not start a run from an adapter directory (`halo/model_loading/checkpoint_coverage.py:101-118`). Stage 2 starts from the merged SFT model. To submit one adapter on base Glimmer, fold ΔSFT + ΔRL by concatenating ranks (exact; rank 128). Our own launch line can set `--max-lora-rank 128`, but the general check's serving is unknown (`r2-rules.md:70`): the same risk as in answer item 6.
  - The route mask does not reach offline GRPO. It runs in the SFT collator (`halo/data/completion_spans.py:410`), while the offline loss builds labels with `completion_labels` (`halo/trainers/grpo/offline/pipeline_loss.py:68`).
    - [hypothesis] A route token shared by every completion of a group gets a near-zero net push, because group-normalised advantages sum to about zero. So stage 2 should not re-teach `=user`.
    - Stage 2 has no replay rows. **Risk to the general check: moderate.** Re-run the general check after it (~$4).
  - White Circle key: the jury uses "our own keys for partner services, White Circle included" on rerun (`sources/notion/discord-faq.md:70`). For our own training run we need our own `WHITECIRCLE_API_KEY` (`sources/halo-competition-README.md:103`). We do not have one.
- **Cost [estimate].**
  - Rollouts: 2,000 training prompts × 4 samples on the merged SFT model, ~60-token answers, prefix-cached image, ~$3–5.
  - Training: 8,000 sequences of ~4.3k tokens at ~1.1 s each, ~2.4 h, ~$18.
  - Scoring, plus a WC key we do not have yet.
  - Total ~$25 and ~3 h of GPU, plus a day of engineering on an untested path.
- **Adopt** only if, after Gate 2, there is ≥ $40 and a day left. Adopt the result if fold-9 Jaccard does not drop (CI lower bound > −0.01) and the general check stays NO DROP. **Kill** if the WC key cannot be had, or if the first 50 steps move the reward by < 0.01.
- **Interactions.** Agent W (partner tracks, writeup); Alp's budget.

## Not recommended (with reasons), so nobody spends on them

| Idea | Why not |
|---|---|
| lr, rank or α changes for the full run | No sweep is affordable at full scale. Thinking Machines find the optimal LoRA lr nearly rank-independent and ~10× full FT, "15x" for short runs, so slightly lower for long runs. Biderman et al. at α = 2r (ours) found best LoRA lr 2e-4 (math) and 5e-4 (code). Our 1e-4 is already at the safe end. Untested changes risk "works the first time". |
| Rank 128/256 | Biderman: "the extent of forgetting is controlled by rank". At epoch 16 on math IFT, r16/r64/r256 keep 0.596/0.568/0.567. Our ECG targets are ~1M answer tokens over 17k rows, far below r64's 383M parameters. Higher rank buys capacity we do not need and more forgetting. |
| 1.5 epochs | +$27. Code IFT forgetting rises with epochs for LoRA r256 (0.655 → 0.517 from epoch 1 to 16, Biderman Table S6). A checkpoint at 1.0 epoch of a 1.5-epoch cosine is not an annealed 1-epoch model. |
| Vision tower / projector LoRA | vLLM 0.32 ignores tower-connector LoRA unless merged (FT-PIPELINE A13, line 803). `freeze_vision_tower` is refused with adapters because adapters already freeze the base (`halo/configs/script_arguments.py:475-483`). PULSE, GEM and ECG-R1 trained the projector, but with full FT and merged weights. |
| Rejection-sampled self-distillation (RFT/STaR) on answer-only targets | It would be SFT on labels we already have. It helps only if the targets carry reasoning (G's option 2): sample K analyses at T ≈ 0.7, keep those whose final read matches the labels, SFT on them. Halo support: generation is our `predict.py`; training is plain SFT (tested). Halo's own `rejection_sampling.py` needs a reward model (`halo/entrypoints/rejection_sampling.py:1-2`), so do not use it. Cost [estimate]: ~$7 and ~1 h for 2k images × 4 samples (predict ran ~2,500 short requests in ~20 min). Gain: ReST-EM beats human-data SFT on reasoning (abstract only); no perception evidence. Risk to the general check: low, since it is SFT on ECG rows inside the same replay mix. |
| DPO on own wrong reads | Halo's DPO VLM path exists (`scripts/training/preference/dpo.py:2-3, 55-70`), but it refuses the effort/tools columns (`dpo.py:66`), starts from a merged model, and is untested on Glimmer. It costs ~4× SFT per row: policy plus reference, chosen plus rejected, each with a 4.2k-token image. There is no fetched evidence of a gain on multi-label perception. Risk to the general check: moderate (no replay in a DPO stage; likelihood drift). |
| Checkpoint averaging (LAWA, soups) | Exact LoRA averaging (`cat`) raises the rank to 64×k, which the jury's general-check serving may not load (`r2-rules.md:70`, unknown). `linear` is "a very rough approximation" (PEFT LoRA reference). A cosine run's final weights are already annealed; LAWA's gains (https://arxiv.org/abs/2209.14981) are for un-annealed trajectories. |
| TIES / task-arithmetic merges | There is only one full-run adapter. Merging in pilot adapters adds the pilot's forgetting. |

---

## Full-run config: one diff against `inek3/ecg/configs/pilot-replay-lora.yaml` (dbe1ceff)

**Mechanical lines (no behaviour change, or bookkeeping):**

```yaml
dataset:
- /mnt/halo/ecg/v2/train.jsonl                 # full ECG rows (A2.1); one dataset with images:[img]/[] also works
- /mnt/halo/replay/replay-full/train-mix.jsonl # NEW fresh replay rows (E1), ~25% of rows; not replay-p1 repeated
seed: 42                                       # was the trainer default (Umut's dry run: --seed=42 --data_seed=42)
data_seed: 42
lora_dropout: 0.05                             # TRL v1.14.2 ModelConfig default, now written out
save_steps: 181                                # 1/8 epoch of ~1,455 steps (s2_scale_math.out); recompute from final N
eval_steps: 181
save_total_limit: 9                            # all 8 + final at ~2.3 GB each (~21 GB on the Volume)
output_dir: <new per run, via --overrides>
```

**Eval split (pick one; the first is tested):**

```yaml
# (a) tested path (arms R, M, A): keep JSONL, split by row; the eval rows are mixed ECG+replay, and the loss is only a monitor
test_size: 0.01                                # ~233 rows; 0.02 would mean ~466 rows x 8 evals (~30 min)
# (b) better, untested: ECG dataset saved with a 'test' split of ~200 fold-9 rows (save_to_disk), and
# test_size REMOVED (halo/data/sources/loading.py:182-186 re-splits train+test if test_size is set).
# The replay entry then has no test split. Validate (b) in the E1 dry run before choosing it.
```

Why ECG-only eval rows are better: Halo has one eval split and reports one `eval_loss` (`halo/entrypoints/data_setup.py:718-733`). On R's mixed split the eval loss was 0.135 against the pilot's ECG-only 0.082, so replay rows sit at a different loss scale. A mixed eval loss cannot show ECG progress cleanly.

**Behaviour-changing lines: none proposed.** lr 1e-4, cosine, `warmup_steps: 10`, r64/α128, the 7 target modules, `num_train_epochs: 1.0`, accumulation 16, `max_length: 8192` and `packing: false` all stay. Reasons:

- **`max_length` 8192 fits everything we know.**
  - ECG rows are 4,273 prompt-side tokens plus ~60 target tokens.
  - M's longest analysis-plus-answer was 893 completion tokens, so G's option 2 rows stay under ~5,200.
  - Replay rows are generated under 8,192 with a 64-token margin (`replay.py:451-463`). R dropped 0 of 2,666 rows at 8,192 (card). In p1, 9 of 1,171 drafts hit the generation cap and were discarded.
- **Effective batch 16.** Thinking Machines report that LoRA "pays a larger penalty in loss as batch size increases beyond some point". At batch 1 per device, accumulation only changes the optimizer step count, not the wall time.
- **Warmup.** With B initialised to zero, LoRA has an implicit warmup (Thinking Machines, "Methods and results"). 10 steps is fine.

**Per recipe (Gate 1 decides):**

Agent G's first cut recommends M's training recipe, with the ECG eval forced to `to=user` for both models (`research/deep/r4-recipe.md`, notes 04:06). So M leads.

| Recipe | Extra at launch | Notes |
|---|---|---|
| R | none | Expect R's BFCL route loss (calls/item 0.63) or worse after 8.9× more steps [hypothesis]. E3's kill gate is mandatory. |
| **M (G's pick)** | `--env HALO_MASK_TURN_START_ROUTE=76976` | `finetune.command` must carry the env var (Umut's handoff §4). Free generation reasons first on ECG, so evaluate with the independent probe for AUROC. |
| Option 2 (ECG analysis turn) | none (the mask is a no-op on ECG rows that open `=self`) | ECG targets become ~300–900 tokens. Since every row weighs the same in the loss (below), longer ECG targets do not change ECG's share of the gradient. They change the per-token weight inside each row. Inline P(yes) saturates, so use the independent probe. |

---

## Evidence

### What our runs say (measured; cards in `team-repos/inek3-halo/exp/`)

- **Pilot → R.** Same 2,000 ECG rows plus 666 replay rows, 164 vs 123 steps. Fold-9 Jaccard rose from 0.546 to 0.606, and math, knowledge and IF stopped dropping. Replay helped ECG too. One seed; part of the gain may be the 33% more steps.
- **R → M.** The route mask removes the tool drop (BFCL 58.3 → 58.3). M reasons before every ECG answer: median 319 completion tokens, max 893, against R's 59 (`preds-tuned-{R,M}.jsonl.gz`, low effort, image rows).
- **Arm A (1344×1008).** Jaccard 0.524 vs 0.606; eval loss 0.1437 vs 0.1353. Resolution is settled at 2016×1568.
- **Eval loss is still falling at the end of every 2k run** (R: .1613/.1498/.1360/.1353 at steps 50/100/150/164). The pilot scale was not saturated. That fits a full run helping, but it does not size the gain.
- **Loss weighting on Glimmer (code read, not GPU-verified).** transformers v5.24.1 `MuseGlimmerForConditionalGeneration` sets `accepts_loss_kwargs = False` (https://raw.githubusercontent.com/huggingface/transformers/v5.24.1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py). `Trainer.__init__` reads that attribute first, after unwrapping PEFT (https://raw.githubusercontent.com/huggingface/transformers/v5.24.1/src/transformers/trainer.py). Halo does not override it for SFT: `halo/trainers/distributed_trainer.py:452-453` sets it to False only for losses that are their own mean (`LOSS_IS_OWN_MEAN`), which the SFT trainer's is not (review 22 N1, citing `modeling_muse_glimmer.py:1049` and `trainer.py:517-518`). TRL 1.14.2's default `nll` loss uses the model's loss (https://raw.githubusercontent.com/huggingface/trl/v1.14.2/trl/trainer/sft_trainer.py; file truncated at 100k chars). So `num_items_in_batch` never reaches the loss. With one row per micro-batch, each row's token-mean loss is averaged over the 16 rows: **every row weighs the same**.
  - At 25% replay rows, ECG rows get ~75% of the gradient weight. Under per-token weighting they would get only ~13% (`s2_scale_math.out`; replay completions ~1,158 tokens vs 59).
  - This is why the replay share is a row share and holds unchanged at scale.

### Forgetting at scale (literature, fetched)

- **Biderman et al., "LoRA Learns Less and Forgets Less"** (https://arxiv.org/html/2405.09673v2, §4.7, App. B, Tables S2–S8).
  - "forgetting tends to worsen with training duration". Code IFT LoRA r256 keeps 0.655 at epoch 1 and 0.517 at epoch 16; full FT goes 0.595 → 0.414.
  - "the extent of forgetting is controlled by rank".
  - α = 2r is recommended; best LoRA lr is 2e-4 (math) and 5e-4 (code).
  - "LoRA is more sensitive to learning rates compared to full finetuning".
- **Bethune et al.** (https://arxiv.org/abs/2502.06042). Injecting "as little as 1% of pretraining data" prevents forgetting of the pretraining set. That is about pretraining loss, not tool use. Our stronger evidence is our own: R at 25% still lost tool routing. That is a route-token problem replay does not fix; the mask does.
- **Replay ratio.** Spiegelhalter et al. study replay ratio against token budget on bAbI and report "an optimal configuration", but the abstract gives no ratio (https://arxiv.org/abs/2510.11842). I found no fetched number that transfers to our setting.
- **Self-generated replay.** Generating SFT data from the model itself reduces forgetting (SDFT, https://arxiv.org/abs/2402.13669; Ding & Wang, https://arxiv.org/abs/2506.09428). Both abstracts are qualitative only; I found no fetched ratio to quote. Our replay is already self-generated.
- **WiSE-FT** (https://arxiv.org/abs/2109.01903). Weight interpolation between zero-shot and fine-tuned models gave +4–6 pp under distribution shift and +1.6 pp on ImageNet, at no extra cost. For LoRA, `lora_alpha × s` is exactly W0 + s·ΔW (`geneval/scale_adapter.py:1-11`).
- **Thinking Machines, "LoRA Without Regret"** (https://thinkingmachines.ai/blog/lora/).
  - Optimal LoRA lr is "consistently 10x" full FT, ~15× for short runs. It changes "by a factor of less than 2 between rank=4 and rank=512".
  - Apply LoRA to all layers, MLP above all. Our regex already does: 7,372,800 parameters per layer × 52 = 383,385,600, matching Umut's log. Glimmer is dense: hidden 6656, MLP 19968, 52 layers (`round3/ecg-quality/dl/config.json`).
  - LoRA loses more at large batch.
  - Their α = 32 at any rank means α/r = 0.5 at r64. Ours is 2, so our lr 1e-4 is about 4e-4 in their convention.
  - RL matches full FT "even with ranks as low as 1".

### Post-training and state of the art (recipes only; W owns the baseline table)

- **PULSE / ECGInstruct** (https://arxiv.org/html/2410.19008).
  - LLaVA-v1.6-Vicuna-7B; vision encoder frozen; projector and LLM fully fine-tuned; lr 2e-5, batch 128, cosine with 5% warmup, 3 epochs.
  - ECGInstruct has 1,156,110 rows: MIMIC-IV-ECG 799,687, PTB-XL 149,425, ECG-QA 139,358, CODE-15% 67,640.
  - Task types: feature recognition, rhythm, morphology, report; close-ended and open QA, fill-in-the-blank, multiple choice.
  - Images: ecg-image-kit with wrinkles, rotation, background colour, noise, varied resolution and aspect ratio, grid removal (p = 0.02), header metadata, 4×3/12×1/6×2 layouts, augmented:plain ~1:1.
  - Tables 5–6 show every added source and task type raised the average. The fetched text gave those values in a form I could not read reliably, so I do not quote them.
  - No replay or general data.
- **GEM** (https://arxiv.org/html/2503.06073). Encoders frozen; projectors and LLM trained, 1 epoch; ECGInstruct plus 30k ECG-Grounding rows; time series plus image. In Table 2, adding the image to the time series raises PTB-XL Super AUC from 81.2 to 82.7.
- **ECG-R1** (https://arxiv.org/html/2602.04279).
  - Qwen3-VL-8B; full SFT, 1 epoch, lr 2e-5; ~30k protocol-guided rows plus ECGInstruct.
  - RL: DAPO, lr 1e-6, 3,948 samples, reward = format + Jaccard on label sets + evidence coverage.
  - RL over SFT: +0.96 (Table 1) and +0.22 (Table 4) diagnosis accuracy on ECG-Grounding. The evidence reward adds +0.33 (Table 8).
  - Its Table 5 lists PTB-XL Super (ECG-Bench) AUC as GEM 83.4, PULSE 82.4, ECG-R1 81.7.
- **Baselines: W's table governs** (`supervision/agent-notes/r4-win.md`, 04:01–04:07).
  - W found that ECGBench's "PTB-XL Super AUC" is computed on hard 0/1 labels, so it equals our superclass macro balanced accuracy.
  - PULSE Table 3 (https://arxiv.org/html/2410.19008, n = 2,082, all PTB-XL fold 10) gives AUC/F1: PULSE-7B 82.4/74.8, GPT-4o 55.6/28.3, Claude 3.5 Sonnet 54.0/27.5, Qwen2-VL-72B 54.0/28.3.
  - W measured ours on fold 9 clean, n = 500: base 53.7/23.2, R 68.8/52.6, M 61.9/37.3. Different split, prompt and render.
- **What they did that we do not:**
  1. 50–500× more instruction rows.
  2. Task and phrasing diversity.
  3. Several layouts and ~1:1 augmentation.
  4. Measurement-grounded targets (GEM, ECG-R1).
  5. Projector training (impossible for us under vLLM LoRA).
- **Cheap for us:** (4) as E2; (3) is agent A's area (photo augmentation) and costs only CPU at build time; (2) prompt phrasing variety costs nothing but has no fetched accuracy evidence. It may help the demo's usefulness.
- **Self-training.** ReST-EM: "significantly surpasses fine-tuning only on human data" on MATH/APPS (https://arxiv.org/abs/2312.06585; abstract, no numbers fetched). Relevant only if the ECG targets carry reasoning (option 2).
- **Auxiliary rationale targets.** Distilling step-by-step: multi-task rationales let a 770M T5 beat few-shot PaLM-540B with 80% of the data, where standard fine-tuning on 100% does not (https://arxiv.org/abs/2305.02301). This supports E2's direction, not its size.

---

## Open questions

1. Does the jury accept a scaled adapter or a named intermediate checkpoint? That is a `finetune.command` with a second step, or a checkpoint other than the last. Ask on Discord together with item 10 of `r2-rules.md` (how the general check serves our adapter, and with what `--max-lora-rank`).
2. Can we get a White Circle API key for our own stage-2 scoring? The FAQ only says the jury uses its own keys on rerun (`discord-faq.md:70`). Without one, E4 has no partner-prize value.
3. Is per-row loss weighting really what happens on Glimmer at the pinned versions? A one-line log in the 2-step dry run would settle it: print `trainer.model_accepts_loss_kwargs`.
4. Is the save_to_disk fold-9 `test` split path safe? Test it in the E1 dry run, or stay on `test_size`.

## What I could not check

- Nothing ran on a GPU: the loss weighting, the eval-split path, the effect of adapter scaling on BFCL and on ECG, the E4 cost.
- Replay row token lengths beyond the p1 card's totals. `replay.jsonl` is only on the Modal Volume.
- Biderman et al.'s exact forgetting-vs-rank numbers beyond the tables quoted. The Bethune, SDFT, Ding & Wang and ReST-EM abstracts gave no numbers.
- PULSE's Table 5/6 values. ECG-R1's G (rollouts per prompt) and KL.
- I did not build a baseline table, by design (W owns it).
