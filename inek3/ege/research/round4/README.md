# Round 4: from R and M to a winning recipe (9 Dec 2026)

Ege's round-4 research for inek[3] (ft-meta, Muse Glimmer 30B, ECG photo reader), written after the R/M replay test (`work` dbe1ceff) and arm A (inek3-halo 8328ff7). **CPU-tested only; nothing here has run on a GPU and nothing was spent.**

| File | What it is |
|---|---|
| `README.md` (this file) | The synthesis: what we know, the ranked queue for Gate 1 and the full run, budget, patch order |
| [`recipe.md`](recipe.md) + `recipe/` | R vs M: why M lost ECG accuracy, R's tool drop, the forced answer route (`--answer-route user`, `--probe`, `predict_lora`), Experiment 1 |
| [`rare.md`](rare.md) + `rare/` | Rare classes: rate-consistent rhythm labels (SBRAD/STACH), oversampling, HR calibration, label noise, the 0.5 ties |
| [`abstain.md`](abstain.md) + `abstain/` | Blank and non-ECG inputs: abstain rows generated from a seed, the 225-row control set, gate thresholds |
| [`scale.md`](scale.md) + `scale/` | The full run: config, fresh replay, kill gates, measurement lines, offline GRPO (after Gate 2) |
| [`win.md`](win.md) + `win/` | What wins: lead metric, literature baselines (`win/baselines.md`), ECGBench overlap, jury-rerun blockers, the vLLM image drift |
| [`verify_chain.sh`](verify_chain.sh) | Applies the five patches in order to a clean `work` @ dbe1ceff from git and runs every CPU test |
| [`brief.md`](brief.md) | The common brief the five agents worked from |

Five research agents (G recipe, L rare classes, A abstention, S scale, W win), each audited by an independent reviewer (Gemini via Antigravity, reviews 19–26) and corrected before this push. Every number below is in an agent report with its script and output. Some paths inside the reports and scripts point to Ege's local workspace and are not in this branch: `ROOT/...`, `research/deep/...`, `supervision/...` (agent notes and reviews), `src/...` (code snapshots), `dl/...` (downloads), the full-file trees `recipe/patch/{a,b}/`, `rare/patch/`, `scale/patch*/` and the superseded patches `scale/measurement-lines.patch`, `abstain/abstain-core-dbe1ceff.patch` and `abstain/phone-render-on-core.patch`. The five final patches listed in section 3 replace them. The scripts read PTB-XL metadata, PTB-XL+ and the team's stored predictions from local paths set at the top of each file. `recipe/tests/t1_patch_cpu.py` runs only through `verify_chain.sh`, which builds the `patch/a` and `patch/b` trees it needs.

Times in the queue below were set at ~04:35 TR on 9 Dec; the "latest start" column assumes work begins that morning.

## 1. What we now know (measured on the stored fold-9 predictions)

1. **M lost ECG accuracy because of its reasoning, not (yet provably) its weights.** M's answer copies the draft it writes while reasoning (≥ 99% agreement per statement, HR equal to the written rate in 496/499 rows). That draft never states a rate under 60 (0/500; truth 102/500; checked independently), almost never names a conduction finding (1/500). It calls STACH near 100 bpm (39 false positives). M − R, paired by patient: Jaccard −0.072 [−0.111, −0.035]. With the answer channel forced open, M should read like R; Experiment 1 tests it. (recipe.md §C)
2. **R's tool drop is a route choice, not lost skill.** R reasons on 64% of BFCL items and scores like base there; 0.64 × 60.0 + 0.36 × 25.2 = 47.5 vs 46.1 measured. So "R plus more tool rows" is dominated by the mask. (recipe.md §E)
3. **The R/M ECG predictions ran at `low` effort** (`predict.py:165` default). M reasons first even at low. (review 19 B2)
4. **SBRAD = 0 is a label convention.** PTB-XL calls sinus rhythm under 60 "SR"; all 68 R rows with its own HR < 60 say "SR: yes". Rate-consistent labels raise SBRAD from 508 to 2,618 training rows. (rare.md E1)
5. **R reads heart rate well** (pred = 1.1 + 0.996 × true; pilot 11.1 + 0.863 × true). The HR line snaps to the rhythm line written before it (empty 101–104 bpm band). AFIB is read through rate (1/18 true AFIB under 90 bpm found). HYP labels are noisy (12SL agrees with 37–44%). (rare.md §Evidence)
6. **Fine-tuning removed an honest base behaviour.** Base answers a blank page with "no ECG visible", all no, 0 bpm; pilot, R, M and A give a confident read on 100% of blank and no-image inputs. No arm can pass Gate 1's abstention clause without abstain rows. (abstain.md)
7. **Resolution is settled:** arm A (1344×1008) is clearly worse than R (Jaccard −0.083 [−0.119, −0.047]); keep 2016×1568. (Umut's card)
8. **Metric traps:** a constant "SR + NORM" answer scores Jaccard 0.433 (base 0.194); "all yes" scores superclass F1 0.400 (M 0.373). Lead with **superclass macro balanced accuracy** (equal to ECGBench's "PTB-XL Super AUC", hard labels): base 0.537 → R 0.688, +0.151 [+0.125, +0.178]. Rhythm not won yet (+0.016 [−0.039, +0.069]). (win.md §B)
9. **Where we stand against the literature** (PTB-XL Super AUC/F1, arXiv 2410.19008 Table 3, fold 10; ours fold 9, so indicative): GPT-4o 55.6/28.3, Claude 3.5 Sonnet 54.0/27.5, our base 53.7/23.2, **our R 68.8/52.6** (R is not submittable as is: it fails the general check on tools), PULSE-7B 82.4/74.8 (~1.16M rows, full fine-tune). All 2,082 ECGBench PTB-XL items are fold 10, so we can score on the same records after freezing. (win.md §C)
10. **Infrastructure risks found:** the jury cannot run our eval today (no `run_eval`, no `fresh.py` on `work`, `/mnt/halo` paths); the floating vLLM tag moved to Halo 1.3.1 at 03:22 TR (pin `vllm-0.32.0-1.3.0`); `12sl_statements.csv` was never fetched to the Modal volume; a by-record fold-10 split leaks ~109 records onto shared patients.

## 2. The ranked queue

Costs are 1×B200 at $7.49/h plus CPU; "Owner" is a proposal for the team.

### Before Gate 1 (9 Dec 21:00 TR)

**Minimum set for Gate 1:** item 0, item 1, item 3 and the CPU row. Items 2, 4 and 5 make Gate 1 stronger; if they do not fit the clock, their content rides in the full run and is checked at its 1/8-epoch kill gate (~3,200 rows, more than the pilot's 2,000).

| # | What | Cost | Latest start (TR) | Decides | Adopt if | Owner |
|---|---|---|---|---|---|---|
| 0 | ~~Review 25 of the merged patch stack~~ (done, reviews 25–26 PASS); a **$0 Modal-CPU build smoke** of the combined `build_dataset` (12SL statements fetch, kit-path negatives, prompt-only rows) and a 2-row Halo loader check | $0 | 11:00 | Nothing untested reaches a GPU | Build and loader pass | Ege |
| **1** | **Forced answer route on base, R, M** (+ Q's independent probe, LoRA/merged parity, 3-row fail-fast smoke), pinned 1.3.0 image, one server (`predict_lora`, G's patch). Also read the probe's P(yes) for the exact-0.5 ties | ~$4 (tier 1) / ~$6 with probes | 12:00 | Recipe R vs M; the eval condition | Paired bootstrap (patient clusters): forced M − forced R Jaccard CI includes 0 or its lower bound > −0.03; HR < 60 on ≥ 8% of clean rows; STTC/CD sensitivity within 0.05 of forced R; headline against max(base free, base forced) | Alp / Ege |
| 2 | **Controls baseline** (225-row control set) on base ×3 and R | ~$4 | 13:00 | The "before" abstention numbers; GPU check of A's patched eval | — (measurement) | Ege |
| 3 | **Fresh replay rows** (`replay.py --n 6000`, or 6,900 with oversampling) + a 2-step dry run of the exact full config (with 2 abstain rows and the fold-9 `test` split) | ~$5.5 | 13:00 | Full run starts without surprises | Dry run passes | Alp / Ege (E1.1) |
| 4 | **Gate-1 retry arms on R's 2,000 ids**: **L+A** = #1's recipe + rate labels + oversampling + 5% abstain rows; **L+A-meas** = same + measurement lines (HR first, QRS/axis). Each: build, train (~50 min), predict with the forced route, controls, fold-9 **rare slice** (+557 records, ~$0.85 per model) | ~$20 | **16:00** (two GPUs in parallel) | Labels, oversampling, abstention, HR-first | See rule below | Alp / Umut |
| 5 | General check at n = 115 on the arm-4 winner (default + low) | ~$4 | 19:30 | New rows do not reopen forgetting | No CLEAR/LARGE DROP | Alp |
| — | CPU, $0: pin `vllm-0.32.0-1.3.0` in `ecg_pipeline.py:30`; fetch `12sl_statements.csv`; one jury-proof `run_eval` (relative image paths, `--answer-route user`, both rhythm label sets, floors, controls, per-class sensitivity with specificity); fold-10 split **by patient**; render seeding | $0 | before #1 | Jury can rerun us (J1, J5) | — | Ege (E0.1, E0.3), Alp |

**Item 4 adopt rule (pre-registered, paired bootstrap by patient, one seed):**
- Superclass metrics are read on PTB-XL labels (the rate rule does not touch them). Rhythm is read on **both** label sets, the same set for every arm compared.
- Arm L+A vs #1's winner: superclass balanced accuracy CI lower bound > −0.02; SBRAD and STACH sensitivity ≥ 0.30 on rate labels (rare slice included), each with specificity ≥ 0.85; abstain ≥ 0.90 and false read ≤ 0.05 on gated negatives; false abstention ≤ 1% clean, ≤ 2% photo, ≤ 10% on borderline must-read photos.
- Arm L+A-meas vs L+A: adopt measurement lines only if SBRAD+STACH sensitivity rises by ≥ 0.10 or CD sensitivity rises by ≥ 0.10, with no superclass loss (CI lower bound > −0.02).
- **Attribution in L+A** (three changes at once): SBRAD/STACH read the labels; HYP/AFIB/STACH read oversampling; abstain and false-abstain rates read the abstain rows; superclass balanced accuracy reads the total cost.
- **AFIB and HYP:** L measured that nothing reaches 0.30 on them at this scale (best split-half thresholds 0.35–0.40 are post hoc). Proposed Gate 1 rule: SBRAD and STACH must pass; AFIB and HYP are reported with specificity and do not block Gate 1, with the full run (all 17k rows + oversampling) as the planned fix and Gate 2 as the check.

If #1 says M fails (forced M clearly below forced R), the fallback is R's recipe with rate labels + abstain rows; G's option 3 ("stub analysis" turn, ~$15) moves up. R's tool drop then has to be fixed or accepted.

### Budget ledger (estimates from cards and reports; Modal's bill not read)

| | $ |
|---|---|
| Spent so far (sum of `cost_usd` on every team card through arm A) | ~62 |
| Before Gate 1: #1 6, #2 4, #3 5.5, #4 20, #5 4 | ~40 |
| Full run (~25–27k rows, 1 epoch) | ~60 |
| Kill gates (2 × ~4) + scale selection and full general check | ~18 |
| Final fold-10 eval for our own numbers: base free (1 repeat; base reasons, ~10× the tokens) + base forced and ours forced (3 repeats each), clean and photo, frozen + fresh | ~20–30 [estimate] |
| After Gate 2: ECGBench scoring 7, phone probe 2 | ~9 |
| **Total** | **~210–220** |
| Reserve for a preempted or failed full run (the launcher now resumes) | ~30 |

This passes the $160 base and stays under the $290 cap. **If Alp holds to $160, cut in this order:** arm L+A-meas (−$10, measurement lines dropped), item 2 (−$4, controls move to the full run's kill gate), the phone probe and A/A test, ECGBench scoring (−$7, writeup cites literature only), base-free repeats in the final eval. Never cut: #1, #3, the kill gates, the final general check.

### Full run (after Gate 1)

- Config (S): r64/α128, lr 1e-4 cosine, batch 16, **1.0 epoch**, `max_length` 8192, LM-only LoRA, seed 42, dropout 0.05 explicit, save/eval every 1/8 epoch (`save_total_limit` 9), 2016×1568, 25% fresh replay, route mask on (`HALO_MASK_TURN_START_ROUTE=76976`) if #1 adopts M, rate labels + oversampling (+~2,550 rows), 3% abstain rows (~510), measurement lines only if arm L+A-meas won. ~25–27k rows, ~$58–61.
- Kill gates at 1/8 and 1/2 epoch: BFCL calls per item + reasoning share (n = 115) and 200 fold-9 rows with the forced route; ~$4 each.
- After the run: adapter scale 1.0 vs 0.85 on BFCL + 200 fold-9 rows; then the full general check (300–420 items per bench, more seeds) on the pick only, ~$8–10.

### Gate 2 and after

- Score base and the final model on ECGBench's own PTB-XL Super items (fold 10, ~$6–8); never with PULSE's substring scorer on our raw text.
- Phone-photo probe (~$2) and seeded phone variant if R drops ≥ 0.03 on phone renders.
- A/A of the 1.3.0 vs 1.3.1 serving image (~$1.5), only if anyone plans to move.
- Offline GRPO with a label reward: only for the White Circle prize, ~$25, ≤ 1 pt expected; blockers listed in scale.md E4. Not recommended unless budget is left after Gate 2.

### Small tricks still open (cheap tests)

- **Exact ties decide MI.** R's yes/no probabilities sit on a 1/16-logit grid; 145 answer lines are exact 0.5 ties and greedy decoding resolves all of them to "no" (92 are MI lines, 30 of them true MI). Test inside #1: read the probe's P(yes) at the tie rows; if ties persist with the forced route, a documented tie-break could raise MI sensitivity. It is not free: the 92 tied MI lines hold 30 true MI and 62 non-MI, so flipping all of them to yes trades 30 true positives for 62 false positives. Only a probe-based rule that separates them is worth adopting. [hypothesis; rare.md §Evidence, review 23 verified the grid and ties]
- **AFIB rides on rate.** R finds 1/18 true AFIB under 90 bpm. L's oversampling (AFIB ≤ 100 bpm ×2) targets it; the rare slice in #4 reads AFIB sensitivity under 90 bpm separately.
- **No-image controls under the forced route:** no-image rows carry a short reasoning turn in training (the mask skips rows without an image token). Under `--answer-route user` the no-image controls are forced to `to=user` too; they are held out and not gated, so they only report behaviour (A's rebase, S4). Mixed image/no-image batches rely on `per_device_train_batch_size: 1`.

### Rejected (with reasons in the reports)

R plus more tool rows; base reasoning as rationales; analysis turn before Gate 2; 1344×1008; 1.5 epochs; lr/rank changes; checkpoint averaging; DPO; external CinC data (MI almost never coded, G12EC is our external eval); "possible X" targets; A0.6's nine "no" lines (use `Unreadable: <cause>` + `\boxed{}`).

## 3. Code ready (CPU-tested, not on GPU)

Apply on a clean `work` @ dbe1ceff in this order (empirically verified by review 24):
1. G `recipe/patch/r4-recipe-route-probe.patch`: `--answer-route user`, `--probe`, `predict_lora`, ECG template under `inek3/ecg/`, pinned image, smoke check. 35/35 tests.
2. L `rare/r4-rare-patch.diff`: rate-consistent labels, both label sets in eval, `--oversample`, guards, 12SL statements fetch. 46/46.
3. S `scale/measurement-lines-on-rare.patch`: `--measurement-lines` (flag-off output identical on 21,388 records).
4. A `abstain/abstain-core-on-gls.patch`, then `phone-render-on-gls-core.patch`: abstain rows, controls, abstain-aware evaluate, seeded renders.

Whole chain verified at ~04:40 TR on a clean dbe1ceff copy, independently by the reviewer (review 26) and again at 10:35 TR from this branch with `sh verify_chain.sh <empty scratch dir>` (base taken from git): 0 rejects, 59/59 unit tests (team 28, L 18, A 13), G's CPU test 36/36.

## 4. The fairness of the forced route (for the writeup)

The jury runs our eval command as written on base and on ours (r2-rules J1/J3), so the forced route is legal. To be judge-proof: report a 2×2 (base and ours, free and forced). Claim the gain against the stronger of base's two modes. Describe it as "direct reading mode". If forcing costs base more than 0.03 Jaccard or balanced accuracy, report both conditions with equal weight. The demo sends the same route when an ECG image is attached.

## 5. Decisions for the team (Alp holds the budget)

- GPU spend before Gate 1: #1 (~$6) first; then #2–#5 (~$34). None launched. The whole plan needs ~$150 more on top of ~$62 spent, so the $290 cap must be confirmed or the cut order above applied.
- Who runs what: #1 needs G's patch merged into a branch (`work` or a test branch); the CPU items are mostly Ege's tasks E0.1/E0.3.
- Pin the serving image now: `ecg_pipeline.py:30` still uses the floating `halo:vllm-0.32.0` tag, which resolves to Halo 1.3.1 since 9 Dec 03:22 TR. Every run so far used 1.3.0.
