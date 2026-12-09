# r4-win (agent W): what wins the track — scoring, eval command, baselines, fresh items, claims

First cut, 9 Dec 2026, written 03:58–04:05 TR (clock from `date`). Revised after review 21: arm A settled, Modal digest caution, aligned with agent G's forced answer route. Scripts and outputs: `round4/win/w*.py` and `w*.out`. Running notes: `supervision/agent-notes/r4-win.md`. All ECG numbers are fold 9, n=500, `low` effort (the `predict.py` default), temperature 0, from the stored preds. Nothing ran on a GPU.

Tags: **measured** = I computed it (script named). **[V]** = read in a primary source today. **[hypothesis]** = not tested. **estimate** = arithmetic.

## 10-line answer

1. **We cannot be scored today.** The judged branch (`work` @ dbe1ceff) has no single eval command, no fresh-item generator, no frozen fold-10 split and no render-seed fix, and eval rows still point at `/mnt/halo`. J1 (rerun) and J5 (fresh items) fail as things stand. These are CPU tasks already in TASKS (A0.5, E0.1, E0.3, C3).
2. **New since 8 Dec:** Halo's `competition` branch moved to Halo 1.3.1 on 9 Dec 03:22 TR. A result stays valid if we do not merge. But our Modal code uses the floating tag `halo:vllm-0.32.0`. **I measured that this tag now resolves to the 1.3.1 vLLM image** (same digest as `vllm-0.32.0-1.3.1`, not `-1.3.0`). Pin it by digest before the next eval.
3. **Headline metric trap (measured).** A constant answer "SR + NORM" scores Jaccard **0.433**; base scores 0.194. An "all yes" answer scores superclass macro-F1 0.400, above base (0.232) and above M (0.373). So Jaccard and F1 cannot stand alone. Lead with a metric whose no-information floor is 0.5, and print the floors and controls next to every number.
4. **Strongest honest figure (measured):** R's Jaccard is 0.606 on the right image and 0.322 on another patient's image. Base's is 0.194 vs 0.184. So R reads the image and base does not. Superclass macro balanced accuracy, which equals the macro-AUROC of the yes/no decisions: base 0.537, R 0.688, paired difference **+0.151 [+0.125, +0.178]** (photo: +0.136). **Rhythm is not won yet:** R − base is +0.016 [−0.039, +0.069]. Base beats R on SBRAD (0.761 vs 0.500) and HYP (0.650 vs 0.567) balanced accuracy (`w8_balacc_paired.out`).
5. **Recommended eval output:**
   - lead: superclass and rhythm macro balanced accuracy (for yes/no decisions this is the same number as decision-level macro-AUROC);
   - then Jaccard and macro-F1, each with the constant-answer floor;
   - then per-class sensitivity **with** specificity, HR MAE with the predict-the-median floor (12.4 bpm);
   - then abstention on blank and text-only, and the shuffled-image control;
   - probe AUROC only once A0.1 has run on a GPU.
6. **Per-class trap:** sensitivity alone shows the tuned model *worse* than base on HYP (0.875 → 0.141), SBRAD (0.765 → 0) and AFIB. Base says yes to almost everything. Never print sensitivity without specificity.
7. **Abstention trap:** base answers all-no, 0 bpm, `\boxed{}` on blank and text-only inputs, which is an abstention. Every tuned arm gives a confident read. Until abstention rows are trained, an abstention metric favours base.
8. **Rerun noise (measured, one server):** R is deterministic (0 of 500 rows change). Base changes Jaccard on 94 of 500 rows between identical requests, so its 3-run mean can move by about ±0.012 (n=500) or ±0.009 (n=1,000). M under free generation, which reasons first, changes 41 rows. Agent G's forced answer route is expected to remove that [hypothesis]. `predict.py` never sends `seed`, so "3 seeds" are 3 repeats; say so in `result.conditions`.
9. **Fresh items:** split fold 10 **by patient**, not by record. A record-level 1,000/870 split puts a median of 109 fresh records on a patient already in the frozen set (measured). The fresh pool holds only ~17 SBRAD and ~22 STACH positives, so rare-class numbers there carry ±0.2 CIs. Fresh renders must use the training image size.
10. **Baselines (fetched):** ECGBench's "PTB-XL Super AUC" is computed from hard labels, so it is exactly our superclass macro balanced accuracy (PULSE's own scorer). On that metric, from Table 3 of arXiv 2410.19008:
    - GPT-4o 55.6, Claude 3.5 Sonnet 54.0, Gemini 1.5 Pro 50.7, Qwen2-VL-72B 54.0, LLaVA-Med 50.0, PULSE-7B 82.4;
    - ours (fold 9, clean): base 53.7, R 68.8.

    Cite it as "same metric, same test fold (ECGBench's 2,082 items are all PTB-XL fold 10; measured), different renders and prompt". Full table in §C. Hamming loss: base 43.5, R 17.7, PULSE 11.0.

---

## Ranked experiments (my area: scoring, eval, fresh items, claims)

### 1. Make the eval command jury-proof (CPU work plus one ~$2 GPU smoke test)

- **Hypothesis.** Most of the 35 result points are lost at J1 and J5 to plumbing, not to accuracy.
- **Exact change** (owner Alp for A0.5; Ege for the fresh path):
  - `inek3/ecg/run_eval.py --model M --seed S --rows <hf-id or file> [--image-root DIR] --out DIR` runs predict, then evaluate, and prints the block in §B.
  - In `inek3/modal/ecg_pipeline.py:30`, pin the image **now** with the simple, immutable release tag: `VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"`.
  - Record its digest (`sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`) in SUBMISSION.md and the result cards.
  - **Caution (review 21):** a combined `tag@sha256:…` reference in `modal.Image.from_registry` has never been tested on Modal (`r3-rerun.md:202`). Agent G's patch uses that form. Smoke-test it on a CPU container before relying on it, and keep the plain `-1.3.0` tag as the fallback.
  - Write the same image (tag plus recorded digest) in the SUBMISSION.md launch line.
  - Pass `seed` in the request body in `predict.py` `ask()`. vLLM's OpenAI-compatible API takes a per-request `seed` [inf: not tested on our server]. It changes nothing at T=0, but it makes the "3 seeds" honest and visible.
  - `evaluate.py` adds an abstention rate on `blank` and `text_only`, and the shuffled-image control scored against the row's labels.
  - `evaluate.py` adds the constant-answer floors. They need no GPU: always SR+NORM, all yes, all no, and predict-the-median HR.
  - Rows carry image paths relative to `--image-root`, or the eval set is an HF dataset with an `Image` column (r2-rules C3).
- **Cost.** About 0.5 to 1 person-day CPU, plus a 20-row smoke test on 1×B200 (about $1–2, estimate).
- **Adopt** when a clean clone runs `run_eval` on 20 rows with R, and R's answers equal the stored `preds-tuned-R` rows byte for byte. R is deterministic, so any difference means the serving stack changed.
- **Kill.** None: without this the submission has no score.
- **Interactions.**
  - The recipe agent: if the chosen arm reasons on ECG prompts (M, or option 2), inline P(yes) saturates. Measured for M: only 2.8% of its P(yes) values lie in (0.02, 0.98). The probe (A0.1) is then needed for any AUROC.
  - The abstain agent: its abstention format must be what `evaluate.py` counts.

### 2. Freeze fold 10 by patient, and dry-run the fresh items with three extra guards (CPU, $0; the GPU part is E3.1, ~$3)

- **Hypothesis.** The gain on fresh items holds only if fresh items are new patients, rendered like the training images, and large enough to contain rare classes.
- **Exact change.**
  - E0.3: assign whole patients to frozen or fresh. The pool is 1,870 records from 1,659 patients, and 164 patients have 2 or more records (375 records; measured, `w5_fold10_pool.out`).
  - `fresh.py` must assert that fresh patients ∩ frozen patients = ∅. Today it checks only folds 1–8 (`fresh.py:284-286`).
  - `fresh.py --size` must equal the training size. Its default is `full`, 2016×1568 (`fresh.py:225`), which matches the training size now that arm A is settled. Arm A (1344×1008) finished clearly worse than R: Jaccard 0.524 vs 0.606, paired −0.083 [−0.119, −0.047] (card `exp/ecg-v2-train/results/2026-12-09-arm-a-mid-res-lora.md`), so the team keeps 2016×1568. Still write `--size full` explicitly in the documented command.
  - Document `--n` = the whole pool (~870 records) as the jury default. The pool has SBRAD 36 and STACH 48 positives in all of fold 10 (measured), so about 17 and 22 in the fresh half.
  - Render the training images and the fresh items with the seeded renderer (patch 0001). Photo renders without it cannot be reproduced (r2-generator, measured).
- **Cost.** CPU only. The fold-10 eval itself is A3.1 (~$7).
- **Adopt** when the manifest shows 0 shared records and 0 shared patients with training and with the frozen set, the training size is recorded, and the fresh-item gain (R − base, balanced accuracy) lies inside the frozen gain's 95% CI.
- **Kill.** Not applicable: J5 and J6 require it.
- **Interaction.** The abstain agent: if blank or non-ECG items join the eval, they need their own slice. They must not enter the fresh draw, which is "items of the same kind".

### 3. A/A test of the serving image (about $1.5 GPU, 15 min)

- **Hypothesis.** The floating `vllm-0.32.0` tag moved to the 1.3.1 build, so future evals may not run on the stack that produced pilot, R and M. [hypothesis] The difference is zero for our LoRA.
- **Exact change.** Rerun `predict.py` for R on the 500 fold-9 clean rows (image condition only) twice: on `vllm-0.32.0-1.3.0` and on `vllm-0.32.0-1.3.1`. Same flags as the stored run: `--reasoning-effort low`, `--max-tokens 1536`.
- **Cost.** R answers in about 60 tokens, so each run takes about 8 min on 1×B200 (estimate from the R/M card's ~20 min for about 1,500 requests). That is about $1.5 for both.
- **Metric.** The number of rows whose `content` differs from the stored R preds.
- **Adopt the pin** (it costs nothing either way) and record the digest. If 1.3.1 changes more than about 5 rows, every comparison must be rerun on one image.
- **Kill.** If both images give the 500 stored answers, the tag question is closed. Keep the pin anyway.
- **Interaction.** The final eval and the general check should use the same image.

### 4. Score base and the final model on ECGBench's own PTB-XL Super items (about $6–8 GPU; Gate 3)

- **Hypothesis.** The best like-for-like line in the writeup is our model on the exact items the published MLLMs were scored on.
  - ECGBench's `ptb-test` is 2,082 PTB-XL records, **all fold 10** (measured: ids from the anonymous HF rows API; `w10_ecgbench_ids.out`).
  - It covers 1,808 of our 1,870 fold-10 pool.
  - Its images come from PULSE's own ecg-image-kit pipeline, a different renderer and layout from ours, so the run also tests robustness to the render.
- **Exact change.**
  - Build eval rows from `PULSE-ECG/ECGBench` config `ptb-test` (revision `cc7bfe06`): their image plus **our** prompt.
  - Drop the 270 ids we probed on Dec 7, or report them separately.
  - Score the parsed label set with ECGBench's metric: hard-label macro AUC, macro-F1 and Hamming loss, as in `w9_ecgbench_row.py`.
  - **Do not** run their substring scorer on our raw text. Every label name appears in our "NORM: no" lines, so substring matching would mark all 5 labels present.
  - The card states no licence, so use it for evaluation only and publish the ids, not their images.
- **Cost.** R-type model: 2,082 reads, about 15 min (~$2). Base: about 535 completion tokens per read, ~$4–6 (estimate).
- **Adopt** if our AUC on their images is within about 3 points of our AUC on our own fold-10 renders. We can then write "Glimmer base X → ours Y on ECGBench PTB-XL Super, beside GPT-4o 55.6 and PULSE-7B 82.4".
- **Kill.** If it drops more than about 5 points, report it as a renderer-shift limitation, not a headline.
- **Interaction.** It uses fold-10 records, so run it only after the model is frozen (once, like the frozen eval). It must not drive any training choice.

### 5. A writeup figure pack from data we already have (CPU, $0, about half a day)

- **Hypothesis.** The writeup (25) and data/evals (20) reward honest, checkable figures more than one big number.
- **Exact change.** One script over the fold-10 preds (and fold 9 today) that draws five figures:
  - (a) image vs shuffled vs no-image vs constant-floor bars, base and ours;
  - (b) a per-class forest of sensitivity and specificity, base → ours;
  - (c) clean vs photo;
  - (d) HR Bland–Altman, with the predict-the-median floor;
  - (e) the GE 12SL algorithm (reads the signal) as a rhythm reference on the same rows.
  - Every figure is backed by a number already computed in `w3`, `w4`, `w6`, `w7`, `w8` and `w9`. Add (f): the ECGBench table of §C as a bar chart, with base and ours placed among the published MLLMs.
- **Adopt** if Ahmet uses at least three of them. **Kill** if the final arm changes the story, for example if abstention lands and the floors move.
- **Interaction.** The rare-class agent's per-class operating points feed figure (b).

---

## A. Score map: where we lose points today, and the cheapest fix

### A1. By scoring component

| Component | What we would lose today | Cheapest fix |
|---|---|---|
| **Result 35**: the gain "on your eval and on the fresh items, as we measured it" (PT) | The jury cannot run our eval (no `run_eval`; `/mnt/halo` paths). It cannot run fresh items (no `fresh.py` on `work`). The serving tag drifted to 1.3.1 (measured). | Experiment 1; E0.1 merge; experiment 2 |
| | **Free-generation** M reasons first and is noisy (41 of 500 rows change between identical runs, measured). R is exactly reproducible. | Agent G's forced answer route (`--answer-route user`, `recipe.md` Exp. 1) should make M answer like R, deterministic and without reasoning [hypothesis until that run]. If it is adopted, the noise figure to quote is forced-route M's, not free M's |
| **Usefulness 20**: "measurably better at something people care about", "real applications you've already tried" | Tuned models give a confident read to a blank page or no image. Base abstains (all no, 0 bpm, empty box). A judge who tries the demo with a non-ECG photo sees a confident diagnosis. | Abstain rows (agent abstain); report the abstention rate |
| | No measured latency or cost per read | Log wall time per request in `predict.py` during the fold-10 run ($0) |
| | Photos are synthetic (kit `--wrinkles --augment`) | State it. A small real-photo slice from ECG-Image-Database is evaluation-only (CC BY-ND) [relayed r2-rules] |
| **Data and evals 20**: "is your dataset meaningful, and does it drive the improvement?", the 100-row review, contamination | Jaccard as headline: "always NORM" beats base, so a reviewer may read the gain as learning the prior | §B: floors and controls next to every number |
| | Text-level near-duplicate check: every eval row has the training question text, and answers come from a closed set | Dedupe report keyed on record, patient and image dHash, with the identical prompt stated as by design (r2-generator §7) |
| | SR-under-60: training relabels (A0.3), the eval keeps PTB-XL labels; 242 such records in the fold-10 pool (measured) | Report fold 10 under both label sets, as A0.3 plans |
| | Rows lack the render seed and image size | Add `render_seed` and `size` columns |
| | Replay rows were generated by base Glimmer on Modal (`replay-rows-p1` card) | `finetune.generated_with: ["modal: meta-models/Muse-Glimmer-30B"]`; list the replay prompt sources (train splits, 13-gram decontaminated per `replay.py:31,248`) with licences in `builds_on` |
| **Writeup 25**: clear results, "the benchmarks you chose and why", reproduce commands; "Text generated in one go costs points" | Inline AUROC is saturated for base (0.3% of P(yes) values unsaturated) and for M (2.8%), so a P(yes)-AUROC gain is not like for like | Decision-level AUROC now (base 0.537, R 0.688, M 0.619; measured), probe AUROC later |
| | "No forgetting" for M rests on n=115, 1 seed, most verdicts INCONCLUSIVE | Claim "no drop detected at n=115", give the CI, and run E3.2 |
| | Per-class sensitivity tables mislead (10-line answer, item 6) | Print sensitivity with specificity |
| **General check** (not a line item; "a clear drop … costs points; a large drop disqualifies") | R: BLOCK (BFCL 60.0 → 46.1). M: no drop found at n=115. The effort the jury uses is UNKNOWN (default `high`) | Recipe choice (agent G); both effort legs |

### A2. By jury step (extends `r2-rules.md` §A; only the changes since 8 Dec and today's status)

| # | Status today | What changes the status |
|---|---|---|
| J1 eval rerun, 3 seeds, "match within noise" | **Not runnable**: no single command. Noise measured: R ±0.000, base ±0.012 at n=500 (one server) | Experiment 1; state the band in `result.conditions` |
| J2 2 h per seed | Fits by estimate: R about 60 completion tokens per read, ~8–15 min per 1,000 rows on 1×B200 (estimate). Base does not count | Time it in A3.1 |
| J3 launch line as written | **New risk:** the floating vLLM tag moved to 1.3.1 (measured digest) | Pin `vllm-0.32.0-1.3.0` by digest |
| J4 public image, downloads only | Eval rows point at `/mnt/halo` | HF eval dataset or `--image-root` |
| J5 fresh items, "the gain has to hold there too" | **Not runnable** from `work`: `fresh.py` and patch 0001 are not merged | E0.1, experiment 2 |
| J6 contamination | Fold 9 and 10 patients never appear in folds 1–8 (r2-generator, measured). The frozen/fresh split inside fold 10 is not yet by patient | Experiment 2 |
| J7 general check | R BLOCK; M MITIGATE | Recipe (agent G) |
| J8 100-row review | Cards not written | Dataset card lists the ECG rows, replay rows (base Glimmer self-replay) and abstain rows with their shares |
| J9 efficiency claims | None made | Make none |
| J10 top-5 retrain | Recipe reads `/mnt/halo` | Train from the HF dataset; `seed:` pinned (r2-rules C3, C5) |
| J11 30-min rerun budget | Rendering is outside it if images are published | Publish rendered images (C4) |
| J12–J20 | Unchanged from `r2-rules.md` | — |

### A3. Rule sources re-read today

- **Halo `competition` branch:** upstream tip is `f46dfdbb` (`git ls-remote`, 9 Dec ~03:50 TR). r2-rules read `d1828363`, and our `base_commit` is `e29d6fc1`. The GitHub compare API lists 11 commits and 300+ files; I saved it to `round4/win/dl/compare-d1828363-f46dfdbb.json`. Rule-relevant changes:
  - README, line "Dec 9, 00:22": "the branch is on Halo 1.3.1 and transformers 5.26.0 … If you do not merge, keep `whitehalo==1.3.0` and the `-1.3.0` images. We rerun each submission in the image of the release its `base_commit` is on, so a result you measured stays valid" [V].
  - `competition/submission.yaml` and AGENTS.md: wording only, "the public Halo image of the release base_commit is on (1.3.0 before the branch moved to 1.3.1, 1.3.1 after)" [V].
  - No other change to `competition/`. The local `halo-private` `origin/competition` still shows `e29d6fc1`; I did not fetch it.
  - **Recommendation:** do not merge 1.3.1. It brings nothing on our path, and merging means re-measuring base and head.
- **Public ECR tags** (anonymous registry API, measured): `vllm-0.32.0` and `vllm-0.32.0-1.3.1` both resolve to `sha256:6494286c…`. `vllm-0.32.0-1.3.0` resolves to `sha256:d52223b8…`. `blackwell-1.3.0` resolves to `sha256:82818791…`, and our training image is pinned to that tag (`ecg_pipeline.py:29`).
- **Notion** (public `loadPageChunk`, no login; `round4/win/dl/notion/`): Post-training, How to submit, Discord FAQ, Best-use, Prizes, Teams, Meta, Modal, Lovable, HuggingFace, FAQ, Tracks and White Circle are byte-identical to the 8 Dec 12:58 copies. Credits changed only in its partner list: the You.com row is gone, and Daytona is no longer "under construction". **No rule change.**
- **Relayed** (`supervision/discord-updates.md`, review 19):
  - Meta Model API credits ($100 per person) close **Thu 10 Dec 02:00 TR**. We do not spend.
  - White Circle sees text and JSON only, not images. A `halo run score-offline-grpo` run qualifies for its partner track, and the organizers supply `WHITECIRCLE_API_KEY` for the top-5 retrain.

---

## B. The ECG eval command as the jury will run it

### B1. What the jury does

- It runs our command on base and on ours, 3 seeds each, and compares with what we reported (J1).
- Then it runs the same command on fresh items (J5).
- Base's run does not count toward the 2 h (DFAQ).
- Our command fixes the effort (`low`), the temperature (0) and the prompt for both models.
- Base at `high` does no better: 25.0% vs 21.5% single-label superclass accuracy, n=200 (`exp/ecg-baseline/results/2026-12-07-base-zero-shot-probe.md`). That answers "is low unfair to base?".

### B2. No-information floors (measured, `w4_floors.out`; fold 9 n=500, PTB-XL labels)

| | Jaccard | Sup macro-F1 | Rhythm macro-F1 | Sup / rhythm AUROC | Macro bal. acc. (9) | HR MAE |
|---|---|---|---|---|---|---|
| Always SR+NORM, HR = median (71.5) | **0.433** | 0.123 | 0.221 | 0.500 / 0.500 | 0.500 | **12.35** |
| All yes | 0.258 | **0.400** | 0.283 | 0.500 / 0.500 | 0.500 | — |
| All no (base's blank answer) | 0.000 | 0.000 | 0.000 | 0.500 / 0.500 | 0.500 | — |
| Base | 0.194 | 0.232 | 0.304 | 0.574 / 0.611 | 0.560 | 15.10 |
| Pilot | 0.546 | 0.424 | 0.318 | 0.784 / 0.802 | 0.610 | 4.04 |
| R | 0.606 | 0.526 | 0.380 | 0.817 / 0.843 | 0.651 | 3.56 |
| M | 0.534 | 0.373 | 0.357 | 0.733 / 0.776 | 0.629 | 4.92 |

Base is below the constant floors on Jaccard, superclass F1 and HR MAE. Its gain looks large partly because base does not follow the label prior.

### B3. Image dependence (measured, `w3_image_dependence.out`)

| Model | Jaccard: own image / another patient's image / blank / text-only | Sup AUROC on shuffled |
|---|---|---|
| Base | 0.194 / 0.184 / 0.000 / 0.000 | 0.487 |
| R | 0.606 / 0.322 / 0.186 / **0.433** | 0.493 |
| M | 0.534 / 0.373 / 0.186 / 0.163 | 0.496 |

R's no-image answer is "SR + NORM, 60 bpm", which is the prior. The image adds +0.28 Jaccard over the shuffled control, and base gains +0.01.

### B4. Recommended metric list and summary format for `run_eval`

The order is decided by three tests:
- the metric's floor is fixed at chance;
- base's saturation does not bias it;
- it needs no untested GPU path.

```
== inek3 ECG eval  model=<id>  seed=<s>  rows=<n> (<variant>)  effort=low  T=0  vllm=<image@digest>
PRIMARY (decision-level, chance = 0.500; equals macro-AUROC of the yes/no decisions)
  superclass macro balanced accuracy   0.xxx [lo, hi]   (5 statements)
  rhythm macro balanced accuracy       0.xxx [lo, hi]   (SR, AFIB, STACH, SBRAD)
SECONDARY (with no-information floor)
  Jaccard (boxed set)        0.xxx [lo, hi]   floor always-SR+NORM 0.433
  superclass macro-F1        0.xxx            floor all-yes 0.400
  rhythm macro-F1            0.xxx            floor all-yes 0.283
  HR MAE (bpm), coverage     x.xx, 1.00       floor predict-median 12.35
PER CLASS  sens / spec / F1 / positives   (9 rows)
CONTROLS   shuffled-image Jaccard 0.xxx | blank: abstain x% | text-only: abstain x%
COMPLETE   rows with all 9 lines and a box: x%
PROBE AUROC (only if --probe): superclass / rhythm macro-AUROC from prefilled per-class P(yes)
```

- `result.metric` = superclass macro balanced accuracy, or Jaccard if the team prefers a set metric, **with** the floor in `result.conditions`.
  - Superclass balanced accuracy is my recommendation. Its gain (+0.151 for R) is smaller than the Jaccard gain (+0.412), but no constant answer can produce it, and it **is** ECGBench's "PTB-XL Super AUC" (§C), so the writeup can place base and ours directly among GPT-4o, Claude, Gemini and PULSE.
  - Measured today (fold 9, clean): superclass base 0.537, pilot 0.645, R 0.688, M 0.619. Rhythm base 0.589, pilot 0.565, R 0.606, M 0.642. R − M on superclass +0.069 [+0.048, +0.089]; on rhythm −0.036 [−0.082, +0.010].
- **Alignment with agent G (`recipe.md`, answer item 1 and "Is a forced answer channel fair?").** If the team adopts M plus the forced answer route:
  - the eval command forces the answer route for base and for ours alike;
  - this metric block is computed on the forced answers;
  - the headline is forced-route ours against **max(base free, base forced)** for each metric, shown in G's 2×2 (base and ours, free and forced).

  Superclass macro balanced accuracy stays the headline metric under either route. It needs no P(yes), so it is valid whether or not base reasons. Under the forced route, P(yes) is graded again, which makes the probe-free inline AUROC usable as a secondary figure (G, item 125).
- Floors are computed from the labels, so they cost nothing.
- 3 seeds: report the mean and the min–max. At T=0, say that the seed changes nothing except through serving nondeterminism.
- Summary JSON: one file per seed plus a `summary.json` with the mean and range of each metric and the paired base→ours difference with its patient-bootstrap CI (the existing `paired_cluster_bootstrap`).

### B5. Confidence intervals by n (measured at n=500, scaled by √(500/n); `w1_noise_ci.out`)

| Metric (R) | 95% CI half-width, n=500 | n=1,000 (frozen) | n=870 (fresh) |
|---|---|---|---|
| Jaccard | 0.040 | 0.028 | 0.030 |
| Superclass macro-F1 | 0.042 | 0.030 | 0.032 |
| Macro balanced accuracy (9) | 0.024 | 0.017 | 0.018 |
| Superclass P(yes)-AUROC | 0.023 | 0.016 | 0.018 |
| Rhythm P(yes)-AUROC | 0.032 | 0.023 | 0.024 |
| Rhythm macro-F1 | 0.063 | 0.045 | 0.048 |
| HR MAE (bpm) | 0.33 | 0.24 | 0.25 |
| STACH sensitivity (18 positives at n=500) | 0.25 | 0.18 | 0.19 |
| AFIB sensitivity (30) | 0.15 | 0.11 | 0.12 |

Paired R − base at n=1,000 (half-width): Jaccard ±0.037, balanced accuracy ±0.021, rhythm F1 ±0.061.

**Not significant at n=500:**
- **R − base rhythm macro-F1 = +0.076 [−0.017, +0.155].**
- Mean sensitivity, +0.010 [−0.040, +0.062].
- **R − base rhythm macro balanced accuracy = +0.016 [−0.039, +0.069]** (`w8_balacc_paired.out`). Superclass balanced accuracy, by contrast, is +0.151 [+0.125, +0.178].

**Rerun noise (`w2_rerun_noise.out`):** base 3-run mean, ours minus the jury's: 95% band ±0.012 Jaccard at n=500, about ±0.009 at n=1,000. R ±0.000. M ±0.007. This is a lower bound, since it was measured within one server.

### B6. The 12SL algorithm reference (measured, `w7_12sl_rhythm.out`)

GE 12SL (PTB-XL+ statements) reads the raw **signal**, so it is not like for like. On the same fold-9 rows it scores rhythm macro-F1 **0.708**, against R's 0.380:

| Class | 12SL sensitivity | 12SL specificity |
|---|---|---|
| STACH | 1.00 | 0.99 |
| AFIB | 0.80 | 0.99 |
| SBRAD | 0.82 | 0.84 |

It is a free, citable "what a machine does with the signal" line for rhythm. Its SBRAD specificity of 0.84 is the SR-under-60 label conflict seen from the other side.

---

## C. Like-for-like baselines

**Settled by me (fetched 9 Dec ~04:01 TR): ECGBench's "PTB-XL Super AUC" is exactly our superclass macro balanced accuracy.**
- PULSE's scorer `evaluation/evaluate_ecgbench.py` (AIMedLab/PULSE, branch `dev`, last commit 48fba259, 21 Oct 2024; copy in `round4/win/dl/pulse_evaluate_ecgbench.py`) works as follows:
  - It extracts the predicted label set by substring match over `["NORM","MI","STTC","CD","HYP"]` (lines 118–148).
  - It binarizes with `MultiLabelBinarizer`.
  - It computes `roc_auc_score(y_true_bin[:, i], y_pred_bin[:, i])` per class on the **hard 0/1 predictions** and averages them (lines 34–60). For 0/1 scores that is per-class (sensitivity + specificity)/2.
  - F1 is `f1_score(..., average=None)`, then the mean, which is macro-F1 over the 5 superclasses (same as ours).
  - HL is `hamming_loss`.
- The paper itself does not define the metrics. Appendix F only names "Macro AUC, Macro F1, and Hamming Loss" (https://arxiv.org/html/2410.19008, fetched).
- **PTB-XL Super, Table 3 of https://arxiv.org/html/2410.19008** (AUC / F1 / HL; test set 2,082 samples, Table 2):
  - Random 50.3 / 33.2 / 50.1
  - GPT-4o 55.6 / 28.3 / 26.2
  - Gemini 1.5 Pro 50.7 / 15.3 / 27.9
  - Claude 3.5 Sonnet 54.0 / 27.5 / 29.6
  - Qwen2-VL-7B 51.3 / 22.4 / 30.8
  - Qwen2-VL-72B 54.0 / 28.3 / 30.2
  - LLaVA-Med 50.0 / 12.3 / 28.1
  - **PULSE-7B 82.4 / 74.8 / 11.0**
- Images: "We employ the ECG-image-kit framework to synthesize diverse ECG images from raw signal data", with wrinkles, creases and random rotations (Appendix C). That is the same kit as ours.
- **Our like-for-like row** (fold 9, n=500, clean; measured): base 53.7 / 23.2, R 68.8 / 52.6, M 61.9 / 37.3 (AUC / F1).
  - Base Glimmer sits with the general MLLMs, as expected.
  - R sits between them and PULSE, which was trained on PTB-XL-derived ECGInstruct.
- Caveats for the writeup: different test split (their 2,082 vs our fold 9/10), different prompt and answer format, and different renders and augmentations. Our extraction is our own parser, not substring matching.

**Full table:** `round4/win/baselines.md`, compiled by my helper from fetched pages. I re-fetched and confirmed these rows: PULSE Table 3 (8 rows, plus LLaVA-1.6 and GPT-4o mini), PULSE's eval code, and GEM Table 2.

**The citable table for the writeup** (PTB-XL Super, ECGBench metric: hard-label macro AUC / macro-F1 / Hamming loss, all ×100):

| Model | Input | Setting | AUC | F1 | HL | Source |
|---|---|---|---|---|---|---|
| Random | — | — | 50.3 | 33.2 | 50.1 | arXiv 2410.19008 v1, Table 3 |
| GPT-4o | image | zero-shot | 55.6 | 28.3 | 26.2 | same |
| GPT-4o mini | image | zero-shot | 52.0 | 20.4 | 31.7 | same |
| Claude 3.5 Sonnet | image | zero-shot | 54.0 | 27.5 | 29.6 | same |
| Gemini 1.5 Pro | image | zero-shot | 50.7 | 15.3 | 27.9 | same |
| Qwen2-VL-72B | image | zero-shot | 54.0 | 28.3 | 30.2 | same |
| LLaVA-Med | image | zero-shot | 50.0 | 12.3 | 28.1 | same |
| LLaVA-1.6-Vicuna-7B → **PULSE-7B** | image | full FT on >1M ECGInstruct rows | 50.0 → **82.4** | 15.8 → **74.8** | 29.4 → **11.0** | same (journal version: 82.9 / 76.9 / 10.2, PMC13136441 Table 1) |
| GEM (SFT on PULSE) | **signal + image** | FT | 83.4 | 75.8 | 11.0 | arXiv 2503.06073 v2, Table 2 |
| ECG-R1 | image + signal | SFT + RL | 81.7 | 73.7 | 11.4 | arXiv 2602.04279, Table 5 [helper-fetched] |
| **Glimmer 30B base → R (ours)** | image | LoRA, 2,000 ECG rows + 666 replay | **53.7 → 68.8** | **23.2 → 52.6** | **43.5 → 17.7** | measured, fold 9 clean, n=500 (`w9_ecgbench_row.out`); photo 53.1 → 66.7 / 24.2 → 48.3 |

**Reading it:**
- Base Glimmer sits with the zero-shot frontier MLLMs (50.7–55.6).
- The pilot-scale LoRA closes about half the gap to PULSE-7B: 15.1 of the 28.7 AUC points from base to PULSE. PULSE used more than 1M training rows; we used 2,000.
- The full run is what decides how much of the remaining gap closes.

**Do not cite next to ours:**
- ECG-Chat: signal input, and "Classification (F1)" with no label set stated.
- Strodthoff 0.930 / 0.934: signal input, score-based AUC. Use it only as the ceiling for the signal modality.
- Ahammad et al. 2606.22889: GPT-5.2, GPT-4.1 and Gemini 2.5 Pro at AUROC 0.515–0.531, but on SPH, a binary task. Usable as context ("frontier MLLMs remain near chance on ECG images in 2026").
- PhysioNet 2024 phone-photo macro-F 0.644 (rank 1, 11 classes, non-LLM): context for photo robustness only.

**Caveats to print under the table:**
- The paper does not state the fold. **Measured:** all 2,082 `ptb-test` ids are PTB-XL fold 10 (HF rows API, `w10_ecgbench_ids.out`; first found by my helper). 1,808 of them are in our fold-10 pool and 270 are among our Dec-7 probe records. So the split is the same; the prompt, renderer and record subset differ.
- Labels are parsed by case-sensitive substring match ("NORM" also matches inside "ABNORMAL").
- The prompt differs.
- PULSE is full fine-tuning of a 7B model, not LoRA.
- Possible overlap between PULSE's training data and our eval folds is unknown, which matters for any direct comparison with PULSE.
- Our P(yes)-AUROC (R 0.817) is score-based, so it is **not** comparable with their AUC. Use the hard-label figure (R 68.8).
- EVAL-PLAN §1's PULSE, GPT-4o, Claude and Gemini figures match the fetched Table 3.

---

## D. Fresh items and contamination

- **The plan in TASKS** (E0.3, E3.1; the brief's "E2.1" is actually the general check): about 1,000 frozen and about 870 fresh records from the 1,870 unprobed, eligible fold-10 records. I reproduce 1,870 exactly: 2,158 eligible − 284 probed − 6 demo + 2 overlap (measured, `w5_fold10_pool.out`).
- **Patient leakage inside fold 10:** 164 patients hold 375 records. A record-level split leaks a median of 109 fresh records (range 84–129 over 200 draws). Split by patient, and add the assertion to `fresh.py`.
- **Probed patients:** 82 pool records belong to a patient whose other record was probed on Dec 7 or is a demo. That was base-only probing, not training, so it is not contamination. Disclose it.
- **Render seed leakage:** none. A clean render barely depends on the seed (record 9 at seeds 7 and 8 is byte-identical; r2-generator, measured). Freshness is therefore the record, not the render. Training builds use seed 0, and `fresh.py` refuses seed 0 (`fresh.py:51,244`).
- **PTB-XL+ / 12SL:** these supply the HR target and are joined by `ecg_id`, so they add no records. No overlap risk.
- **Photo variants:** without patch 0001, photo renders are not reproducible. A jury rerun of fresh photo items would then differ from ours. That does not break J5 (they score their own draw), but our "fresh dry run" numbers would not reproduce. Merge E0.1 before rendering anything that counts.
- **Image size:** `fresh.py` defaults to 2016×1568, the training size (arm A at 1344×1008 lost to R, so the team keeps `full`). Pin `--size full` in the documented command anyway, so that a later change cannot drift silently.
- **Rare classes on fresh items:** about 17 SBRAD and 22 STACH positives in the fresh half. Gate-style "≥ 0.30 sensitivity" is not testable there (±0.2). Use the frozen set for per-class claims, and fresh items only for the headline gain.
- **Public exposure of fold 10:** 1,808 of our 1,870 pool records are public as ECGBench `ptb-test` items, rendered by PULSE and labelled (measured, `w10_ecgbench_ids.out`).
  - Our training never touches them.
  - A base model could in principle have seen them in pretraining. Base sits at chance (53.7), so this has no visible effect. State it as a limitation.
- **The jury's text-level near-duplicate check** will find the training question on every row. Pre-empt it with the manifest's record, patient and dHash report, and one sentence in the writeup.

---

## E. Writeup, demo, usefulness, partner tracks

### E1. Claims we can make honestly (with today's evidence; final numbers come from fold 10)

| Claim | Status | Evidence |
|---|---|---|
| The model learns to read ECG images; base does not | **Yes** | Image vs shuffled: R +0.28 Jaccard, base +0.01 (B3) |
| Gain over base on a chance-anchored metric | **Yes** | Balanced accuracy +0.091 [+0.062, +0.121] (R) |
| Gain on Jaccard and F1 | Yes, **with the floor stated** | B2 |
| Heart rate | **Yes** | MAE 3.56 vs base 15.10 and the median floor 12.35 |
| Photo robustness | Partly | R photo Jaccard 0.579 vs clean 0.606 (summary.txt). Synthetic photos only |
| Per-class gains | **Mixed** | Per-class balanced accuracy, base → R: NORM .52→.81, MI .52→.69, STTC .46→.69, CD .55→.68, STACH .53→.71, SR .53→.62, AFIB .54→.60; **worse** on HYP .65→.57 and SBRAD .76→.50 |
| Rhythm gain | **Not yet** | R − base +0.016 [−0.039, +0.069]; M − base +0.053 [+0.009, +0.096] |
| No forgetting | Only "no drop detected at n=115" (M) | Do not claim it for R |
| Abstention | **Not today**; base abstains, ours does not | B3 |
| Reproducible | R yes (0 of 500 rows change); free-generation M no (41 of 500); forced-route M not yet measured (agent G, Exp. 1) | B5 |

### E2. Strongest figures

1. Image vs shuffled vs no-image vs floor, base and ours.
2. The per-class sensitivity/specificity forest.
3. HR Bland–Altman.
4. Clean vs photo.
5. Example reads from the demo gallery, with one blank page showing the abstention once it is fixed.

### E3. Usefulness evidence that is cheap

- **Use case:** a second reader for photographed paper ECGs, where no signal file exists. It flags rhythm and rate and lists superclasses for triage.
- **Cost per read:** about $0.002 on 1×B200 at $7.49/h (estimate: ~1,500 requests in ~20 min, R/M card). R writes about 60 completion tokens per read (measured mean 110, median 60).
- **Latency:** log the wall time per request in the fold-10 run.
- **Comparison:** the 12SL signal algorithm as the ceiling a machine reaches with the signal (B6).

### E4. Partner tracks

| Track | Credible? | Why |
|---|---|---|
| **Modal** | Yes | Training and every eval ran on Modal. Quantify hours and $ from the ledger, and link `inek3/modal/ecg_pipeline.py` |
| **Lovable** | Only if the writeup or the demo page is built and hosted on Lovable | "Showcasing your results" (Best-use). The writeup may be on an HF Space or on Lovable (HTS). Zero GPU cost |
| **White Circle** | No, unless U2.2 runs a WC-scored offline GRPO | White Circle sees text only. Our GRPO prompts are images, so it could score only the answer text. Not worth the budget [inf] |
| OpenRouter | No | Used only for the Dec 7 base probe ($2.20); not judging or data generation |
| Meta API credits | Not used | Close Thu 10 Dec 02:00 TR |

---

## F. Evidence and method

- `w1_noise_ci.py`: metrics on run 1 (`image`) and run 2 (`shuffled` re-keyed to its source image; byte-identical requests, `r3-ecg-quality.md:49`). Patient-cluster bootstrap with 1,000 draws, plus paired differences. Reuses Q's `common.py` (Alp's label code, read-only).
- `w2_rerun_noise.py`: per-row run-to-run differences, turned into the band for the difference of 3-run means.
- `w3_image_dependence.py`: all four conditions scored against the row's labels, and the abstention share.
- `w4_floors.py`: constant-answer floors.
- `w5_fold10_pool.py`: the fold-10 pool, multi-record patients, and the record-level split simulation (200 draws).
- `w6_decision_auroc.py`: decision-level AUROC, clean and photo.
- `w7_12sl_rhythm.py`: the 12SL rhythm reference.
- Halo upstream: `git ls-remote https://github.com/whitecircle/halo refs/heads/competition` gives `f46dfdbb`. GitHub compare API d1828363...f46dfdbb.
- ECR tags: anonymous token from `public.ecr.aws/token`, then `v2/whitecircle/halo/tags/list` and manifest HEAD requests.
- Notion: `research/deep/r2-rules/notion_dump.py` on 28 public pages, then `cmp` against the 8 Dec copies.
- Code read: the `work` snapshot `inek3/ecg/{predict,evaluate,metrics,report,build_dataset,render}.py` and `inek3/modal/ecg_pipeline.py`; `origin/ege/round3:inek3/ege/fresh-items/fresh/inek3/ecg/{fresh.py,fresh.sh}`; `TASKS.md`, `DECISIONS.md`, `EVAL-PLAN.md` §0–3; Alp's replay note; `summary.txt`; the base-probe card.

## G. Open questions and what I could not check

- Whether the 1.3.1 vLLM image changes our answers (experiment 3).
- Cross-server noise for base (the dropped experiment: run base `predict.py` on fold 9 on two fresh containers, about $4). The gain is about 12 to 34 times the within-server band, so it cannot flip the verdict.
- How the general check is served (effort, launch line). It is still UNKNOWN, and no organizer statement exists as of 8 Dec 19:03 TR (relayed).
- Discord after 8 Dec 19:03 TR: I cannot read it.
- The probe AUROC path (`geneval/forced.py`, A0.1) has never run on a GPU. Do not make it the headline until it has.
- **Team decision:** `result.metric`. Superclass balanced accuracy (+0.151 for R, chance-anchored) or Jaccard (+0.412, but the constant floor 0.433 is above base). How the jury compares gains across teams is UNKNOWN; a larger number may read better, but the writeup and data/evals marks reward the honest one [inf].
