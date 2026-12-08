# r3-ecg-quality (agent Q): the pilot's ECG-side weaknesses and their fixes

8 Dec 2026, evening TR. Inputs: the raw fold-9 preds (`preds-{base,tuned}.jsonl.gz`, 2,500 rows each), Alp's code snapshot (`inek3/ege/research/round3/src/halo-work-524a49a6/inek3/ecg/`), PTB-XL metadata and PTB-XL+ 12SL files in the backup folder, and three small official files from the Glimmer hub repo (config.json, processor_config.json, chat_template.jinja; 17 KB). Scripts and their outputs are in `inek3/ege/research/round3/ecg-quality/` (`*.py` with matching `*.out`). Nothing ran on a GPU. Every number computed on fold 9 after seeing the results is marked **POST HOC**.

## 10-line answer

1. **AUROC.** Base's inline P(yes) is saturated: 55 of 22,500 values fall in (0.02, 0.98), 0.24%, not 0. For tuned it is 57.7%. Compared like for like on decisions only, the superclass gain is real but half as large: decision-AUROC goes 0.537 → 0.645, +0.108 [0.083, 0.133]. At the decision level the rhythm gain is not shown: −0.024 [−0.071, +0.025]. Tuned is better on SR (+0.09), but SBRAD loses 0.26, and SBRAD is the class whose labels follow a convention (item 4). **Fix:** an independent probe per class for both models, scored with the image prompt and `AFIB:` prefilled, with no earlier lines and no reasoning. About $2–4. Lead the writeup with decision metrics and use the probe AUROC second.
2. **Blank input.** The "1,000 rows" are **two** distinct requests. `predict.py` sends a single white page and a single text-only prompt, then copies each answer 500 times. Both get `SR: yes, MI: yes, ~61 bpm, \boxed{MI}`, with P(MI) only 0.53/0.56. **Fix:** about 3% abstain rows (blank or grid-only paper, non-ECG images, unreadable renders) with an `Unreadable:` first line, plus a no-image guard in the client. Text-only abstain rows can also be trained, if v2 uses agent F/R's unified schema (`images: []` on text rows); only concatenating datasets with different schemas drops `images`.
3. **Rare classes.** HYP is 0/64 and SBRAD 0/17. The cause is the operating point, not reading, plus heart-rate shrinkage.
   - HYP has AUROC 0.73 and STACH 0.95. At split-half thresholds, STACH reaches sensitivity 0.69 at specificity 0.93, and HYP 0.44.
   - The model reads HR as 11.1 + 0.863 × true. True STACH at 101–124 bpm reads 93–131, mostly 93–108; true SBRAD at 43–49 reads 55–58.
   - AFIB is the one class no threshold helps (F1 0.22 → 0.20).

   **Fix:** oversample, with factors set *after* the item-4 relabel; put HR first; then compare STACH from its own line with STACH derived from HR. POST HOC, the HR rule moves D7 from 0.347 to 0.49 (clean, PTB-XL labels), and split-half fitted cuts reach 0.57, range 0.45–0.69. None of the rules tried clears 0.50 reliably.
4. **Labels.** Neon's figure is right: 2,551 PTB-XL records are "SR" with 12SL HR < 60 (261 in fold 10). 12SL itself says SBRAD on 2,516 of them. PTB-XL's de facto SBRAD cut is about 50 bpm, not 60. 1,750 eligible records have no SR/AFIB/STACH/SBRAD label; 767 of these are SARRH and 767 carry no rhythm statement at all. In folds 1–8, 585 of these rows have no usable rhythm label (3.4%). **Fix:** in training, relabel to the clinical 60/100 rule where 12SL agrees, count SARRH as SR, and drop rows with no rhythm statement. Report fold-10 under both label sets.
5. **Photo.** The CD drop on photos is a shift in operating point, not a loss of reading. Sensitivity falls (McNemar p = 0.020) while specificity rises (p = 0.001). AUROC is unchanged, and so is F1 at tuned thresholds (0.47 on both). The AFIB drop (7 → 5 of 30) is noise (p = 0.69). HR is +0.57 bpm [0.29, 0.86], real but small.
6. **Window.** The window is confirmed at 2,048 tokens on 39 of 52 layers. But the vision tower has 13 full-attention layers, so image tokens are already mixed globally. At 1344×1008 a row is **1,969** tokens and fits the window by only 79. It drops to 4.8 px/mm, from 7.2. Whether that helps is unknown. **A/B:** retrain the same 2,000 rows at 1344×1008, about $5.
7. **Tokens.** A row is exactly **4,273** tokens: 42 before the image, 4,034 image, 197 after. Full SFT per epoch at 17–20k ECG rows plus 5–6.7k replay rows is 83–99M tokens, 6.8–8.1 h, $51–75 at 2016×1568. At 1344×1008 it is 44–53M tokens, 3.6–4.3 h, $27–40.

**Confidence:** high on every count and every reproduction. Alp's 0.574/0.611/0.784/0.802, 0.347 and 0.194/0.546 all reproduce exactly from the raw rows. Confidence is medium on the causes and low on any GPU-side behaviour, since nothing ran on a GPU.

---

## How to reproduce

- `cd inek3/ege/research/round3/ecg-quality && python3 -I <script>.py`. Numpy is the only dependency.
- `common.py` imports Alp's `labels.py`, `report.py` and `metrics.py` read-only from the snapshot. It rebuilds the labels from `ptbxl_database.csv`, `scp_statements.csv` and 12SL `HR_Ventr_Global` (the column the team uses, per `r2-generator.md:358`). It re-parses `content` with Alp's current parser, as `evaluate.py:40-47` does. The stored `boxed` field differs on 1,477 base rows; statements and HR never differ.
- `reconstruct_samples.py` rebuilds the 500 val ids with Alp's rule (`build_dataset.py:35-50`, seed 0). They **equal** the preds' ids, 500 of 500. The pilot's 2,000 train ids are rebuilt by the same rule. That rebuild is consistent but cannot be checked directly.
- `q7_row_layout.py` and `q1_probe_design.py` need `tokenizers` and `jinja2`. Run them with agent F's venv: `inek3/ege/research/round3/forgetting/dl/venv/bin/python -I …`.

---

## 1. AUROC is not like for like

### Measured (`q1_saturation.out`, `q1b_replicate_and_mid.out`)

| | Base | Tuned |
|---|---|---|
| Inline P(yes) in (0.02, 0.98), all 2,500 rows × 9 | **55 / 22,500 (0.24%)** | 12,985 / 22,500 (57.7%) |
| Same, image condition only | 38 / 9,000 | 4,649 / 9,000 |
| Rows with a reasoning turn (image) | 1,000 / 1,000 | 0 / 1,000 |
| Superclass macro-AUROC from P(yes) (Alp's number) | 0.574 | 0.784 |
| Superclass AUROC from yes/no decisions only | 0.537 / 0.544 | 0.645 / 0.648 |
| Rhythm AUROC from decisions only | 0.589 / 0.594 | 0.565 / 0.566 |
| Superclass macro-F1 (own yes/no) | 0.232 / 0.254 | 0.424 / 0.428 |
| Rhythm macro-F1 | 0.304 / 0.310 | 0.318 / 0.319 |
| Superclass Jaccard | 0.194 / 0.203 | 0.546 / 0.551 |

Each cell shows run 1 / run 2 where two values appear. Run 2 is the `shuffled` condition re-keyed to its source image. Those requests are byte-identical to the image requests: same file, same question, T = 0. Each image is used once, so run 2 is a full second greedy run.

- **Neon's "0 of 22,500" is slightly wrong.** There are 55 such values, 31 of them HYP. All 55 agree with the parsed yes/no line, and across all 22,500 values P(yes) > 0.5 never disagrees with the line. So these are real mid-range probabilities, not misread tokens. The conclusion stands: base's AUROC is essentially a one-threshold ROC.
- **Base is not reproducible at T = 0.** Only 198 of 500 identical requests give the identical answer. Per class, decisions flip on up to 118 of 500 rows (HYP). Tuned gives 467 of 500, with at most 3 flips per class (`q5_photo.out`). The cause is serving nondeterminism (batching) amplified by about 600 reasoning tokens [hypothesis]. Consequences:
  - Base's single-run decision numbers carry a band of about ±0.02 that the patient bootstrap does not see.
  - The rhythm decision gap (base 0.589/0.594 against tuned 0.565/0.566) holds in both runs.
**Paired patient bootstrap (2,000 resamples), tuned minus base, decision AUROC = (sensitivity + specificity) / 2, clean run 1** (`q8_followups.out`):

| Class or macro | Base → tuned | Difference [95% CI] |
|---|---|---|
| SR | 0.530 → 0.624 | +0.093 [+0.043, +0.142] |
| AFIB | 0.539 → 0.587 | +0.048 [−0.052, +0.155] |
| STACH | 0.528 → 0.551 | +0.024 [−0.071, +0.121] |
| SBRAD | 0.761 → 0.500 | **−0.261** [−0.360, −0.139] |
| NORM | 0.519 → 0.820 | +0.301 [+0.259, +0.340] |
| MI | 0.515 → 0.669 | +0.154 [+0.102, +0.207] |
| STTC | 0.458 → 0.641 | +0.184 [+0.123, +0.247] |
| CD | 0.545 → 0.597 | +0.053 [−0.001, +0.109] |
| HYP | 0.650 → 0.500 | **−0.150** [−0.194, −0.102] |
| **Macro rhythm** | 0.589 → 0.565 | −0.024 [−0.071, +0.025] |
| **Macro superclass** | 0.537 → 0.645 | +0.108 [+0.083, +0.133] |

- **What this means.** The superclass gain is real at the decision level: macro-F1 0.23 → 0.42 and Jaccard 0.19 → 0.55. Only HYP gets worse, because tuned never says yes to it.
- **Rhythm shows no decision-level gain overall.** Tuned is better on SR, about equal on AFIB and STACH, and worse on SBRAD. SBRAD has 17 positives, and its PTB-XL label follows a convention (§4).
- **Why the +0.19 rhythm AUROC is so much larger [hypothesis, unmeasured until the probes run].** It probably comes from the saturation artefact plus better ranking that the yes/no lines do not use (§3).

### The fix: three probe designs, and which to use

All three use the chat endpoint with `continue_final_message: true`, `add_generation_prompt: false`, `max_tokens: 1`, `temperature: 0`, and `logprobs: true` with `logprob_token_ids: [19690, 916, 8628, 1537, 15580, 3318, 17313, 3775]`. P(yes) is the sum over the yes spellings divided by the sum over all eight; the reader is `glimmer_serving.yes_no_prob`. The user turn is the trained one: image, then `build_question(True)`. There is no system message, so the template's default block applies. CPU renders are in `q1_probe_design.out`, made with the release tokenizer and the Halo template.

| Design | Assistant prefill | Rendered tail | Use |
|---|---|---|---|
| **(b) independent** | `{"role":"assistant","content":"AFIB:"}` | `…<|eot|><|start|>assistant to=user<|message|>AFIB:` | **Headline perception AUROC, for base, pilot and v2 alike.** No earlier lines and no reasoning, so the classes are independent and both models are scored on the same prefix. |
| (a) earlier lines | `"SR: yes\nAFIB:"`, as in `statement_probe_request` (`glimmer_serving.py:244-266`) | `…<|message|>SR: yes\nAFIB:` | Diagnostic only. Each class is conditioned on earlier answers. Filled with the model's own greedy answers, it equals the inline read. |
| (c) after own reasoning | `{"role":"assistant","reasoning":"<own to=self text>","content":"AFIB:"}` | `…waves.<|eom|><|start|>assistant to=user<|message|>AFIB:` | Shows what a model that reasons believes. Expect saturation. Use it for decision metrics on a reasoning v2, not for AUROC. |

- **Mechanism for (c).** vLLM 0.32 copies an input assistant `reasoning` field into `reasoning_content` (`vllm/renderers/chat_utils.py:2083-2113`, in the sdist). The Halo template writes `reasoning_content` as a `to=self` segment (`muse-glimmer-reasoning-effort.jinja` assistant branch). For base, the reasoning texts already saved in `preds-base.jsonl.gz` can be reused, so nothing has to be regenerated.
- **Effort for each design.** Run (b) and (a) at `reasoning_effort: low`, the trained level. Because the prefill forces `to=user`, effort only changes the system line. An optional base run at `high` costs one more base pass. Run (c) at the effort of the generation that produced the reasoning: low for the saved base rows, and the jury's default (high) for v2.
- **Built-in check for (b).** For SR, design (b) is the same prompt as the first inline line, so tuned's (b) P(SR) must match the inline value within serving noise. Identical requests already differ by |ΔP| up to 0.027 at the 99th percentile (median 0, `q5_photo.out`), so use a tolerance of 0.03. For the other classes, compare tuned AUROC under (b) with the inline AUROC. If they agree, jumping to `AFIB:` without the earlier lines (a format the LoRA never saw) does no harm.
- **If v2 puts heart rate first** (§3, fix 2), `SR:` is no longer the first answer line, so this check holds only for the pilot and an SR-first format.
  - On an HR-first v2, the inline `SR:` is conditioned on the generated `Heart rate:` line, so (b) P(SR) will not equal it.
  - Run the check on `Heart rate:` instead: prefill `Heart rate:` and compare the first number token with the inline read. Or prefill the model's own HR line before `SR:`, which is design (a).
- **Token ids.** In the trained answer, the word after `NAME:` is a single token, ` yes` = 19690 or ` no` = 916 (`q1_probe_design.out`). Glimmer's tokenizer contains plain "yes"/"no" (8628/1537), but they cannot follow ":" in our format. They are in the id list only as a safety net.
- **Prefill and the first answer token.** For tuned, (b) skips the routing token. Agent F found the model learned `=user` there (`supervision/agent-notes/r3-forgetting.md`). A v2 that reasons first is therefore off-distribution under (b). That is acceptable for a perception metric, but report (b) and (c) side by side for v2.

**Not verified on a GPU.** `continue_final_message` with an image part on the live server; prefix caching across the nine probes per image and per LoRA adapter; the cost below. The render was checked on CPU only, as in r2 (`r2-serving.md:7,85,353`).

### Cost of re-scoring fold 9 [estimate]

- **Requests.** 500 ECGs × 2 variants × 2 models × 9 classes = 18,000 one-token requests. With prefix caching, that comes to about 2,000 image prefills of 4,214 tokens (8.4M tokens), plus about 10 new tokens per probe. Blank and text-only add 2 prefixes; shuffled adds 1,000 more prefills if wanted.
- **Time and money.** The tuned predict pass (about 1,500 prefills plus 59 decode tokens each) cost about $1.5 (README "Cost"). On one server with `--enable-lora` and `--workers 32`, the probes should take 20–30 min of one B200, **about $2–4**. Design (c) for base adds about 600 tokens per prefill and roughly $1 more.

### What the writeup should lead with

1. **Decision metrics from free generation at the jury's default effort.** These are what users see and the jury reruns. Report:
   - superclass macro-F1;
   - exact-set accuracy and Jaccard;
   - per-class sensitivity and specificity with Wilson CIs;
   - HR MAE.

   Base must be averaged over three seeds, because its decisions flip (above). **No ECG prediction exists at `high` yet.** All pilot preds are at `low`.
2. **Probe AUROC, design (b)**, as the ranking metric comparable with the PTB-XL literature. Name it "teacher-forced per-class probe, no reasoning".
3. **Jaccard** stays as a secondary set metric. Do not lead with it: it is not standard in the ECG literature, and a constant answer can score well on it.

## 2. Blank and no-image hallucination

### Measured (`q2_blank.out`)

- `predict.py:32-34,214-221` (`SHARED_CONDITIONS`) sends each distinct blank or text-only request **once** and copies the answer to every row. All blank requests share one size, 2016×1568. The 1,000 rows are therefore **two greedy answers**:

| | White page | No image |
|---|---|---|
| Tuned | `SR: yes … MI: yes … Heart rate: 62 bpm \boxed{MI}` | same, 60 bpm |
| Tuned P(yes): SR / MI / NORM / CD | 0.85 / 0.53 / 0.27 / 0.35 | 0.85 / 0.56 / 0.17 / 0.35 |
| Base | all `no`, `Heart rate: 0 bpm`, `\boxed{}`; reasoning says "The image is blank white. No ECG visible" | all `no`, 0 bpm |

- **Cause.** Every training row contains an ECG and a full read, so the model has no "no ECG" answer. What it outputs on empty input is not simply the label prior [hypothesis]:
  - SR 0.85 fits the 78% train prevalence.
  - MI 0.53 sits far above its 27%, and NORM 0.27 below its 45%.

  How often it hallucinates across *varied* empty inputs is unmeasured (n = 2).

### Fix

- **Share.** About 3% of the ECG rows, roughly 500 of 17–20k, split into three thirds:
  1. **Blank and near-blank:** white, grey, off-white, and gradient pages at several sizes and aspect ratios. Include **ECG grid paper with no traces**, the hardest negative.
  2. **Non-ECG images:** generated locally with no downloads, such as matplotlib charts, text pages and random photos-of-paper renders. Licence-clean.
  3. **Unreadable ECGs:** kit renders past the readability limit. The round-1 renderer already has an `unreadable` tier with rules: effective px/mm below 3 or blur above 1.2 mm (`research/02-rendering.md:267-268`, `samples-new/*_unreadable.*`).
- **Target text.** One line, then an empty box:
  `Unreadable: no 12-lead ECG is visible in this image.\n\boxed{}`
  Use variants by cause, for example "the ECG is too blurred to read". Do **not** train base's "all no, 0 bpm": "SR: no, NORM: no" are claims about a heart, and "0 bpm" is a heart rate.
- **No-image rows can be trained, given one schema.** The `images` column is dropped only when separate datasets with different schemas are concatenated (`halo/data/sources/corpus.py:208-216`, per review 15). v2 already needs one unified schema, with `images: []` on text rows, for agent F's text replay, and `VLMDataCollator` handles such rows (`halo/data/collators/vlm.py:115,150`, per review 15).
  - In that schema, a small share of text-only abstain rows (question with no image, then the `Unreadable:` answer) can sit beside the image rows.
  - As a second line of defence, the demo and generator clients should still refuse an ECG request without an image before calling the model.
- **Parser and eval.**
  - Add `abstained = text.lstrip().startswith("Unreadable:")` to `parse_answer`.
  - On real ECGs, count an abstention as wrong on every positive, and report the abstain rate as coverage, as HR coverage is reported now.
  - On controls, report two numbers: the **abstain rate** (target ≥ 95%) and the **false-read rate** (any `yes`).
  - Probes, design (b), are unaffected because they force `NAME:`.
  - The first answer token, `Unread…` against `SR`, gives a free abstention score. Under an HR-first format (§3, fix 2) the comparison becomes `Unread…` against `Heart`. Read the same position, the first token after `to=user<|message|>`, with both token ids requested.
- **Generator.** Keep the jury's fresh items as ECGs. A small abstain slice (about 2%) in the eval command could show the behaviour, but report it apart from the headline.
- **Demo.** Show "This doesn't look like a readable 12-lead ECG" and no statements.

### Verify (cheapest)

- After v2, build about 200 varied controls (50 per type above, plus 50 photo-tier ECGs that should *not* abstain). Turn off `SHARED_CONDITIONS` for them, or give each a distinct size. Cost: about 5 min on the eval server, under $1.
- Gate: abstain on 95% or more of the controls, and on 1% or fewer of the clean and 3% or fewer of the photo fold-9 ECGs.

## 3. Rare classes and gate D7

### Measured (`q3_rare.out`, `q3b_hr_thresholds.out`, `q3c_hr_cuts.out`)

**Prevalence:**

| | SR | AFIB | STACH | SBRAD | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|---|---|
| Pilot train, 2,000 | 1,566 | 153 | 58 | 58 | 902 | 532 | 489 | 439 | 228 |
| Folds 1–8 eligible, 17,084 | 13,392 | 1,160 | 653 | 508 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| Fold 9 val, 500 | 395 | 30 | 18 | 17 | 222 | 122 | 127 | 110 | 64 |

The prevalence in the train sample and in val is the same, about 3–13% for the rare classes. The pilot drew only 58 STACH and 58 SBRAD; folds 1–8 hold 11× and 9× more.

**Tuned, clean, at its own yes/no:**

| Class | Sensitivity [Wilson 95%] | Specificity |
|---|---|---|
| HYP | 0/64 = 0.00 [0, 0.06] | 1.00 |
| SBRAD | 0/17 = 0.00 [0, 0.18] | 1.00 |
| STACH | 2/18 = 0.11 [0.03, 0.33] | 0.99 |
| AFIB | 7/30 = 0.23 [0.12, 0.41] | 0.94 |
| CD | 0.30 | 0.90 |

- **HYP is a threshold problem, not a reading problem.** HYP AUROC is 0.73, yet the model never says yes.
- **POST HOC, split-half F1 thresholds on P(yes)** (fitted on one patient half, scored on the other, 10 splits × 2): HYP sensitivity 0 → 0.44, CD 0.30 → 0.66, superclass macro-F1 0.424 → 0.529.
- **STACH's own line ranks well but sits at the wrong operating point.** AUROC is 0.95. At split-half thresholds it reaches sensitivity 0.69 at specificity 0.93 (F1 0.17 → 0.36).
- **AFIB is the one class no threshold helps:** F1 0.22 → 0.20, AUROC 0.83.
- **HR-derived STACH and SBRAD suffer from HR shrinkage.** The model's HR shrinks toward the mean: OLS gives pred = 11.1 + 0.863 × true, r = 0.94.
  - True STACH at 101–124 bpm is read as 93–131, 16 of 18 at or below 108.
  - True SBRAD at 43–49 is read as 55–58.
  - Of the records with true HR > 100, only 43% are read above 100.
  - The 4.0 bpm MAE hides this, because 72% of records are in the middle range (MAE 3.4).

**Gate D7 rhythm balanced accuracy, single-rhythm ECGs (n = 460), PTB-XL labels as is:**

| Rule | Clean | Photo | Per class (clean) |
|---|---|---|---|
| Alp's rule, argmax P(yes) | **0.347** | 0.334 | SR .95, AFIB .27, STACH .17, SBRAD .00 |
| POST HOC: AFIB line, then own HR > 100 / < 60 | 0.491 | 0.477 | SR .86, AFIB .23, STACH .17, SBRAD .71 |
| POST HOC: same with ≥ 100 / ≤ 60 | 0.530 | 0.483 | SR .78, SBRAD .94 |
| POST HOC: logit adjustment by train prior | 0.338 | 0.333 | no change |
| POST HOC: split-half multipliers on P(yes) | 0.423 (0.39–0.46) | 0.473 (0.41–0.53) | SR .62, AFIB .21, STACH .28, SBRAD .58 (photo: .77, .06, .73, .34) |
| POST HOC: split-half linear de-shrink of HR, then the 60/100 rule | 0.537 (0.47–0.65) | 0.500 (0.44–0.54) | SBRAD .94, STACH .19 |
| POST HOC: split-half fitted HR cuts (lo 56–63, hi 92–99) | **0.569** (0.45–0.69) | 0.549 (0.45–0.65) | SR .80, AFIB .24, STACH .40, SBRAD .84 |
| Base, Alp's rule | 0.384 / 0.407 (two runs) | | |

- Alp's README gives 0.50 / 0.49 for the HR rule. I get 0.491 / 0.477 with strict inequalities and 0.530 / 0.483 with inclusive ones, so the README number sits between the two.
- **Labels matter (see §4).** Under the rate-consistent labels the same HR rule reads 0.449 / 0.425 (`q4b_relabel_effect.out`). Under PTB-XL's labels, the 60-bpm rule passes SBRAD by giving up SR recall (0.95 → 0.78–0.86): 75 SR-labelled val records sit below 60 bpm.
- **Under the argmax-style D7 rules tried, STACH and AFIB bind.**
  - STACH reaches 0.15–0.24 under the HR rules, 0.40 with fitted cuts and 0.28–0.73 with multipliers.
  - AFIB reaches 0.06–0.27.
  - None of the rules tried clears 0.50 reliably: the split-half ranges cross 0.50 in both directions. So the HR rule is *not* a gate pass.
  - Each half holds about 9 STACH and 15 AFIB cases, so these estimates are very noisy.
  - STACH's own line, at its own threshold (0.69 / 0.93 above), beats every HR-derived STACH. Deriving STACH from HR only pays if v2 cures the HR shrinkage.

### Fixes, ranked (training-side first)

1. **More rare-class rows and HR tails, with factors set after the §4 relabel.** Under the relabel, folds 1–8 (16,499 kept rows) hold SR 72.5%, AFIB 7.0%, STACH 4.2% and **SBRAD 15.3%**. So SBRAD needs no oversampling (`q8_followups.out`).
   - Oversample STACH about 2.5×, AFIB about 1.5× and HYP (12.4%) not at all, so every class is at least about 10% of rows.
   - Also oversample records with HR > 105, to fix the shrinkage at the top. The relabel already adds the low tail.
   - Since §3 shows the operating point is the main problem, also weigh fix 4's thresholds for the writeup.
   - *Risk:* the prior shifts toward over-calling. Recheck specificity.
   - *Verify:* the v2 pilot run (below). Gate on per-class sensitivity on held-out fold 9, plus the HR slope (target ≥ 0.95, from 0.863) and the tail MAE.
2. **Heart rate first in the answer**, with the rhythm lines after it and consistent with it under §4's relabelling.
   - The SBRAD/STACH lines then become a deterministic function of the row's own HR line. Training teaches the model to copy its own number.
   - Check the rows: every training row must satisfy `STACH ⇔ HR > 100 and sinus`. With PTB-XL labels as they are, 2,548 rows break this, which is why §4 matters.
   - *Risk:* this changes `report.py`'s format, so `parse_answer`, the generator and the demo must change together.
3. **Derive STACH/SBRAD from the HR line in post-processing.** This is deterministic and clinically transparent, and it is the inference-time twin of fix 2.
   - It is a **bet that v2 cures the HR shrinkage**. On the pilot, HR-derived STACH (0.17–0.40) is worse than STACH's own line at a threshold (0.69).
   - *Verify:* free, from the v2 preds. Compare STACH and SBRAD from their own lines with the same classes derived from the HR line, and keep the better one.
4. **Thresholds on P(yes)**, tuned on half of fold 9 and frozen before fold 10.
   - Thresholds help only metrics that score a probability. They do not change the yes/no lines or `\boxed{}` a user sees.
   - They stop working once v2 reasons, because the P(yes) after reasoning saturates.
   - Use them for the probe-AUROC table and per-class operating points in the writeup, not as the product fix.
5. **Class-balanced sampling or loss reweighting.** I found no per-class loss weight in the pilot config, and did not search Halo's SFT source for one [unchecked]. Oversampling (fix 1) is the practical form.

**Cheapest verification for 1 + 2 + 3:** one v2 pilot, about 2,500–3,000 rows. Use the same 2,000 base rows plus about 600 oversampled rare-class and HR-tail rows, the HR-first format and the relabelled lines. At 1344×1008 this is about 20–25 min and $3–4 of training plus about $1.5 of predict; at 2016×1568 about 2.2× that. It can share the run with the forgetting fixes (replay), with ECG metrics read from the same fold-9 preds.

## 4. SR labels under 60 bpm, and records with no rhythm label

### Measured (`q4_sr_labels.out`, `q4c_hr_dist.out`)

| Count | All PTB-XL (21,799) | Eligible (superclass + HR, 21,388) | Fold 9 | Fold 10 |
|---|---|---|---|---|
| "SR" with 12SL HR < 60 | **2,551** | 2,548 | 243 | **261** |
| … of which 12SL says SBRAD/MSBRAD | 2,516 | 2,513 | | |
| "SR" with HR > 100 | 65 | 60 | | |
| PTB-XL SBRAD / STACH | 637 / 826 | 635 / 818 | | |
| No SR/AFIB/STACH/SBRAD label | 2,074 | 1,750 | 183 | **196** |

- **The no-label records**, eligible pool:
  - 767 carry SARRH (sinus arrhythmia, which is a sinus rhythm);
  - 767 carry no PTB-XL rhythm statement at all;
  - the rest carry SVARR 151, SVTAC 20, AFLT 19, BIGU 18, PSVT 9, PACE 7, TRIGU 5. For these, "all four no" is correct.
- PTB-XL never puts SR together with SBRAD, STACH or AFIB: 0 records each. The rhythm codes are mutually exclusive.
- Neon's ~2,551 and Ege's 196 + 261 in fold 10 are **all confirmed**. The two counts were not in conflict: Neon's is all of PTB-XL, Ege's is fold 10 only.
- **PTB-XL's SBRAD is "marked" bradycardia.**
  - 12SL HR quantiles, 5/25/50/75/95: SBRAD 42/46/49/52/59 bpm; SR < 60: 51/54/56/58/59.
  - Below 50 bpm there are 401 SBRAD records against 5 SR. At 50–60 bpm SR dominates.
  - So the PTB-XL label is learnable (about HR < 52), but it contradicts the question's own definition, "SBRAD (sinus bradycardia)" at the standard 60 bpm.
- **In the pilot.** The 2,000 train rows held 329 records under 60 bpm: 233 labelled SR, 56 SBRAD. On the 75 fold-9 SR records under 60 bpm, the tuned model says SR yes 74 times and SBRAD yes 0 times. It learned the convention.

### Recommendation: relabel in training, and report both conventions in eval

- **Training.**
  - Where PTB-XL says SR, 12SL HR < 60 and 12SL says SBRAD or MSBRAD (2,513 records), set SBRAD yes and SR no. This keeps PTB-XL's mutually exclusive codes.
  - Do the same for STACH where 12SL says STACH and HR > 100.
  - Count SARRH as SR yes.
  - Drop the records with no rhythm statement: 585 in folds 1–8, 3.4% (`q8_followups.out`). Every answer has rhythm lines, so per-line masking is not possible in Halo SFT (agent F found no knob for extra ignored label tokens).

  This makes the rhythm lines consistent with the HR line (fix 2 in §3). It also removes the contradictory "SR: yes, SBRAD: no, Heart rate: 55 bpm" rows a jury member would find when reviewing 100 data rows.
- **Why not mask the conflicting rows instead?** Dropping 2,548 rows (15%) loses data, and the bradycardia examples are exactly the tail §3 needs. Relabelling uses an automatic label from the same PTB-XL+ release, applied by a rule anyone can audit.
- **Eval.** Pre-register *one* primary label set for fold 10 before running it. I recommend the rate-consistent set, because it matches the question text. Also report the PTB-XL-as-is numbers for comparison with the literature, and list the 261 + 196 fold-10 records as a slice.
- **Risk.** The relabelled model will score worse on PTB-XL-as-is SBRAD and SR. That is expected, and the writeup should say so.
- **Verify.** Free: count that every relabelled train row satisfies the rate rule. On GPU, it rides in the v2 pilot (§3).

## 5. Photo per-class loss

### Measured, paired on the same 500 ECGs (`q5_photo.out`)

| Class | Sensitivity clean → photo (exact McNemar p) | Specificity clean → photo (p) | AUROC diff [95% CI] |
|---|---|---|---|
| CD | 0.300 → 0.173 (b = 23, c = 9, **p = 0.020**) | 0.895 → 0.944 (**p = 0.001**) | +0.010 [−0.033, +0.056] |
| AFIB | 0.233 → 0.167 (b = 4, c = 2, p = 0.69) | 0.940 → 0.945 | −0.022 [−0.050, +0.008] |
| NORM | 0.815 → 0.842 (p = 0.15) | 0.824 → 0.788 (p = 0.031) | |
| STACH | 0.111 → 0.222 (p = 0.50) | 0.992 → 0.979 (p = 0.031) | |
| STTC | 0.441 → 0.512 (p = 0.11) | | +0.020 [−0.011, +0.051] |

- **HR MAE:** 4.04 → 4.61, paired difference +0.57 [0.29, 0.86] bpm.
- **Noise floor:** tuned flips at most 3 decisions per class between identical requests (1 of 110 on CD positives), so the clean–photo differences are real model differences.
- **Multiplicity:** 18 McNemar tests (9 classes × sensitivity and specificity). Bonferroni at 0.0028 keeps only the CD specificity rise.

### Cause and fix

- **CD on photos is a shift in operating point.** The model becomes more conservative: sensitivity falls, specificity rises, AUROC is unchanged. At split-half thresholds, CD F1 is 0.47 on clean and 0.47 on photo (`q3b_hr_thresholds.out`), so the reading ability survives.
- **The AFIB drop is not significant.** Thirty positives cannot detect a change of 0.07. Fold 9's eligible pool (2,146 records) holds 147 AFIB, about 5× more, which helps but is still underpowered for a change that small [estimate].
- **HR on photos is slightly worse.** The rotation (up to 5°) and the wrinkles blur the time axis [hypothesis].

**What helps, ranked:**
1. **Fix the operating point**, not the photos: rare-class oversampling (§3) and one threshold shared by clean and photo. Avoid a per-variant threshold, because the variant is unknown at inference.
2. **Keep the 50% photo share, but vary the photo style.** The kit's wrinkles and augmentation are a single family. Add the round-1 renderer's perspective, blur and JPEG tiers (`research/02-rendering.md`).
3. **Resolution: no evidence either way** (§6). Photos lose effective px/mm to the background margin and to perspective; round 1 measured a median of 5.6 px/mm on mild/hard photos at a 2,048-token cap (`research/02-rendering.md:206`). Going down to 1344×1008 would cost photos more than clean pages [hypothesis].

**Verify cheaply:**
- Score the v2 pilot on clean against photo with the same paired McNemar, plus F1 at fixed thresholds. Pre-register CD and HR as the only two photo hypotheses.
- For AFIB, an enriched slice of all 147 fold-9 AFIB records × 2 variants costs about $0.5 of predict.

## 6. Resolution and the 2,048-token sliding window

### Measured (config files fetched from the hub; `q7_row_layout.out`)

- **`config.json` was not in the backup.** `dl-r2-glimmer-tok/` holds only tokenizer files. It was fetched from `huggingface.co/meta-models/Muse-Glimmer-30B/resolve/1297fd7…/config.json` (sha256 `5a9df2d8…`) into `r3/ecg-quality/dl/`.
- **Text decoder.** `text_config.sliding_window = 2048`. `layer_types` holds 39 `sliding_attention` and 13 `full_attention` layers; the full ones are layers 3, 7, …, 51, and those 13 have `layer_rope_theta = 0` (NoPE). This matches `agent-docs/models/muse-glimmer.md:9`.
- **Vision tower.** It has 37 `window_attention` and 13 `full_attention` layers, with patch 14 and merge 2 (`config.json` `vision_config`). `processor_config.json:18-20` sets `max_image_tokens` 4,096, merge 2 and patch 14. So the ~4k-token images we train on sit inside the release's designed range.
- **The row layout is exact.** 42 tokens come before the image: system block with `Reasoning strength: low.`, `# Valid recipients…`, user header. The image takes 4,034 tokens (`<|image_start|>` + 4,032 + `<|image_end|>`). 197 tokens follow: question plus answer. Total 4,273, which equals `usage.total_tokens` in the preds; prompt 4,214, which equals `usage.prompt_tokens`.

| Size | Grid | Image tokens | Row tokens | px/mm (x, y) on the kit's 279.4 × 215.9 mm page | Aspect vs page 1.294 |
|---|---|---|---|---|---|
| 2016×1568 (pilot) | 72×56 | 4,032 | **4,273** | 7.22, 7.26 | 1.286 |
| **1344×1008** | 48×36 | 1,728 | **1,969** | 4.81, 4.67 | 1.333 (3% horizontal stretch) |
| 1372×1064 | 49×38 | 1,862 | 2,103 | 4.91, 4.93 | 1.289 |
| 1120×868 ("low") | 40×31 | 1,240 | 1,481 | 4.01, 4.02 | 1.290 |

**Corrections to supervisor review 12, S2:**
- The 1344×1008 row is **1,969** tokens, not about 1,945. It fits under 2,048 by only **79 tokens**. Any reasoning turn, a longer answer or an abstain explanation pushes it over.
- The token ratio is 4,273 / 1,969 = **2.17×**, not 2.3×.
- 1344×1008 has a 4:3 aspect and stretches the page 3% horizontally. 1316×1008 (47×36 = 1,692 patches, aspect 1.306) keeps the aspect closer at the same budget.

### Does 1344×1008 help or hurt? [hypothesis, with reasons]

- **The case for "the window truncates half the ECG" is weaker than Neon's review states.**
  1. The vision tower's 13 full-attention layers mix every patch with every other before the LM sees them, so each image token already carries global context.
  2. The 13 full decoder layers see the whole sequence, and stacked windowed layers relay information further.
  3. The release ships with images up to 4,096 tokens, so it was presumably trained with images longer than the window.

  Still, at 2016×1568 the answer tokens attend *directly*, in the windowed layers, to only the last 1,851 image tokens. If patches are in row-major order, that is the bottom 25.7 of 56 patch rows, about 46% of the page [hypothesis about patch order]. With the kit's 3×4+II layout, whose top ~35% is empty grid (`research/02-rendering.md:138`), that covers the rhythm strip and the lower lead rows. It excludes the top row (I, aVR, V1, V4). V1 matters for bundle branch block (CD) and the Sokolow–Lyon criterion (HYP), the two weakest superclasses [hypothesis, suggestive only].
- **Against 1344×1008.** It gives 4.7–4.8 px/mm, below the kit's ≥ 5.9 px/mm (150 dpi) advice. HR is not limited by resolution (round 1: about ±1–2 bpm at 4–6 px/mm). P waves and small QRS notches are the fragile part, and photos lose more (`research/02-rendering.md:203-207`).
- **Net.** The 2.2× saving in training and eval cost is certain. The accuracy effect is unknown and could go either way.

### Cheapest A/B

- **Arm B.** The same 2,000 train records, photo draw and config as the pilot (`--size` set to a new `"mid": (1344, 1008)` entry in `render.py:26`), with `max_length: 2304`.
  - Training: about 42 × 1,969 / 4,273 ≈ 19–25 min, **about $3–4**.
  - Rendering: Modal CPU, about $1.
  - Predict on the same fold-9 500 × 2 variants at 1344×1008: **about $1**.
- **Arm A.** The existing pilot adapter and preds, already paid for.
- **Compare (paired, on the same ECGs).**
  - Superclass macro-F1 and per-class AUROC. Inline P(yes) is like for like here, because neither arm reasons.
  - CD and HYP AUROC, which test the top-row hypothesis.
  - HR MAE, clean against photo.
- **Decision rule, set in advance:** adopt 1344×1008 if superclass macro-AUROC is no lower than −0.01 (paired-bootstrap CI lower bound above −0.03) and photo HR MAE is within +0.5 bpm.
- **Caveat.** One seed per arm, and seed-to-seed spread of this LoRA is unknown. The test can only catch large losses. If the arms land within 0.02, take the cheaper one.
- **Optional free pre-check.** Run the *existing* adapter on fold 9 at 1344×1008, about $1.5. The adapter was trained at 2016, so a drop would be uninterpretable. A *non-drop* would be strong evidence that resolution is not what limits accuracy.

## 7. Token cost

### Measured

- The **4,273** tokens per row is exact: 42 + 4,034 + 197 (`q7_row_layout.out`; the same as `usage.total_tokens`, `q7_prompt_tokens.out`). The plan's 1,400 was low by 3.05×.
- At 1344×1008 a row is 1,969 tokens; at 1120×868, 1,481.

### Full SFT per epoch [estimate] (`q7_cost.out`)

**Throughput:** the pilot trained 8.55M tokens in 42 min of wall time on one B200, model load and three evals included, so at least **3,391 tok/s**. Halo's doc gives 2,505 tok/s/GPU for text LoRA on B300 (`muse-glimmer.md:73`).

**Replay rows:** about 2,000 tokens each [estimate from `r2-geneval.md:273`].

**Price:** list $7.49/h (`r2-geneval.md:42`). The pilot's own $6.5 per 42 min implies $9.29/h.

| ECG rows + replay rows | 2016×1568 | 1344×1008 |
|---|---|---|
| 17,084 + 5,000 | 83.0M tok, 6.8 h, $51–63 | 43.6M tok, 3.6 h, $27–33 |
| 17,084 + 5,695 (25%) | 84.4M, 6.9 h, $52–64 | 45.0M, 3.7 h, $28–34 |
| 20,000 + 5,000 | 95.5M, 7.8 h, $59–73 | 49.4M, 4.0 h, $30–38 |
| 20,000 + 6,667 (25%) | 98.8M, 8.1 h, $61–75 | 52.7M, 4.3 h, $32–40 |

- **Caveats.**
  - Tokens/s at shorter rows may differ, because batch 1 leaves a fixed cost per row: the frozen vision tower still runs forward on 16,128 pre-merge patches at 2016 against 6,912 at 1344. That could make the 1344 column 10–30% cheaper or dearer [estimate].
  - The table assumes the text-replay/image concatenation limit is solved (agent F).
  - Eval and predict passes are extra.
- **Budget.** At 2016×1568 one full epoch takes about 30% of the ~$200 total. At 1344×1008 it takes about 15%, and leaves room for a second seed or a second epoch.

---

## Ranked fixes

| # | Fix | Problem | Cost | Risk | How to verify |
|---|---|---|---|---|---|
| 1 | Independent probe (b) for base, pilot and v2, plus decision metrics with 3 base seeds | AUROC not like for like | $2–4 GPU, about 1 h of code (new `independent_probe_request`; relax the earlier-lines check in `glimmer_serving.py:256-259`) | Prefill without earlier lines is off-format for the LoRA | Tuned (b) P(SR) equals inline P(SR) within 0.03 (serving noise); (b) AUROC close to inline AUROC for tuned |
| 2 | Oversampling from all folds 1–8, factors set after the relabel (STACH ~2.5x, AFIB ~1.5x, HR>105 tail) | STACH/AFIB/HYP sensitivity; HR shrinkage | Data only; adds about 10% rows | Over-calling | v2 pilot: sensitivity per class; HR slope ≥ 0.95 |
| 3 | Rate-consistent relabel (12SL-agreed SBRAD/STACH, SARRH→SR, drop no-statement rows) | SR < 60 contradiction; no-rhythm rows | Free (CPU) | Lower PTB-XL-as-is SBRAD/SR scores | Script check: every row satisfies the rate rule; dual-label fold-10 report |
| 4 | HR first, rhythm lines after it; STACH/SBRAD derived from the HR line | STACH/SBRAD | Format change in `report.py` + parser + generator + demo | Breaks compatibility with the pilot preds. It also moves the probe (b) SR self-check and the abstain first-token comparison (§1, §2) | v2 pilot D7 under the pre-registered label set |
| 5 | About 3% abstain rows + client no-image guard + parser `abstained` | Blank hallucination | Data only (local renders); about 1 h of code | Over-abstaining on photos | 200 varied controls: abstain ≥ 95%; real ECGs ≤ 1–3% |
| 6 | 1344×1008 A/B | Window, cost | about $5 | Lower px/mm on photos | Paired fold-9 comparison with the rule above |
| 7 | Photo-style variety + one shared threshold | Photo CD shift | Data only | none known | Paired McNemar on CD and HR only |
| 8 | Thresholds tuned on half of fold 9, frozen before fold 10 | Operating points in the writeup | Free | Do not carry over to reasoning v2 | Held-out half |

Fixes 2–5 and 7 fit into **one** v2 ECG pilot, which can share a run with agent F's replay fix. That pilot costs about $5–9 at 1344×1008 or about $10–18 at 2016×1568, including predict, and it answers questions 2–5 together. Run fix 6 first or alongside it, because it decides the resolution for both the pilot and the full run.

## Open questions and what I could not check

- **No GPU run of anything.** Probe rendering is CPU-only. Prefix caching with LoRA and image prefixes, and the cost estimates, are unverified.
- **No ECG prediction exists at the jury's default effort (high).** The pilot's ECG skill at `high` is unknown. Agent F's probe shows the LoRA never reasons on text at high; ECG at high is untested.
- **Seed-to-seed spread of the LoRA training is unknown.** Every A/B here is one seed per arm.
- **The pilot's 2,000 train ids are rebuilt by rule, not read from the run.** The val ids match exactly, and the train rebuild used the same code and seed, but the volume's `train.jsonl` was not available.
- **The patch order (row-major) behind the "which part of the page the window sees" estimate is assumed.** It was not read from the processor code.
- **How varied the blank behaviour really is** remains unknown: only 2 distinct requests exist.
- **Whether `logprob_token_ids` and `continue_final_message` combine on a multimodal chat request** in vLLM 0.32 is unverified. r2 verified each on CPU or in source, separately.
- **Every fold-9 rule in §3 is POST HOC.** The split-half numbers are out-of-half, but the rules themselves were chosen after seeing these preds.
