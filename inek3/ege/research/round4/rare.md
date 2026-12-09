# r4-rare (agent L): rare classes and label quality

9 Dec 2026, first cut ~04:15 TR, revised ~04:25 TR. Inputs: the fold-9 preds of base, pilot, R and M (`preds-*.jsonl.gz`, 500 ECGs × clean/photo), PTB-XL 1.0.3 metadata, PTB-XL+ (12SL statements and features, Uni-G features), the `inek3/ecg` code at dbe1ceff, and fetched literature and licence pages.
- Scripts and outputs are in `round4/rare/l*.py` with matching `l*.out`. Run them with `python3 -I`; numpy is the only dependency.
- The label patch is in `round4/rare/patch/inek3/ecg/`. Its diff against dbe1ceff is `round4/rare/r4-rare-patch.diff`. Apply it from the `halo-private` root with `git apply -p1 r4-rare-patch.diff`. I checked this on a clean copy of dbe1ceff: the patched tree is identical to mine, and 46/46 unit tests pass on CPU. The diff also adds the 12SL statements download to `inek3/modal/ecg_pipeline.py::fetch`: the volume had only `12sl_features.csv`.
- Nothing ran on a GPU. Every rule fitted on fold 9 is **POST HOC**.
- R and M were predicted at **low** effort (review 19). M reasons on every row, so M is compared on decisions only.

## 10-line answer

1. **R fixed the heart-rate shrinkage on average.** The fit is pred = 1.1 + 0.996 × true, against 11.1 + 0.863 × true for the pilot. True HR > 100 is read above 100 on 23/30 records (pilot 15/30) (`l1`).
2. **The HR line agrees with the rhythm line written before it, and snaps to it (new, `l8`).** Near 100 bpm, the error depends on which line R wrote:
   - where it wrote "SR", 7 of 8 true > 100 records are read ≤ 100 (error −4.9);
   - where it wrote "STACH", 9 of 9 true ≤ 100 records are read > 100 (error +6.8);
   - reads avoid 101–104 (2 rows, against 19 at 105–110).

   The low band shows the same snapping, to 55 or 60 (90 of 139 rows).
   - Conditioning on the written line alone would also fit shared perception noise: a trace seen as 108 gives both "STACH" and "108".
   - Smooth noise would not empty the 101–104 band, though. The gap is the evidence for snapping, which review 23 confirmed at matched exact true HR.
   - So the HR line cannot fix the rhythm call when it comes *after* it, and "HR first" is now a measured question, not a style choice.
3. **SBRAD = 0 is the label convention; STACH is bound by the AFIB/SR call.**
   - All 68 R rows with own HR < 60 say "SR: yes", because PTB-XL keeps SR down to about 50 bpm.
   - STACH: R's line already agrees with its own HR (24/24), but 16 of its 41 fast rows say AFIB, and 5 true STACH (12SL 101–109) get "SR" with an HR read of 99–102 (`l2`, `l5`, `l8`).
4. **AFIB has a rate shortcut.** R calls AFIB mostly when the rhythm is fast: 1/18 true AFIB under 90 bpm against 6/12 at 90 or more. Its 19 AFIB false positives have a median 12SL rate of 99 bpm. The trace does carry the signal: the Uni-G RR-variability ratio separates AFIB at AUROC 0.953 (`l6`).
5. **Label noise is a HYP problem, not a rhythm one.** 12SL agrees with PTB-XL positives at these rates (fold 10 / folds 1–8):

   | Class | Agreement |
   |---|---|
   | AFIB | 81% / 88% |
   | STACH | 93% / 96% |
   | SBRAD | 97% / 96% |
   | HYP | **37% / 38%** (70% if voltage-only criteria count) |

   R finds HYP on 6/28 positives where 12SL agrees, and on 3/36 where it does not (`l3`). PTB-XL+ gives the same picture: MCC for LVH is 0.44 and for SBRAD 0.38 (fetched, below).
6. **Label rule, finished and tested.** Use the rate-consistent rhythm lines, on the rounded rate the HR line states:
   - SR under 60 becomes SBRAD, and SR over 100 becomes STACH, where 12SL agrees;
   - SARRH counts as SR;
   - drop the rows with no rhythm statement, and the 59 rows whose label contradicts the rate.

   Folds 1–8 keep 16,439 of 17,084 rows: SR 71.9%, AFIB 7.1%, STACH 4.1%, SBRAD 15.9%, HYP 12.4%. Zero kept rows break the rate rule; under PTB-XL labels, 2,106 do (`l4`).
7. **It only pays if the eval uses the same rule.** The patch writes both label sets to every eval row, and `evaluate.py --truth-rhythms` picks one. Pre-register the rate set as primary for fold 10 and for the generator's fresh items. Under PTB-XL-as-is labels, an HR-consistent model pays in SR recall (0.95 → 0.84) and SBRAD specificity (0.88).
8. **Oversampling.** For the full run, plan B adds about +2,550 extra renders (+15.5%, about $5.8). New renders show the other view, clean or photo, with a new seed. The factors are:

   | Group | Factor |
   |---|---|
   | AFIB ≤ 100 bpm | ×2 |
   | AFIB > 100 bpm | ×1.3 |
   | STACH | ×2 |
   | Non-AF rate > 105 | ×1.5 |
   | HYP | ×1.5 |
   | SBRAD < 50 bpm | ×1.5 |

   The effect size is **unknown for us**. Literature: LVIS rare AP 3.2 → 13.4, and generative-VLM rare recall +3 to +17 points from oversampling; but a LoRA-SFT health benchmark got worse with oversampling on 5 of 6 tasks.
9. **Nothing measured gets AFIB or HYP to 0.30.** Split-half thresholds on R reach AFIB 0.38–0.40 and HYP 0.35–0.39 at specificity 0.87–0.95, but those are writeup numbers, not the product. What remains:
   - the full data (7.6× the pilot's AFIB rows, 9× its HYP rows);
   - oversampling;
   - for STACH and SBRAD, the rate labels, with HR-first order as the tested option (E4).

   R's STACH line is already at 0.44. For SBRAD under the rate labels I have no direct estimate, because item 2 means R's HR-derived 0.56 does not carry over to the rhythm line. Base, scored the same way, gets SBRAD 0.44 under the rate labels (0.76 under PTB-XL), so the rate labels do not inflate base (`l8`).
10. **Gate numbers on the 500 are too noisy to decide on.** With 17–30 positives, a 95% CI is ±0.16–0.22. A fold-9 "rare slice" adds 557 records (about $0.85 of predict per model) and brings it to ±0.05–0.11.

**Rejected for this deadline:**
- **External training data.** CinC 2021 sources are CC BY 4.0, but Georgia and Chapman carry almost no MI codes (7 and 40, against 5,261 in PTB-XL), so their "MI: no" lines would be wrong. G12EC is also our external eval set.
- **"possible X" targets.** They break the P(yes) reader and the parser.
- **HR-first order in the full run without a test.** Item 2 makes it plausible, but it costs the other agents work (probe self-check, abstain first token, generator, demo). Test it in E4 first.

---

## Ranked experiments

Run cost uses Umut's measured 1.10 s per row on arm R (2016×1568, `notes/2026-12-09-HUmutI-full-sft-handoff.md:37`), at $7.49/h.

### E1. Rate-consistent rhythm labels in the full run, with the eval scoring both label sets (adopt now)

- **Hypothesis.** With 2,618 SBRAD rows (against 508) that agree with the rate, the model's SBRAD line learns "sinus under 60". R's STACH line does the same for "sinus over 100", a boundary its training labels already respected: its STACH sensitivity is 0.44 at specificity 0.967.
  - The HR line will agree with whichever rhythm line the model writes (`l8`). That consistency is good for users, but on its own it does not make the SBRAD call right.
- **Hours.** About 30 min of code review and merge. No GPU.
- **Exact change.**
  - Apply `round4/rare/r4-rare-patch.diff`. It touches `labels.py`, `build_dataset.py` and `evaluate.py`, and adds `tests/test_labels_rate.py` and `tests/test_oversample.py`.
  - **Train:** `build_dataset.py --split train --photo-share 0.5 --rhythm-labels rate --twelve-sl /mnt/halo/ecg/raw/ptb-xl-plus/12sl_statements.csv --heart-rates /mnt/halo/ecg/raw/ptb-xl-plus/12sl_features.csv --heart-rate-column HR_Ventr_Global`.
    - The statements file is new on the volume. The patched `ecg_pipeline.py::fetch` downloads it from `physionet.org/files/ptb-xl-plus/1.0.1/labels/12sl_statements.csv`; its sha256 `1199e5cf…0199` matches the release's `SHA256SUMS.txt` and our local copy.
    - **Run `fetch` once before the build.**
  - **Eval splits** (fold 9, fold 10): build with `--rhythm-labels ptbxl --twelve-sl … --heart-rates … --heart-rate-column HR_Ventr_Global`. `--twelve-sl` without `--heart-rates` now fails loudly, where it used to write PTB-XL labels into `rhythms_rate` silently (review 23 S2; tested). Every row is kept and carries `rhythms` (PTB-XL), `rhythms_ptbxl` and `rhythms_rate` (null where the rule leaves the record out). Score with `evaluate.py --truth-rhythms rhythms_rate` (primary) and `--truth-rhythms rhythms` (literature comparison).
  - The rule, in `labels.rate_consistent_rhythms`, works on `round(12SL HR)`, the number the HR line states:
    - SR under 60 → SBRAD if 12SL says SBRAD/MSBRAD, else drop;
    - SR over 100 → STACH if 12SL says STACH, else drop;
    - SBRAD at ≥ 60 → drop;
    - STACH at ≤ 100 → drop;
    - no rhythm label → SR if SARRH; all four "no" if SVARR/SVTAC/AFLT/BIGU/PSVT/PACE/TRIGU; else drop;
    - AFIB and the superclasses are kept as PTB-XL has them.
  - The relabel runs **after** sampling and the photo draw, so a rate build has the same ids, variants and seeds as a PTB-XL build (minus the drops).
  - **Row coverage in eval.** `--truth-rhythms rhythms_rate` leaves out the rows the rule drops: 109 of 2,158 in fold 10 (5%), for *every* metric of that run, and the run logs the count. Report superclass and HR numbers from the default run, which keeps every row, and rhythm numbers from both. Fresh items the rule drops vanish only from the rate run.
- **Cost.** $0 extra; it rides in the full run. Folds 1–8 lose 645 rows (3.8%), which saves about $1.5.
- **Adopt if.** On fold 9 under `rhythms_rate`:
  - SBRAD sensitivity ≥ 0.30 at specificity ≥ 0.90;
  - SR sensitivity ≥ 0.85;
  - HR MAE no worse than R + 0.5 bpm.

  R's own HR, read with the rate rule, gives SBRAD 51/91 = 0.56 at specificity 0.971 under these labels, or 89/91 = 0.98 at 0.891 if "≤ 60" is used. The 38-record gap is R writing "60 bpm" on true 51–59 bpm records (`l1`, see the 60-bpm note under Evidence). `l8` shows the HR line is not independent of the rhythm call, so this is not a forecast for the SBRAD line.
- **Kill if.** Under `rhythms_rate`, SBRAD stays below 0.30, or the model's own HR < 60 rows keep saying SR. That would mean the line does not follow HR, and HR-first order (below) becomes the next step.
- **Main risk (measured at 100 bpm, `l8`).** The rhythm lines come *before* the HR line, and R's HR line already snaps to agree with them. A model that says "SR: yes" on a 57-bpm sinus ECG will then likely write "60 bpm", so the HR line will not rescue SBRAD. R already writes "60 bpm" on 14% of rows (70/500, against 2.4% of training targets), and M on 40% (199/500).
  - **Check** on the full-run preds: the low-band HR error by written rhythm line (`l8`'s table at 60 bpm), and the count of true HR < 57 records read as exactly 60.
  - **If SBRAD stays low**, the fix is HR-first order (E4, arm L-meas).
- **Interactions.**
  - **Generator (Ege):** fresh items must carry `rhythms_rate` built by the same function, or J5 scores the model under the other convention.
  - **Demo:** none.
  - **Abstain agent:** none, since abstain rows have no rhythm lines.
  - **Recipe:** **M cannot do this.** M's HR is never below 60: 199/500 rows read exactly 60, and all 17 true SBRAD read 60 (`l1`). If the team picks M, SBRAD stays at 0 under any label set until M's analysis turn stops rounding to "60".
  - **Writeup:** state the convention change and report both label sets. Fold 10 has 329 rate SBRAD against 63 PTB-XL SBRAD (`l4`).

### E2. Repeat-factor oversampling with new renders (plan B), in the full run

- **Hypothesis.** More rare-class rows, and more fast sinus rows as hard negatives, move the operating point toward yes on AFIB, STACH and HYP, and break the "fast ⇒ AFIB" shortcut.
  - AFIB at ≤ 100 bpm is 804 of the 1,160 folds 1–8 AFIB rows. On fold 9, R finds AFIB under 90 bpm 1/18 times.
  - HYP and AFIB rank well at a threshold (AUROC 0.755 and 0.797, `l2`) but are rarely called. That is a prior or operating-point problem, which oversampling acts on directly.
- **Exact change.** `build_dataset.py --split train --oversample` (in the same patch).
  - `REPEAT_FACTORS`: AFIB ≤ 100 bpm ×2.0, AFIB > 100 ×1.3, STACH ×2.0, non-AF rate > 105 ×1.5, HYP ×1.5, SBRAD < 50 ×1.5.
  - A record gets the largest factor among its groups; the fractional part is a seeded coin.
  - Copy 1 renders the **other view** (clean ↔ photo) with seed + 50M·copy, under its own file `<id>_r<copy>.jpg`.
  - Rows gain a `copy` column for the 100-row review.
  - The first-copy draw is unchanged, which is tested.
  - Use it with `--photo-share` (or a single `--variants` entry). `--variants clean,photo --oversample` gives two first images per record and now fails loudly (review 23 S4; tested).
  - Keep the replay share at 25% of the new total, i.e. about +630 replay rows [estimate; the forgetting agent owns this].
- **Counts** (`l7`, folds 1–8 rate-consistent): 16,439 → 18,967 rows (+2,528 with the seeded coin, +15.4%; the expected value is +2,595, +15.8%). Shares: AFIB 7.1 → 11.0%, STACH 4.1 → 7.1%, HYP 12.4 → 16.6%; SR 71.9 → 65.7%, NORM 45 → 40.6%.
  - Plan A (the LVIS rule at t = 0.15) adds +1,348 rows.
  - Plan C adds +4,836 (AFIB 14%, HYP 20%).
- **Cost.** About +0.77 h and **+$5.8** for 1 epoch at 2016×1568, plus about $1.5 for the extra replay rows [estimate]. Rendering is Modal CPU.
- **Adopt if.** On the rare slice (E3), compared with R:
  - AFIB sensitivity rises and specificity stays ≥ 0.93;
  - AFIB sensitivity at ≤ 90 bpm is > 0.2;
  - HYP sensitivity ≥ 0.30 at specificity ≥ 0.90;
  - NORM specificity falls by no more than 0.03.
- **Kill if.** Specificity on AFIB or HYP falls below 0.90 with no sensitivity gain, or superclass Jaccard falls by more than 0.02 against a run without it. If only the full run is available, compare against R on the same rare slice; the comparison is then confounded with the 8× data (see E4).
- **Literature (fetched; none of it is like for like).**
  - **LVIS** (Mask R-CNN, `arxiv.org/pdf/1908.03195`, §/Table 3b, text-extracted): rare AP 3.2 → 13.4 at t = 0.001. Frequent AP goes 27.7 → 27.1. Over-aggressive t hurts frequent classes (t = 0.1: AP_f 25.5).
  - **Generative VLMs, LM fully fine-tuned** (`arxiv.org/html/2610.21470`, Table 1, Qwen3-VL-2B, single-label 20-way classification): rare-class recall with random oversampling vs none is +4.2 (Food-101), +16.6 (CUB), +6.2 (Aircraft), +3.0 (Dogs), +3.2 (ImageNet), +9.4 (PlantNet). The authors say oversampling did not remove rare-class suppression.
  - **LoRA SFT of 1–3B LMs** on health tasks (`arxiv.org/html/2509.07260`, App. B Tables 7–8): duplication to balance gave **lower** mean macro-F1 on 5 of 6 tasks (e.g. DEP 16.2 → 10.4). These are full balancing and noisy labels, which is why plan B stays mild and HYP, the noisy class, gets only ×1.5.
  - **ECG:** I found no controlled resampling ablation on PTB-XL with per-class effects. Fetched signal-based works either mix in architecture changes or lack the ablation.
  - **So I cannot give a defensible effect size for our setting.**
- **Interactions.**
  - **Abstain agent:** its abstain share is set against the new total.
  - **Scale agent:** +15% rows = +15% time. At 1.5 epochs, oversampled rows are seen about 3 times, which adds over-fitting risk on duplicates; the new-view renders reduce it.
  - **Forgetting agent:** keeps the replay share.
  - **Training-time eval split (Umut's handoff).** With JSONL paths, Halo's eval is a 2% by-row split. A record's second view can land in eval while its first view is in train, so the training-time eval loss will read optimistic. Either give fold-9 rows as the eval split (the handoff's own option), or treat the by-row loss as a smoke signal only.
- **Hours.** About 1 h to merge, plus the render time of 2,595 extra images on Modal CPU [estimate; not measured].

### E3. A fold-9 "rare slice" for every Gate decision (measurement, cheap)

- **Hypothesis.** Gate-1 calls (≥ 0.30 per class) made on the 500 records are dominated by sampling noise. With 17–30 positives, a sensitivity of 0.30 carries a 95% half-width of ±0.16–0.22 (`l7`).
- **Exact change.** Build all fold-9 eligible records that are positive for AFIB, STACH, SBRAD or HYP under either label set: 743 records, of which 557 are not in the current 500.
  - Clean variant only; add photo if the budget allows.
  - Use `--only-ecg-ids`, `--rhythm-labels ptbxl --twelve-sl … --heart-rates …`, so both label sets are scored.
  - Predict with R, with the full-run model and, if useful, the pilot.
  - Specificity still comes from the 500 natural-prevalence records.
- **Resulting positives** (PTB-XL / rate): AFIB 147 / 147, STACH 83 / 92, SBRAD 64 / 314, HYP 268 / 250. Half-width ±0.05–0.11.
- **Cost.** About **$0.85 per model** for clean only [estimate scaled from the ~$1.5 tuned predict pass]. Fold 9 is not in training, so there is no leakage. Fold 10 stays frozen.
- **Hours.** About 30 min to build the id list and the rows, plus 10–15 min of predict per model [estimate].
- **Adopt.** Always. Report Gate sensitivities on the slice, with Wilson CIs.
- **Kill if.** Never, as a measurement. Drop it only if the full fold-9 eligible set (2,146) is predicted anyway, which covers it.
- **Interactions.** The training-time eval subset (Umut's ~200 fold-9 rows) is separate; no conflict.

### E4. Two paired pilot arms: L (E1 + E2) and L-meas (L + agent S's measurement lines, heart rate first), about $18, contingent on G's Experiment 1

**Final arms (review 23 S3).** L-meas replaces my earlier L-HR. It is agent S's E2 merged in: one run tests both "heart rate first" and S's QRS/axis lines, at the same price, and saves S's separate arm (about $9). Each class is read from the lines that bear on it: HR for STACH and SBRAD, QRS and axis for CD.

- **Hypothesis.** `l8` shows R's HR line agreeing with the rhythm line written before it, and the gap at 101–104 bpm points to snapping (see Evidence). So:
  - with the HR line *first*, the rhythm lines are conditioned on a calibrated HR (slope 0.996), and STACH and SBRAD should follow the rate;
  - with it last, SBRAD depends on the rhythm line's own call, as STACH does now (0.44).
- **Base recipe: decided by agent G's Experiment 1** (`research/deep/r4-recipe.md`, about $3–4, runs first).
  - If "M + forced route" is adopted, both arms use M's masked config (`HALO_MASK_TURN_START_ROUTE=76976`) and are scored with `predict.py --answer-route user`, so a winning arm is directly Gate-1 valid.
  - Otherwise both use arm R's config (`pilot-replay-lora.yaml`).
  - Common to both: seed 42, r64, lr 1e-4, accumulation 16, 2016×1568, 25% replay.
- **When.** Only if both arms can report before Gate 1 (21:00 TR) without delaying G's Experiment 1 or the full-run launch. If not, the full run goes with E1 + E2 and the current answer order (the known behaviour), and the `l8` table is read on its preds.
- **Exact change.** Both arms:
  - the same 2,000 train ids via `--only-ecg-ids <pilot_train_ids>`;
  - `--rhythm-labels rate --twelve-sl /mnt/halo/ecg/raw/ptb-xl-plus/12sl_statements.csv --heart-rates /mnt/halo/ecg/raw/ptb-xl-plus/12sl_features.csv --heart-rate-column HR_Ventr_Global --photo-share 0.5 --oversample`.

  That is about 1,920 kept rows plus about 300 extra renders [estimate], with replay rescaled to 25%.
  - **L-meas also gets** `--measurement-lines` from `round4/scale/measurement-lines-on-rare.patch`. Apply my diff first, then S's patch. Both apply cleanly on dbe1ceff, and the stacked tree passes 46/46 tests (checked after this revision).
  - L-meas answers open with `Heart rate:`, not `SR:`. G's `_smoke_check` (which expects `SR:`) and agent A's first-token abstain check must accept that line for this arm.
- **Cost.** About 2,880 s × 1.1 ≈ 55 min of B200 per arm, about $7 each, plus about $2 of predict per arm on the 500 and the rare slice (E3). **About $18 in all, about 1.5 h wall-clock.** Do not also run S's separate E2 arm.
- **Metrics** (rate labels primary, both label sets reported, on E3's slice):
  - sensitivity and specificity for SBRAD, STACH and AFIB, with AFIB split at 90 bpm;
  - CD sensitivity (for S's lines);
  - HR MAE;
  - the `l8` boundary table;
  - superclass Jaccard on the 500, as the no-harm check.
- **Expected under each hypothesis.**
  - *Labels alone work:* L reaches rate-SBRAD ≥ 0.40, and its SBRAD-yes rows read HR < 60.
  - *HR first helps:* L-meas beats L on rate-SBRAD and STACH by ≥ 0.10 each, with HR MAE within 0.3 bpm. Then adopt the measurement block for the full run, and tell the abstain, generator, demo and probe owners.
  - *Oversampling helps:* both arms beat R on the slice for AFIB under 90 bpm (R's level measured first, E3) and for HYP.
  - *Null:* SBRAD under 0.30 in both arms, and AFIB and HYP within ±0.07 of R.
- **Kill.**
  - If L-meas is not better than L by ≥ 0.10 on SBRAD or STACH, and not better on CD by S's own threshold, keep the current order.
  - If either arm loses more than 0.02 of superclass Jaccard against its base recipe, revisit the oversampling factors (plan A instead of B).
- **Caveats.**
  - One seed per arm, and seed spread is unknown. Rhythm effects are read on 91–314 rate positives (slice), so ±0.05–0.10.
  - L-meas bundles HR first with S's QRS and axis lines. A rate-class gain is credited to the HR line on mechanism, not by ablation.

### E5. Rhythm-strip crop as a second image (hypothesis; design only, after Gate 2 if budget remains)

- **Hypothesis.** AFIB needs fine detail: fibrillatory baseline, absent P waves and RR irregularity on the long lead-II strip. Two facts point that way:
  - Arm A at 1344×1008 dropped AFIB to 0.03 from 0.23 (team card).
  - R misses normal-rate AFIB with P(AFIB) = 0.000 (`l5`).

  A second, higher-resolution crop of the bottom strip might help.
- **Exact change.** Add a second image to the user turn: the bottom about 20% of the page at full width, upscaled to 2016 px wide. That is about 72×13 patches, roughly +950 tokens per row, +22% [estimate]. The client crop goes in `predict.py`, the demo and the generator.
- **Cost.** A pilot like E4 at about +22% tokens costs about $9–10. In the full run it adds about $12.
- **Adopt if.** A pilot arm (E4's config plus the crop) raises AFIB sensitivity under 90 bpm on the slice by ≥ 0.15 over arm L, with no photo loss.
- **Kill or risk.** Photos have rotation and perspective, so a fixed crop misses the strip on photo items, and the jury's fresh items run through the same crop. There is no literature support that I fetched. **Not recommended for the full run tonight.**

---

## Label rule (the exact code)

`round4/rare/patch/inek3/ecg/labels.py`, new at the end, against dbe1ceff. The full diff is `r4-rare-patch.diff`.

```python
BRADY_BELOW, TACHY_ABOVE = 60, 100
SINUS_ARRHYTHMIA = "SARRH"
OTHER_RHYTHMS = frozenset({"SVARR", "SVTAC", "AFLT", "BIGU", "PSVT", "PACE", "TRIGU"})
TWELVE_SL_BRADY = frozenset({"SBRAD", "MSBRAD"})
TWELVE_SL_TACHY = frozenset({"STACH"})

def rate_consistent_rhythms(record, twelve_sl):          # record.scp_codes is a new EcgRecord field
    rhythms = set(record.rhythms)
    if not rhythms:
        if SINUS_ARRHYTHMIA in record.scp_codes: rhythms = {"SR"}
        elif record.scp_codes & OTHER_RHYTHMS:   return frozenset()
        else:                                    return None          # drop
    if record.heart_rate is None:                return frozenset(rhythms)
    rate = round(record.heart_rate)                                    # the number build_answer writes
    if rhythms == {"SR"} and rate < 60:   return frozenset({"SBRAD"}) if twelve_sl & TWELVE_SL_BRADY else None
    if rhythms == {"SR"} and rate > 100:  return frozenset({"STACH"}) if twelve_sl & TWELVE_SL_TACHY else None
    if "SBRAD" in rhythms and rate >= 60: return None
    if "STACH" in rhythms and rate <= 100: return None
    return frozenset(rhythms)
```

**Why `round()`.** It keeps the label and the HR line on the same number by construction. 12SL `HR_Ventr_Global` is an integer on all 21,799 PTB-XL records (review 23), so `round()` changes no PTB-XL row today. It guards future float rates, such as the generator's or an R-peak pipeline's. (The first cut blamed fold 9's 51/91 against 89/91 gap on float rounding. That was wrong: the 38 records are true 51–59 bpm records that R reads as "60 bpm".)

**Effect on real PTB-XL** (`l4`, folds 1–8 eligible, 17,084):

| | SR | AFIB | STACH | SBRAD | HYP | rows |
|---|---|---|---|---|---|---|
| PTB-XL as is | 13,392 | 1,160 | 653 | 508 | 2,119 | 17,084 |
| rate-consistent | 11,812 | 1,160 | 677 | 2,618 | 2,032 | 16,439 |

- **Moves:** SR → SBRAD 2,014; none → SR (SARRH) 504; none → SBRAD (SARRH under 60) 108; SR → STACH 33; none → STACH 1.
- **Drops (645):**
  - 585 with no rhythm statement;
  - 1 SARRH record under 60 without 12SL SBRAD (counted in the 586 bucket of `l4`);
  - 37 SR contradicting the rate without 12SL support;
  - 12 SBRAD at ≥ 60;
  - 10 STACH at ≤ 100.
- **Reconciliation with Q (r3):** the 585 drops match exactly. SBRAD is 2,618 against Q's 2,522 because SARRH records under 60 become SBRAD (+108) and rounding moves a few.
- **Fold 10:** 2,049 kept of 2,158. SBRAD 329, STACH 86, SR 1,470.

**Rules considered and not adopted:**
- **HYP.** Keep PTB-XL labels at any likelihood, as the eval scores them. Dropping weak HYP positives (16% have max likelihood ≤ 35) would make the model more conservative against the eval's labels and lower sensitivity, which is the opposite of Gate 1's ask.
- **AFIB from 12SL.** Not used. PTB-XL AFIB is cardiologist-validated, and 12SL agreement is already 88% (MCC 0.89 in PTB-XL+).
- **SR + STACH or SBRAD co-labels.** Not created. PTB-XL never co-labels SR with these (Q, r3), so the codes stay mutually exclusive.

**CPU tests** (`patch/`: `python3 -m unittest discover -s inek3/ecg/tests -t .`): 46 pass, including all 28 existing ones. They cover:
- the rounding edges (59.4 / 59.6, 100.4 / 100.6);
- the CLI guards: `--twelve-sl` without `--heart-rates`, `--oversample` with two `--variants` and no `--photo-share`, and `rate` without `--twelve-sl`;
- 12SL disagreement;
- SARRH, other rhythms and no statement;
- AFIB at any rate;
- that the answer's SBRAD line agrees with its HR line;
- the row columns, `select_truth`, and the oversample factors and renders, including that the first copies stay unchanged.

---

## Decision aids that keep free generation (brief item 5)

| Idea | What it does to the inline P(yes) reader and AUROC | Verdict |
|---|---|---|
| Rate-consistent labels (E1) | No reader change. STACH/SBRAD P(yes) become nearly a step function of the model's own HR, so their inline AUROC is about the decision AUROC of the HR rule. Probe (b) (prefill `SBRAD:`, no HR line) still works; this is ranking information the writeup should show. | Adopt |
| HR-first order | Moves "Heart rate:" to line 1, so every rhythm line is conditioned on it. No reader change. Costs: Q's probe (b) self-check on SR is no longer valid; the abstain agent's first-token comparison changes to `Unread…` against `Heart`; `report.py`, generator and demo change together. But `l8` shows the later HR line snaps to the rhythm call, so with the current order the HR read cannot inform the call. Literature: no paper tests rate-before-rhythm; structured "rhythm → conduction → morphology" thinking gave < 1 F1 point over direct answers (CardioThink, `arxiv.org/html/2605.17308v1`, Table 2: 63.24 → 64.11). | Test in E4 (arm L-meas) before adopting |
| "possible X" targets | The token after `AFIB:` becomes " possible": `resolve_statement_probs` gets no yes/no mass and returns None, `evaluate` falls back to the decision, and AUROC turns into a one-threshold ROC. `parse_answer` reads it as missing, so completeness drops. | Reject |
| An extra "RR: irregular/regular" line before the rhythm lines (from Uni-G RR variability) | Adds a learnable, true intermediate fact (`l6`: AUROC 0.953 for AFIB). It is not AFIB itself: SARRH is above the 1.0 cut 49% of the time and PVC/PAC rows 39%. It needs a format change like HR-first, and the Uni-G RR units were not verified. | Hypothesis; after Gate 2 at most |
| Thresholds on P(yes) | Split-half on R (`l2`): HYP 0.35 (0.19–0.51) at specificity 0.952; AFIB 0.38–0.40 at 0.87–0.90; STACH 0.91 at 0.90; SBRAD 0.74 at 0.91. They do not change the text users see, and stop working once a model reasons. | Writeup only |
| Tie-break | R's inline logits sit on a 1/16 grid (`l2c`: 100% within 0.02 of k/16, 164 distinct values). 145 class-rows tie exactly at P = 0.5 and are always decoded " no" (MI 92, AFIB 18, HYP 2). Ties read as yes: MI sensitivity 0.43 → 0.67 at specificity 0.955 → 0.791; AFIB 7 → 9/30 (`l2b`). This is an MI lever more than a rare-class one: **passed to the recipe agent**. It also means P(yes) thresholds and AUROC work on a coarse grid. | Note |

---

## Evidence

### HR-derived STACH/SBRAD on R (`l1_hr_derived.out`, clean, PTB-XL labels, n = 500)

| Rule | STACH sensitivity (spec) | SBRAD sensitivity (spec) |
|---|---|---|
| Own yes/no line | 8/18 = 0.44 [0.25, 0.66] (0.967) | 0/17 = 0.00 (1.000) |
| Own HR > 100 / < 60 | 14/18 = 0.78 (0.944) | 12/17 = 0.71 (0.884) |
| Same, only where the AFIB line is "no" | 9/18 = 0.50 (0.967) | 12/17 = 0.71 (0.884) |
| HR < 50 (PTB-XL's effective cut) | | 4/17 = 0.24 (0.998) |
| POST HOC split-half cut | 0.88 (0.42–1.00), spec 0.935, cuts 95–105 | 0.49 (0.09–0.78), spec 0.985, cuts 49–53 |
| Photo: own line; HR > 100 or HR < 60 | 7/18; 15/18 | 0/17; 13/17 |

- **Under rate-consistent labels** (patched rule, n = 476): STACH own line 8/20, HR > 100 14/20. SBRAD own line 0/91, HR < 60 51/91 = 0.56 (spec 0.971), HR ≤ 60 89/91 = 0.98 (spec 0.891). The first cut used agent Q's r3 relabel here (n = 477, 92 SBRAD; it kept ecg 19210, an SBRAD label at 83 bpm). `l1` now imports the patched rule, which `l5` and `l8` already used.
- **Shrinkage** (`l1`, first block):

  | Model | Fit (clean) | Tail behaviour |
  |---|---|---|
  | Pilot | 11.1 + 0.863 × true | true HR < 50 read < 50: 0/18 |
  | R | 1.1 + 0.996 × true | low-tail bias +2.4 bpm; true HR < 50 read < 50: 5/18 |
  | M | 1.6 + 0.995 × true | never below 60 |

- **The "60 bpm" mode.** R writes exactly 60 bpm on 70/500 rows, and M on 199/500. True SBRAD at 56–59 bpm are read as 60 by R. That is the main loss for SBRAD under the rate labels. It is a model artefact, not a target artefact: only 415 of 17,084 folds 1–8 targets (2.4%) are 60 bpm, against 369 at 59 and 427 at 61 (computed inline with `common4`).

### HR line against the written rhythm line (`l8_boundary_pull.out`)

**R clean, 12SL HR 96–110:**

| Line R wrote | n | True mean | Read mean | Read on the wrong side of 100 |
|---|---|---|---|---|
| SR | 18 | 100.0 | 95.1 | 7 of 8 true > 100 read ≤ 100 |
| STACH | 14 | 100.4 | 107.2 | 9 of 9 true ≤ 100 read > 100 |
| AFIB | 10 | 102.7 | 107.2 | 1 of 4 true ≤ 100 read > 100 |

- **Read values in the band:** 99 ×5, 100 ×3, 102 ×1, 103 ×1, 105 ×4, 108 ×9, 110 ×5. Only 2 of 42 rows fall at 101–104, against 19 at 105–110. Photo and the pilot show the same gap.
- **Two readings of this table.**
  - Autoregressive pull: the rhythm token written first moves the HR line.
  - Shared perception noise: one misread rate drives both lines.

  The second, alone, predicts a smooth spread of reads across 101–104. The empty band, and review 23's check at matched exact true HR (true 100: reads 95 and 99 after "SR", 105–110 after "STACH"), favour snapping. They do not rule out a share of shared noise. Only E4's HR-first arm separates the two.
- **Low band (54–66 bpm, n = 139):** reads pile at 55 (23) and 60 (67).

### Gate D7 rhythm, balanced accuracy (`l5_gate_and_afib.out`, R, single-rhythm ECGs)

| Rule | Clean, PTB-XL | Clean, rate-consistent | Photo, PTB-XL |
|---|---|---|---|
| Alp's argmax P(yes) | 0.407 | 0.393 | 0.374 |
| AFIB line, then own HR > 100 / < 60 | 0.571 | 0.541 | 0.548 |
| AFIB line, then own HR ≥ 100 / ≤ 60 | 0.618 | 0.649 | 0.595 |

### AFIB (`l5`, `l6`)

- **R, clean, 30 true AFIB.** It says SR on 20 of them, confidently (P(AFIB) = 0.000). It says STACH on 3 (12SL 90–100 bpm, read as 105–108, P(AFIB) 0.44–0.50), and AFIB on 7.
- **By 12SL rate:** < 90 bpm 1/18; ≥ 90 bpm 6/12. The 19 false positives have a median 12SL rate of 99 bpm. 8 are labelled SR and 5 STACH; the other 6 have no SR/STACH label.
- **The signal is in the trace.** The Uni-G RR ratio (`RR_StdDev_Global / RR_Mean_Global`; units not verified, the ratio's scale looks off) separates AFIB at AUROC 0.953 (folds 1–8, 17,080). Share above 1.0: AFIB 92%, SR 4%, SARRH 49%, PVC/PAC rows 39%.
- **Supply.** Folds 1–8 hold 1,160 AFIB (pilot: 153), 804 of them at ≤ 100 bpm.

### Label noise (`l3_label_noise.out`)

**12SL agreement with PTB-XL positives** (12SL call on PTB-XL negatives in brackets):

| Class | Fold-9 val (500) | Fold 10 | Folds 1–8 |
|---|---|---|---|
| AFIB | 24/30 = 80% | 81% (0.4%) | 88% (0.4%) |
| STACH | 18/18 | 93% | 96% (0.7%) |
| SBRAD | 16/17 | 97% | 96% (13.8% of negatives: the SR-under-60 records) |
| HYP, strict | 28/64 = 44% | 37% (4.0%) | 38% (3.9%) |
| HYP, with voltage-only criteria | 77% | 70% (13.6%) | 71% (14.0%) |

- **Strict HYP** means LVH, LVH2, RVH, BIVH, RVE+, LAE, RAE, BAE. The voltage-only criteria are LVH3, QRSV, SOKOLYON and CORNPROD.
- **HYP composition.** Fold-9 val HYP positives are LVH 53, LAO/LAE 10, RVH 3, RAO/RAE 2. Their max PTB-XL likelihood is ≤ 35 on 11 of 64 (16%), and 299 of 2,032 (15%) in folds 1–8.
- **R by agreement:** HYP 6/28 where 12SL agrees, 3/36 where it does not. AFIB 5/24 where it agrees, 2/6 where it does not.
- **What this means.** 12SL agreement is not a ceiling: signal models reach HYP AUC 0.905 on PTB-XL labels (benchmark Fig. 5, below). But HYP is the class where the labels and the machine read disagree most, so oversampling it amplifies noise; this is why plan B gives it only ×1.5. For the rhythm classes, label noise is small (12SL agrees on 88–96%), so their misses are model misses.
- **PTB-XL+ paper** (fetched, `pmc.ncbi.nlm.nih.gov/articles/PMC10183020`, Tables 3–4): MCC between 12SL and the PTB-XL labels is AF 0.89, sinus tachycardia 0.88, **sinus bradycardia 0.38** (PTB-XL 637 against 12SL 3,476), **LVH 0.44**, sinus rhythm 0.75.
- **PTB-XL paper** (fetched, `pmc.ncbi.nlm.nih.gov/articles/PMC7248071/`, Technical Validation, per the literature helper): 73.7% human-validated, and the second validation "was not performed independently". Fold 10 holds only human-validated ECGs.

### Operating points on R (`l2_operating_points.out`, clean)

- **Mid-range P(yes) share:** 49.5% (the pilot 52.0%).
- **AUROC from inline P(yes):** AFIB 0.797, STACH 0.956, SBRAD 0.907, HYP 0.755.
- **Held-out sensitivity at a specificity ≥ 0.90 threshold fitted on the other half:** HYP 0.39, AFIB 0.38, STACH 0.91, SBRAD 0.74.

### More positives (brief item 4)

**PTB-XL folds 1–8 against the pilot's 2,000:**

| | AFIB | STACH | SBRAD | HYP |
|---|---|---|---|---|
| Folds 1–8, PTB-XL labels | 1,160 | 653 | 508 | 2,119 |
| Folds 1–8, rate-consistent | 1,160 | 677 | 2,618 | 2,032 |
| Pilot 2,000 | 153 | 58 | 58 | 228 |

**External, from official pages and the CinC 2021 `dx_mapping_*.csv`** (saved in `round4/rare/dl/`, 9 KB):

- **CinC 2021 bundle v1.0.3:** "Creative Commons Attribution 4.0 International Public License" (`physionet.org/content/challenge-2021/1.0.3/`). Sub-sources:
  - PTB and INCART: ODC-By 1.0 (`physionet.org/content/ptbdb/1.0.0/`, `/incartdb/1.0.0/`).
  - Chapman + Ningbo re-release: CC BY 4.0 (`physionet.org/content/ecg-arrhythmia/1.0.0/`).
  - All are redistributable as renders with attribution.
- **Non-PTB-XL recordings in the bundle:**

  | Code | Total | Of which |
  |---|---|---|
  | AF | 3,741 | Georgia 570, Chapman 1,780, CPSC 1,221; Ningbo AF = 0 but AFL = 7,615, an anomaly to treat as unreliable |
  | STach | 8,831 | |
  | SB | 18,281 | |
  | LVH | 2,047 | Georgia 1,232; plus "LV high voltage" 5,401 from Chapman and Ningbo |

- **Why not for this deadline:**
  1. **Every row needs all nine lines.** These sources hardly code MI (Georgia 7, Chapman 40, Ningbo 83, against 5,261 in PTB-XL) and have no NORM concept, so "MI: no" and "NORM" lines would be wrong. Halo cannot mask single lines.
  2. **No 12SL HR.** The Heart-rate line would need a WFDB R-peak pipeline (review 19). Doable on CPU, but new code to validate: about half a day of work [estimate].
  3. **Clashes and leakage.** CPSC, INCART and PTB are not 10 s records. The bundle contains PTB-XL itself, which must be excluded. ptbdb shares no records with PTB-XL, but it comes from the same PTB project, so patient overlap is not excluded. G12EC is planned as an external **eval** set (`r2-rules.md:170`), so training on it would contaminate that.
- **Patient overlap with PTB-XL fold 10:**
  - Georgia, Chapman, Ningbo, CPSC and INCART: none plausible, since they come from other countries and institutions.
  - ptbdb: possible.
  - The bundle's PTB_XL part: identical to our own data.
- **Others checked:**
  - CODE-15%: CC BY 4.0, 400 Hz, some 7 s records, no LVH.
  - MIMIC-IV-ECG: ODbL 1.0, share-alike; unclear for derived images.

### Literature provenance

A background helper fetched the pages; I re-fetched and checked three of them myself: PTB-XL+ Tables 3–4, arXiv 2610.21470 Table 1, and the LVIS text. All three match. The other numbers (HealthSLM, CardioThink, PULSE, GEM, PTB-XL benchmark, PTB-XL paper) are relayed from the helper's fetch, with the URLs it gave.

### Image/MLLM baselines (fetched; for the writeup, none per-class)

| Model | Input | Fetched source | PTB-XL superclass (AUC / F1 / HL) |
|---|---|---|---|
| PULSE-7B | Synthesised ECG images | `arxiv.org/html/2410.19008`, Table 3 | 82.4 / 74.8 / 11.0 (GPT-4o 55.6 / 28.3) |
| GEM | Signal + kit image | `arxiv.org/html/2503.06073`, Table 2 | 83.4 / 75.8 / 11.0 |

- **Signal-based reference, not like for like:** the PTB-XL benchmark (`arxiv.org/pdf/2004.13701`, Table II) gives macro AUC 0.928 (xresnet1d101) on superdiagnostic and 0.957 on rhythm. Fig. 5 gives HYP 0.905.
- **No fetched image or MLLM paper reports per-class AFIB, STACH, SBRAD or LVH numbers.**

---

## Open questions and what I could not check

- **No GPU run.**
  - Whether a model trained on rate labels really writes SBRAD under its own HR < 60 is inferred from R's STACH behaviour, not measured. E1's kill test covers it.
  - The effect size of E2 is unknown; no like-for-like literature exists.
- **The 12SL statements file was not on the Modal volume** (`ecg_pipeline.py` fetched only `features/12sl_features.csv` and `feature_description.csv`). The patch adds the download. It is checked on CPU only (syntax), not run on Modal.
- **Uni-G RR units.** The `RR_StdDev_Global / RR_Mean_Global` ratio has implausible magnitudes (SR median 0.21, AFIB 1.9). The AUROC is scale-free, but the absolute cuts quoted are not interpretable.
- **The P = 0.5 ties** fit 1/16-logit quantisation [hypothesis on the cause: bf16 logits]. I cannot see the token logprobs, because the preds do not store them.
- **Seed-to-seed spread** of these LoRA runs is unknown, so E4 is one seed per arm.
- **The generator** (Ege) must adopt `rate_consistent_rhythms` for fresh items' truth. I did not read the generator code this round.
- **Literature gaps.** No controlled ablation of resampling on PTB-XL with per-class effects. Nothing on free-text multi-label VLM SFT. Nothing on answer ordering for ECG.
