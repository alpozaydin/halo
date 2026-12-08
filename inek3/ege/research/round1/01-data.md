# 01 · DATA: PTB-XL / PTB-XL+ distribution, label quality and the train/val/test design

Area owner: research agent (DATA). Written 8 Dec 2026.

- All numbers are **measured** on PTB-XL v1.0.3 metadata and PTB-XL+ v1.0.1 feature tables, unless marked *estimate* or **[inf]**.
- Code: `research/01-data/`, with scripts `a1_superclass.py` … `a5_plan.py` and shared `common.py`.
- Raw outputs and manifests: `research/01-data/out/`.
- Rerun everything with:
  ```
  python3 -B -I research/01-data/aN_*.py <ptbxl_dir> <ptbxlplus_dir> research/01-data/out
  ```
  You need pandas and numpy.
- Agreement convention used throughout: "12SL and Uni-G agree within k" means |12SL − Uni-G| ≤ k.

---

## Decisions / recommendations

1. **Use a strict single-label definition for the diagnosis headline.**
   - A record qualifies only if *all* its diagnostic codes, at any likelihood, fall in one superclass, and that class has a code with likelihood ≥ 50.
   - The usual rule (drop codes below the threshold, then count) is wrong here. It turns MI:100 + HYP:15 into "single MI".
   - Fold 10 under the strict rule: NORM 905 / MI 185 / STTC 242 / CD 184 / **HYP 27**.
2. **HYP limits the test size, so do not use an equal-n test.** 5 × 26 = 130 items gives ±8.4 points (95% CI).
   - **Headline:** 5-class **macro-recall** (balanced accuracy) on fold 10, capped at 200 per class. That is 787 items (NORM 200 / STTC 200 / CD 181 / MI 180 / HYP 26), ±4.7 points.
   - **Val (fold 9), for tomorrow's gate:** 438 items (HYP 38), ±4.9 points.
   - **Re-measure the base model on this exact set.** The earlier 40/class HYP set cannot have been strict-single at ≥ 50, because fold 10 has only 27 such records [inf].
3. **Restrict NORM test items to SR-only records.** Across all folds, strict-single NORM also carries SBRAD 325, SARRH 390, STACH 223 and **AFIB 35**. A "normal ECG" in AF is a label conflict.
4. **The biggest rhythm label problem is SR vs SBRAD.**
   - 2,533 SR-only records have HR < 60 on *both* GE 12SL and Uni-G. Only 637 records are labelled SBRAD.
   - The PTB-XL+ paper reports the same pattern: MCC 0.38 for SBRAD, 637 cardiologist vs 3,476 12SL.
   - **Test:** SR only at 60–100 bpm on both algorithms. SBRAD only if PTB-XL says SBRAD and both read < 60. STACH only if both read > 100.
   - **Train only:** all 491 original SBRAD records, each rendered ×2, plus 268 SR records relabelled SBRAD (both < 58 bpm and 12SL says SBRAD). Drop the other SR < 60 records. Disclose this in the data card.
   - Once HR-checked, STACH and SBRAD labels agree with measured HR in 97–98% of records.
5. **Keep the rhythm headline at 4 classes: SR / AFIB / STACH / SBRAD.**
   - Fold 10: SR 150 (capped) / AFIB 145 / STACH 76 / SBRAD 58. That is 429 items, macro-recall ±5.0 points. Val has 286 items, ±5.7.
   - **Drop AFLT:** 36 single-code records in total, 2 in fold 10. AF↔flutter is also the main error axis in the literature.
   - Leave SARRH, PACE and the ectopy and SVT codes out of the headline. PACE can be an optional yes/no question.
6. **Heart rate: use the mean of 12SL VentRate and Uni-G ventricular rate.**
   - The two agree within 5 bpm on 99.3% of records (MAE 0.59 bpm, r = 0.990).
   - Score at **±10 bpm**, with ±5 as a strict secondary, and report MAE.
   - Drop records where the two differ by more than 5 bpm (0.7%) and paced records.
7. **Numeric extras, in order of feasibility.** Agreement is |12SL − Uni-G| ≤ 10.

   | Measure | Agreement within 10 | Recommended scoring |
   |---|---|---|
   | QRS axis | 96.0% | as categories: normal / left / right / extreme |
   | QRS | 92.9% | ±20 ms, or bins |
   | QTc (Bazett) | 72.3% | ±30 ms, or bins (90.3% agree within 20) |
   | PR | 78.2% | sinus rhythms only (12SL PR = 0 in 96% of AFIB) |

   - **Never use the "QTc used" column:** the vendors use different formulas, and only 30.7% agree within 10 ms.
8. **Filtering rule: likelihood ≥ 50 counts as present, and likelihood 0 on a diagnostic code also counts as present.**
   - Likelihood 0 means "unknown" per Wagner et al. There are 213 such codes: NST_ 208, DIG 4, LNGQT 1.
   - For multi-label scoring, **mask** any class whose only codes are below 50 (count it neither as present nor absent). In the fold-10 multi-label set that is 76 class-labels: MI 63, HYP 11, NORM 2.
9. **Do not filter train on `validated_by_human`.**
   - All 5,743 non-validated records come from one device (CS100 3), all in folds 1–8, and they carry 36% of MI.
   - Exclude `electrodes_problems` and `burst_noise` records from the test sets only. Keep the other noise flags.
10. **Train composition (manifests built): 18,829 image rows from 11,262 unique fold 1–8 records.**
    - Diagnosis single-label: 5.0k. Diagnosis multi-label: 5.0k. Rhythm: 5.0k. HR: 2.3k. Intervals and axis: 1.6k.
    - Add ~2.5k text-only general rows (~12%) on top, for ≈ 21.3k in total.
    - **Main overfitting risk:** the 242 single-HYP records average 5.0 rows each across tasks (max 9). Watch HYP recall on fold 9.
    - Patient overlap between splits: **0**.
11. **External data: no extra *training* data this week.**
    - One optional external test: Chapman-Shaoxing via PhysioNet `ecg-arrhythmia` (CC BY 4.0), ~400 records, rhythm + HR only.
    - **Never use a Challenge 2020/2021 bundle without deleting its PTB-XL v1.0.1 copy.** That copy contains our test fold.
    - **MIMIC-IV-ECG is open access (ODbL v1.0)**, contrary to the plan's "MIMIC is credentialed". It has machine labels only.

---

## 0. Files and provenance

| File | Source | SHA-256 |
|---|---|---|
| ptbxl_database.csv, scp_statements.csv | https://physionet.org/files/ptb-xl/1.0.3/ | match `SHA256SUMS.txt` (7600de9c…, ad05b0b1…) |
| 12sl_features.csv, unig_features.csv, feature_description.csv | https://physionet.org/files/ptb-xl-plus/1.0.1/features/ | match (cd805ec6…, f95ab01d…, 5d8358c3…) |
| 12sl_statements.csv, ptbxl_statements.csv, mapping/12slv23ToSNOMED.csv | …/ptb-xl-plus/1.0.1/labels/ | match (1199e5cf…, f7f36f19…, aa74eb7a…) |
| LICENSE.txt (PTB-XL+) | …/ptb-xl-plus/1.0.1/LICENSE.txt | match (9a78e7f2…); text = CC BY 4.0 |

- PTB-XL: 21,799 records from 18,869 patients.
- 12SL features cover all 21,799 records. Uni-G covers 21,795.

---

## 1. Diagnostic superclasses per fold (`out/a1_superclass.md`)

### 1.1 Multi-label counts (benchmark convention: every diagnostic code counts, at any likelihood)

| fold | NORM | MI | STTC | CD | HYP | records | none | exactly one | two+ |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 940 | 549 | 526 | 481 | 263 | 2175 | 36 | 1642 | 497 |
| 2 | 967 | 538 | 524 | 485 | 264 | 2181 | 43 | 1619 | 519 |
| 3 | 991 | 528 | 515 | 487 | 264 | 2192 | 42 | 1620 | 530 |
| 4 | 927 | 551 | 527 | 494 | 261 | 2174 | 44 | 1607 | 523 |
| 5 | 939 | 563 | 532 | 496 | 265 | 2174 | 39 | 1607 | 528 |
| 6 | 930 | 562 | 528 | 494 | 270 | 2173 | 44 | 1601 | 528 |
| 7 | 970 | 550 | 520 | 478 | 264 | 2176 | 42 | 1624 | 510 |
| 8 | 932 | 538 | 514 | 492 | 268 | 2173 | 44 | 1637 | 492 |
| 9 | 955 | 540 | 528 | 495 | 268 | 2183 | 37 | 1637 | 509 |
| 10 | 963 | 550 | 521 | 496 | 262 | 2198 | 40 | 1650 | 508 |
| **total** | 9514 | 5469 | 5235 | 4898 | 2649 | 21799 | **411** | **16244 (74.5%)** | **5144 (23.6%)** |

- **No superclass:** 411 records, mostly rhythm-only. PACE 284, AFIB 63, AFLT 49.
- **Other threshold views.** Non-strict tables that drop codes below the threshold, and so also drop likelihood-0 codes, which is *not* our rule. They give "none" = 1,426 at ≥ 50, 2,746 at ≥ 80 and 4,578 at = 100. Shown for context only.
- **Top combinations:** CD+MI 1,297; HYP+STTC 781; MI+STTC 599; CD+STTC 471; CD+NORM 407.
- **NORM with another superclass:** 445 records. The NORM likelihood there is 80 in 188 and 100 in 168.

### 1.2 Single-superclass counts: use the strict definition

| definition | fold | NORM | MI | STTC | CD | HYP | min class |
|---|---|---|---|---|---|---|---|
| strict, any likelihood | 9 | 914 | 233 | 255 | 171 | 64 | 64 |
| strict, any likelihood | 10 | 912 | 256 | 242 | 184 | **56** | 56 |
| strict, any likelihood | 1–8 | 7243 | 2043 | 1903 | 1353 | 415 | 415 |
| **strict, top code ≥ 50 (recommended)** | 9 | 901 | 165 | 254 | 171 | **39** | 39 |
| **strict, top code ≥ 50** | 10 | 905 | 185 | 242 | 184 | **27** | 27 |
| strict, top code ≥ 50 | 1–8 | 7202 | 1496 | 1896 | 1352 | **242** | 242 |
| strict, top code ≥ 80 | 10 | 858 | 131 | 227 | 181 | 16 | 16 |
| strict, top code = 100 | 10 | 703 | 115 | 222 | 174 | 12 | 12 |

- **A balanced 5-class single-label test from fold 10 is small.** At most 5 × 27 = 135 items at ≥ 50, or 5 × 56 = 280 at any likelihood.
- More than half of the any-likelihood HYP singles carry only "possible"-grade HYP codes (likelihood 15/35): HYP drops from 56 to 27 at ≥ 50.
- That is why the headline uses macro-recall on a capped set (§5).
- **The non-strict version inflates counts.** Dropping codes below 50 first gives fold 10 CD 227 and HYP 34; at ≥ 80 it gives CD 275. The extra records are really multi-label.

### 1.3 Subclass sizes, used for the merge/drop decisions

Counts are all folds / fold 10.

| Superclass | Codes |
|---|---|
| MI | IMI 2676/267, ASMI 2357/234, ILMI 478/48, AMI 353/35, ALMI 288/27, INJAS 214/22, LMI 201/20 |
| HYP | LVH 2132/214, LAO/LAE 426/42, RVH 126/12, RAO/RAE 99/10, SEHYP 29/2 |
| CD | LAFB 1623/162, IRBBB 1118/112, 1AVB 793/79, IVCD 787/79, CRBBB 541/54, CLBBB 536/54 |
| STTC | NDT 1825/182, ISC_ 1272/128, NST_ 767/77, ISCAL 659/66 |

- **HYP is essentially LVH:** 75% of HYP code occurrences are LVH (2132/2812).
- Train and score at the 5-superclass level.
- Bundle-branch-block yes/no questions are possible later (CLBBB 54 and CRBBB 54 in fold 10) but are out of the 6-day scope.

---

## 2. Rhythm statements (`out/a2_rhythm.md`)

### 2.1 Counts per fold

Folds are near-identical. PTB-XL's stratified fold assignment evidently balances rhythm too [inf].

| code | per fold (min–max) | total | fold 10 |
|---|---|---|---|
| SR | 1670–1678 | 16748 | 1674 |
| AFIB | 151–152 | 1514 | 152 |
| STACH | 82–83 | 826 | 82 |
| SARRH | 77–78 | 772 | 77 |
| SBRAD | 63–64 | 637 | 64 |
| PACE | 28–30 | 294 | 28 |
| SVARR | 14–16 | 157 | 14 |
| BIGU | 8–9 | 82 | 8 |
| AFLT | 7–8 | 73 | 7 |
| SVTAC / PSVT / TRIGU | 2–3 | 27 / 24 / 20 | 3 / 2 / 2 |

- 769 records (3.5%) have no rhythm code. 143 have two or more.
- **Do not threshold rhythm codes on likelihood.** They carry likelihood 0 ("unknown") in 20,731 of 21,174 occurrences.

### 2.2 Overlap and conflicts (all folds)

**Mutually exclusive base rhythms coded together: 42 records.**

| Pair | Records |
|---|---|
| AFIB+AFLT | 17 |
| AFLT+SR | 5 |
| AFLT+STACH | 5 |
| AFIB+PACE | 4 |
| PACE+SR | 3 |
| PACE+SBRAD | 2 |
| SR+SVTAC (incl. 1 PSVT+SR+SVTAC) | 2 |
| AFIB+SVTAC | 1 |
| AFIB+PSVT | 1 |
| PSVT+SR | 1 |
| PSVT+STACH | 1 |

- **Modifier combinations (not conflicts):** BIGU+SR 37, SR+TRIGU 11, BIGU+STACH 11, AFIB+BIGU 7, SARRH+SBRAD 3, and others.
- **Rule:** rhythm tasks use only records with exactly one rhythm code (20,887 records).

### 2.3 STACH / SBRAD / SR against measured HR

| PTB-XL label | n | 12SL < 60 | 60–100 | > 100 | agrees with HR rule (12SL / both algorithms) |
|---|---|---|---|---|---|
| STACH | 826 | 0 | 16 | 810 | 98.1% / **97.6%** (> 100) |
| SBRAD | 637 | 619 | 18 | 0 | 97.2% / **97.2%** (< 60) |
| SR | 16748 | **2551** | 14132 | 65 | 84.4% / 83.1% of single-code SR (60–100) |
| AFIB | 1514 | 93 | 963 | 458 | n/a |
| SARRH | 772 | 134 | 637 | 1 | n/a |

- **Disagreement is small for STACH and SBRAD.** Both algorithms put the label out of range in 1.9% (STACH) and 2.2% (SBRAD). Of these, 6 STACH sit at 95–100 bpm and 12 SBRAD at 60–65: borderline.
- **SR-only records under 60 bpm on both algorithms: 2,533.**
  - Their HR has median 56, IQR 54–58, range 40–59. Labelled SBRAD has median 49.
  - The annotators evidently rarely coded SBRAD for 55–59 bpm [inf].
  - GE 12SL calls 2,510 of the SR-only records "sinus bradycardia".
  - The pattern is even across folds: 234–280 per fold, 260 in fold 10.
- SR-only records over 100 bpm on both algorithms: 35.

### 2.4 12SL vs Uni-G heart rate

| | value |
|---|---|
| n | 21,795 |
| bias (12SL − Uni-G) | +0.47 bpm |
| MAE | 0.59 bpm; median absolute difference 0 |
| agree within 2 / 5 / 10 bpm | 99.1% / 99.3% / 99.7% |
| Pearson r | 0.990 |
| differ by > 20 bpm | 38 records |

By rhythm:

| Rhythm | MAE (bpm) | agree within 5 bpm |
|---|---|---|
| SR | 0.5 | 99.6% |
| AFIB | 0.6 | 99.0% |
| STACH | 0.4 | 99.8% |
| SBRAD | 0.6 | 99.7% |
| **PACE** | **6.1** | **80.3%** (28 records > 20 apart) |

- Exclude paced records from HR questions.
- [inf] Two algorithms agreeing does not prove both are right. For a 10-s strip, though, rate from R-peak counting is robust, and the disagreeing records are dropped.

### 2.5 PTB-XL rhythm vs the GE 12SL machine rhythm statement

Source: PTB-XL+ `labels/12sl_statements.csv`. The 12SL acronyms come from `mapping/12slv23ToSNOMED.csv`. PACED covers APR, VPR, ASVPR and AVDPR.

| PTB-XL single-code | n | 12SL agrees |
|---|---|---|
| SR | 16687 | 83.5% (the gap is mostly 12SL SBRAD, 15.0%) |
| AFIB | 1484 | 91.2% (AFIB 87.7%, FLUT 3.4%, sinus 4.1%) |
| STACH | 805 | 95.8% |
| SBRAD | 629 | 95.5% |
| SARRH | 765 | 73.1% |
| AFLT | 36 | 83.3% |
| PACE | 285 | 76.8% |

- **AF/flutter review candidates:**
  - 51 PTB-XL AFIB-only records that 12SL calls flutter;
  - ~60 AFIB-only records that 12SL calls sinus;
  - 50 AFIB-only records whose Uni-G RR-variability index falls below the SR 90th percentile.
- The RR index is `RR_StdDev/RR_Mean`. Its unit scale is unverified (values do not fit the documented ms), so it is used for ranking only.
- These candidates match the Doggart et al. finding in §6.4.
- **Do not require 12SL agreement for the test set.** It would select machine-easy cases (AFIB 1,484 → 1,302). Report a 12SL-agreeing sensitivity subset instead.

### 2.6 Rhythm pools (single rhythm code)

| pool | folds 1–8 | fold 9 | fold 10 | total |
|---|---|---|---|---|
| SR, HR 60–100 on both | 11094 | 1390 | 1383 | 13867 |
| AFIB (as labelled) | 1189 | 146 | 149 | 1484 |
| STACH, > 100 on both | 631 | 80 | 77 | 788 |
| SBRAD, < 60 on both | 491 | 61 | 61 | 613 |
| SARRH | 613 | 76 | 76 | 765 |
| PACE | 230 | 28 | 27 | 285 |
| AFLT | 29 | 5 | **2** | 36 |
| *train-only relabel candidates* SR→SBRAD (< 58 on both + 12SL SBRAD) | 1400 | 161 | 191 | 1752 |

---

## 3. Quality, provenance and demographic columns (`out/a3_quality.md`)

| column | prevalence | notes | use |
|---|---|---|---|
| baseline_drift | 1,598 (7.3%); ~230 in folds 9–10 vs ~140 elsewhere | free text listing leads | keep; optional robustness slice; never a question |
| static_noise | 3,260 (15.0%) | | keep; robustness slice |
| burst_noise | 613 (2.8%); 40 in fold 10 | | **exclude from test**, keep in train |
| electrodes_problems | 30 (0.1%); 3 in fold 10 | possible lead misplacement | **exclude from test**; dropping from train is optional (trivial count) |
| extra_beats | 1,949 (8.9%) | inconsistent with the PVC/PAC/BIGU/TRIGU codes: 1,049 both, 900 column-only, 472 code-only | keep; not label material |
| pacemaker | 291 (1.3%) | matches the PACE code in 285 records (9 PACE without the column, 6 the reverse); 284 of 294 PACE records have no superclass | **question material** ("Is the rhythm paced?", yes = PACE and the column agree); exclude from HR and dx_single |
| validated_by_human | 73.7%; folds 9–10 100%, folds 1–8 64–68% | all 5,743 non-validated records are device CS100 3 with an autogenerated report | **stratify/report, do not filter** (filtering removes 36% of MI) |
| initial_autogenerated_report | 31.3%; folds 9–10 ~9% | | train-side covariate |
| second_opinion | 555 (2.5%) | | ignore |
| device | 11 strings; CS family 13,066 / AT family 8,733 | **CS100 3 is ~750 per fold in folds 1–8 but 63/59 in folds 9/10**, so the test set is device-shifted from train | rendering removes most device signature [inf]; mention it in the data card |
| age / sex | median 61 (IQR 50–72); 293 coded 300 (≥ 90); 133 under 18; sex 0/1 = 11,354/10,445 | | stratification check only; do not put age or sex on the image or in the prompt |
| heart_axis | 61% present: MID 7,687, LAD 3,764, ALAD 1,382, RAD 221, ARAD 122, AXL 101, AXR 51 | present in 96% of autogenerated reports vs 45% of the others, i.e. largely machine-derived; consistent with Uni-G axis (median MID 42°, LAD −13°, ALAD −45°, RAD 97°) | **use the PTB-XL+ numeric axis, binned**; heart_axis as a consistency check only |
| infarction_stadium1/2 | 5,612 / 103 present; 3,430 "unknown" | present for every MI record; 143 non-MI records also carry one | **don't use**: infarct age is not reliably readable from one 10-s ECG and is mostly "unknown" |

---

## 4. Numeric targets from PTB-XL+ (`out/a4_numeric.md`)

### 4.1 Distributions and agreement

| measure | 12SL p5 / p50 / p95 | bias (12SL − UniG) | MAE | agree within 5 | within 10 | within 20 | within 40 |
|---|---|---|---|---|---|---|---|
| HR (bpm) | 53 / 71 / 105 | +0.5 | 0.6 | 99.3% | 99.7% | 99.8% | 99.9% |
| PR (ms) | 128 / 162 / 216 | +4.5 | 8.9 | 50.9% | 78.2% | 90.6% | 97.1% |
| QRS (ms) | 76 / 94 / 142 | −2.0 | 5.1 | 62.0% | 92.9% | 98.5% | 99.4% |
| QT (ms) | 334 / 394 / 460 | −0.5 | 8.8 | 46.3% | 78.6% | 92.9% | 97.7% |
| QTc Bazett (ms) | 387 / 430 / 489 | +0.7 | 10.1 | 46.1% | 72.3% | 90.3% | 96.7% |
| QTc Fridericia (ms) | 381 / 417 / 469 | +0.5 | 9.6 | 47.2% | 74.2% | 91.2% | 97.0% |
| QTc "used" | 387 / 430 / 489 (Uni-G p50 418) | **+12.8** | 21.5 | 16.0% | 30.7% | 57.5% | 89.2% |
| QRS axis (°) | −50 / 20 / 80 | −0.2 | 3.1 | 88.6% | 96.0% | 98.6% | 99.3% |

- **PR is undefined in AF.**
  - 12SL PR is 0/NaN in 2,013 records; 12SL PR > 0 in only 4.2% of AFIB.
  - **Uni-G outputs a PR value for every record, AF included.** Never use Uni-G PR outside sinus rhythm.

### 4.2 Bins and counts

Consensus = mean of the two algorithms, kept only if they agree within the stated tolerance.

**HR (tolerance 5; 21,641 kept)**

| bin | all | folds 1–8 | fold 9 | fold 10 |
|---|---|---|---|---|
| < 50 | 575 | 449 | 72 | 54 |
| 50–59 | 3,307 | 2,668 | 304 | 335 |
| 60–79 | 11,418 | 9,114 | 1,150 | 1,154 |
| 80–99 | 4,766 | 3,805 | 474 | 487 |
| 100–119 | 1,168 | 927 | 131 | 110 |
| 120–149 | 317 | 251 | 29 | 37 |
| ≥ 150 | **90** | 65 | 14 | **11** |

**Other measures**

| Measure (tolerance) | Bins (all folds) | Fold 10 detail |
|---|---|---|
| QRS (12) | < 100: 13,854; 100–109: 3,790; 110–119: 1,281; 120–139: 878; ≥ 140: 1,001 | ≥ 120: 167 |
| QTc Bazett (20) | < 400: 2,236; 400–439: 10,757; 440–459: 4,087; 460–479: 1,759; 480–499: 654; ≥ 500: 181 | ≥ 480: 85 |
| PR (20; 12SL > 0) | < 120: 403; 120–159: 8,268; 160–199: 7,750; 200–239: 1,301; ≥ 240: 202 | ≥ 200: 151 |
| Axis (15°) | normal (−30..90): 18,581; left (−90..−30): 2,328; right (90..180): 365; extreme (−180..−90): 54 | 1,898 / 212 / 33 / 10 |

### 4.3 Which numeric questions are feasible

| question | label | primary scoring | why |
|---|---|---|---|
| **Heart rate** (headline numeric) | consensus HR | within ±10 bpm (+ MAE; ±5 strict) | algorithms agree within 5 bpm on 99.3%; range 27–214; thin tails (≥ 150: 90 records) |
| QRS duration | consensus, rounded to 10 ms | within ±20 ms, or 3-way bin < 100 / 100–119 / ≥ 120 | 98.5% agree within 20 ms |
| QRS axis | Uni-G axis, if within 15° of 12SL | 4-way category | 96% agree within 10°; right/extreme rare, so balance the train rows |
| QTc | **Bazett**, consensus | within ±30 ms, or bins < 440 / 440–479 / ≥ 480 | 90% agree within 20 ms; name the formula in the prompt |
| PR | 12SL > 0 and sinus rhythm only | within ±20 ms, or bins < 120 / 120–199 / ≥ 200 | 91% agree within 20 ms |
| QT (raw) | consensus | within ±30 ms | feasible, adds little beyond QTc |

- **Tolerance floor [inf]:** answer tolerances should exceed both the inter-algorithm disagreement and plausible grid-reading error.
  - At 25 mm/s one small box is 40 ms, so ±20 ms is half a box.
  - Anything tighter mostly measures label noise.

---

## 5. Pipeline plan (`a5_plan.py` → `out/manifest_{train,val,test}.csv`)

### 5.1 Exact filtering rules

1. **Superclass presence.** Class C is present if any diagnostic code mapping to C has likelihood ≥ 50. A diagnostic code with likelihood 0 counts as 100.
   - There are 213 such codes: NST_ 208, DIG 4, LNGQT 1. None are in autogenerated reports. Example: ecg 412, "sinus rhythm. minor non-specific st-t wave changes" → NST_: 0.
   - PTB-XL+ supports this reading. Its re-export `labels/ptbxl_statements.csv` keeps the same code sets for all 21,799 records but rewrites **every** likelihood-0 code as 100 (28,992 occurrences: rhythm, form and the 213 diagnostic ones). All other values are unchanged.
   - The values 10/14/30/34 occur once each (ecg 13569, 16120, 19056, 3677). They look like typos for 15/35 [inf]; treat them as < 50.
2. **Uncertain class.** If C has codes but all are 15/35, C is **masked** in multi-label scoring and left out of train targets.
3. **Strict single superclass.** Exactly one superclass at any likelihood, with a top code ≥ 50. NORM test items also need a single SR rhythm code. NORM train items exclude AFIB/AFLT/PACE.
4. **Rhythm.**
   - Exactly one rhythm code.
   - SR needs both HRs in 60–100. STACH needs both > 100. SBRAD needs both < 60. AFIB is taken as labelled.
   - Train-only relabel: SR → SBRAD when both HRs are < 58 and 12SL says SBRAD.
5. **HR target.** round(mean(12SL VentRate, Uni-G HR_Ventr)), kept only if the two differ by ≤ 5 bpm and there is no pacemaker.
6. **Test- and val-only exclusions.** Drop `electrodes_problems` and `burst_noise` records.
7. **Reuse cap, per task.**
   - A record appears at most 4 times within one train task, each time with a different render seed or style.
   - Across tasks a record can appear more often. Measured: max 9 rows. Rows per record: 1 → 6,552; 2 → 2,875; 3 → 1,124; 4 → 487; 5+ → 224.

### 5.2 What the likelihood values mean

Source: Wagner 2020, Table 4; full quote in §6.1.

| Value | Meaning |
|---|---|
| 15 | "cannot be ruled out" |
| 35 | "consider / suggest" |
| 50 | "probable / suspected" |
| 80 | "otherwise / picture of" |
| 100 | stated |
| 0 | **unknown**: rhythm/form statements, or no keyword. **0 does not mean "unlikely".** |

- Measured frequencies of diagnostic codes: 15 → 1,752; 35 → 417; 50 → 3,244; 80 → 2,221; 100 → 22,870.
- The ≥ 50 rule removes the weak 15/35 grade: 2,169 occurrences plus 4 typos, in 2,086 records (9.6%).

### 5.3 Final composition, measured from the generated manifests

- Train = folds 1–8, val = fold 9, test = fold 10.
- Patient overlap between any two splits: **0** (checked in a5).

| split | task | rows | unique records | per-class rows (unique records) | max renders per record in task |
|---|---|---|---|---|---|
| **train** | dx_single (5-way MCQ) | 4,968 | 4,242 | NORM 1000, MI 1000, STTC 1000, CD 1000, **HYP 968 (242)** | 4 |
| train | dx_multi (list all present) | 5,000 | 5,000 | weighted ×3 if HYP, ×2 if ≥ 2 classes | 1 |
| train | rhythm 4-way | 5,000 | 3,829 | SR 1250, AFIB 1250 (1189), STACH 1250 (631), **SBRAD 1250 = 982 rows from 491 original + 268 relabelled** | 2 |
| train | HR numeric | 2,272 | 2,102 | ~357 per bin × 6 + 130 at ≥ 150 bpm | 2 |
| train | PR / QRS / QTc | 400 / 400 / 300 | same | random among agreeing records | 1 |
| train | axis category | 489 | 489 | normal 150, left 150, right 150, extreme 39 | 1 |
| **train total (image rows)** | | **18,829** | **11,262** | + ~2,500 text-only general rows (not counted) → ≈ 21.3k | |
| **val** (fold 9) | dx_single | 438 | 438 | NORM 100, MI 100, STTC 100, CD 100, HYP 38 | 1 |
| val | dx_multi | 1,990 | 1,990 | all clean records with ≥ 1 class | 1 |
| val | rhythm | 286 | 286 | SR 75, AFIB 75, STACH 75, SBRAD 61 | 1 |
| val | HR | 140 | 140 | 21 per bin (14 at ≥ 150) | 1 |
| **test** (fold 10) | **dx_single (headline)** | **787** | 787 | NORM 200, STTC 200, CD 181, MI 180, **HYP 26** | 1 |
| test | dx_multi | 2,011 | 2,011 | present: NORM 937, STTC 509, CD 486, MI 406, HYP 219; masked: MI 63, HYP 11, NORM 2 | 1 |
| test | **rhythm (headline)** | **429** | 429 | SR 150, AFIB 145, STACH 76, SBRAD 58 | 1 |
| test | HR | 252 | 252 | 41 per bin; 36 at 120–149; 11 at ≥ 150 | 1 |

**Precision** (normal approximation, at p = 0.4–0.6):

| Set | Macro-recall | Equal-n subset accuracy |
|---|---|---|
| test dx_single | ±4.7 | ±8.4 (26/class) |
| test rhythm | ±5.0 | ±6.3 (58/class) |
| val dx_single | ±4.9 | ±7.0 (38/class) |
| val rhythm | ±5.7 | ±6.1 (61/class) |

**How the sets are used**

- **Pilot (gate):** take a ~2k-row subset of the train manifest in the same task proportions: ≈ 530 dx_single, 530 dx_multi, 530 rhythm, 240 HR and 170 extras.
  - Score on the **val** manifest, so the test set stays untouched.
  - With ±5–6 points on val, a 35% diagnosis or 50% rhythm result is clearly separable from the 21–37% baseline. The baseline must be re-measured on the same val/test sets.
- **Fresh-item generator for the jury:** draw rows from `manifest_test.csv` (fold 10) with a new `seed`. The answer key is fixed per record, and no train patient is ever involved.

### 5.4 Drop / merge decisions

| item | decision | reason (measured) |
|---|---|---|
| AFLT | drop from single-label; at most a listed finding | 36 single-code records, 2 in fold 10; 17 co-coded with AFIB; main error axis in the literature |
| SARRH | not in the headline; optional 5th class later | 765 single-code; 12SL agrees only 73%; subtle on 10 s |
| PACE | separate yes/no question; exclude from dx and HR | 285 records, 284 without a superclass; HR MAE 6.1 between algorithms |
| SVARR, BIGU, TRIGU, SVTAC, PSVT | drop | ≤ 157 records each, often co-coded |
| HYP subclasses | merge into HYP | LVH-dominated (75%) |
| MI subclasses / stadium | superclass only | stadium mostly "unknown" |
| NORM + AFIB (35 records) | drop from NORM | label conflict |
| SR at < 60 bpm | relabel in train only if 12SL agrees and HR < 58; otherwise drop; never in test | §2.3 |

### 5.5 Label-noise handling

1. Count a class at likelihood ≥ 50 (with 0 = present) and mask uncertain classes: 76 masked class-labels in the fold-10 multi-label set.
2. Cross-check rhythm labels against two independent HR algorithms. This removes ~2% of STACH/SBRAD (805 → 788, 629 → 613) and ~17% of SR (16,687 → 13,867) from the pools.
3. Report a 12SL-agreeing sensitivity subset for rhythm and AFIB rather than filtering the main test by a machine label.
4. Keep folds 9–10 as val/test: they are 100% `validated_by_human`, against ~67% for train. Do not filter train.
5. Templated rationales must use the *same* thresholds as the labels (HR < 60 = brady, > 100 = tachy). Otherwise the model learns contradictions on the SR 55–59 records [inf].
6. Publish `manifest_*.csv` and this rule list in the data card. This is the evidence for the 20-point "data makes sense" criterion.

---

## 6. Literature: known PTB-XL label issues

A literature sub-agent read the sources below. Items marked ✔ I re-read myself in the primary text: Table 4 of Wagner et al. and Tables 3/4 of the PTB-XL+ paper, both via Europe PMC full text, plus the MIMIC-IV-ECG page. Everything else is as reported by the sub-agent.

### 6.1 Likelihood 0/15/35/50/80/100 (Wagner et al. 2020, Sci Data, Table 4 ✔)

"for all diagnostic statements, a likelihood information was extracted based on certain keywords in the ECG report":

| value | keywords (verbatim) |
|---|---|
| 15 | "nicht auszuschliessen, cannot rule out, cannot be excluded" |
| 35 | "möglicherweise, consider, suggest, likely" |
| 50 | "wahrscheinlich, possible, maybe, probably, ablaufend, Verdacht auf" |
| 80 | "Sonst, Bild" |
| 100 | "Consistent with, Diagnose, Zustand nach…" |
| 0 | "For form and rhythm statements or in cases where no likelihood information was available, the corresponding likelihood was set to zero." ✔ PhysioNet: "likelihood is set to 0 if unknown". |

- The English keywords are not monotone ("likely" → 35, "possible" → 50). The scale is driven by a German-first keyword list. Treat 15/35 as weak and ≥ 50 as asserted [inf].
- PTB-XL+ sets non-diagnostic certainty to 100 "as opposed to the 0 in the original dataset". This is consistent with our measured recoding in §5.1.
- Sources: https://www.nature.com/articles/s41597-020-0495-6 and https://physionet.org/content/ptb-xl/1.0.3/

### 6.2 Validation fields and the fold 9/10 promise

- PhysioNet: "Records in fold 9 and 10 underwent at least one human evaluation and are therefore of a particularly high label quality."
- `validated_by_human` is true if `validated_by` is set, or `initial_autogenerated_report` is false, or `second_opinion` is true.
- Wagner 2020: "one can only reasonably claim a single human validation"; the second validation "was not performed independently".
- So folds 9/10 mean "at least one cardiologist read". They are **not** consensus-adjudicated.
- Our measurement fits: folds 9–10 are 100% validated_by_human.

### 6.3 Version history

Changelogs: https://physionet.org/files/ptb-xl/1.0.3/ptbxl_v102_changelog.txt and `…/ptbxl_v103_changelog.txt`.

- **1.0.1:** ID fix.
- **1.0.2:** removed 36 waveform-identical duplicates (preferentially from folds 9/10). Ages ≥ 90 stored as 300.
  - 16 of the 36 duplicate pairs had **different labels** (e.g. IMI vs NST_; SR,NDT vs NORM,SR).
  - That is a crude inter-read disagreement signal [inf].
- **1.0.3:** removed 2 more and adopted consensus labels for duplicates, leaving 21,799 records.
- **Consequence:** PhysioNet Challenge 2020/2021 ships **v1.0.1** (21,837 records), duplicates included.

### 6.4 Rhythm label errors: Doggart et al., CinC 2022

Sources: https://cinc.org/archives/2022/pdf/CinC2022-321.pdf (final paper) and https://cinc.org/2022/Program/accepted/321.html (abstract).

- Method: confident learning on PTB-XL rhythm labels, with a model trained on 368k proprietary ECGs.
- **515 flagged (2.36%).** Of the top 200 reviewed, **158 (79%) were mislabelled**.
- Estimated overall rhythm-label error rate: **1.86%**.
- Among the 200 reviewed, AFIB labels went 124 → 40 and AFL 2 → 90. **AF ↔ flutter is the dominant error.** Pacemaker labels went 18 → 5.
- The accepted-abstract numbers (767 flags, 61 of the top 100 wrong) are an earlier version. Cite the final paper. The team analysis currently quotes the abstract.
- Our data agree with this: 17 AFIB+AFLT co-codes and 51 PTB-XL-AFIB records that 12SL calls flutter (§2.5).

### 6.5 Machine vs cardiologist agreement: PTB-XL+ (Strodthoff et al. 2023, Sci Data ✔)

Source: https://www.nature.com/articles/s41597-023-02153-8

- MCC between 12SL statements and PTB-XL labels: "The median of the correlation across all terms is 0.45." ✔

| Statement | MCC | PTB-XL n vs 12SL n |
|---|---|---|
| AFIB | 0.89 | 1514 vs 1396 |
| STACH | 0.88 | 826 vs 957 |
| AFL | 0.56 | 73 vs 151 |
| **SBRAD** | **0.38** | **637 vs 3,476** |

- The SBRAD row independently confirms §2.3.
- Per the sub-agent (not re-read by me): pacing 0.83, SR 0.75, NORM 0.67, MI 0.63, LVH 0.42, nonspecific ST-T 0.20, old MI 0.08.
- Training on one label source and testing on the other gives AUC 0.867, against 0.912–0.939 within source.
- **Uni-G is the University of Glasgow ECG program.** It is closed source and not Philips.
  - "Due to usage restrictions, the PTB-XL+ dataset includes automatic diagnostic statements only from 12SL" ✔.
  - The PTB-XL+ licence is CC BY 4.0 (LICENSE.txt, hash-verified).

### 6.6 Other work

- **de Vos et al., Sci Rep 2023:** stochastic co-teaching on the PTB-XL superclasses gave macro-AUC 0.917 vs 0.913, with overlapping CIs. Superclass noise exists but is not catastrophic. https://doi.org/10.1038/s41598-023-43864-7
- **No dedicated inter-rater study or full relabel of PTB-XL was found.** The writeup should not imply one exists.

---

## 7. Other open ECG datasets

Source: the literature sub-agent's reading of the landing pages listed. I re-checked only MIMIC-IV-ECG.

### 7.1 Two traps

- **Leakage.** Challenge 2020/2021 bundle **PTB-XL v1.0.1 in full**, folds 9/10 included, plus PTB. Delete those subsets before any use. https://physionet.org/content/challenge-2021/1.0.3/
- **Mapping.**
  - In the Challenge SNOMED mapping, "NSR" = PTB-XL **SR**, not NORM (https://github.com/physionetchallenges/evaluation-2021, `dx_mapping_scored.csv`).
  - In Chapman-Shaoxing, "AF" = atrial **flutter** and "AFIB" = fibrillation (Zheng et al. 2020, https://doi.org/10.1038/s41597-020-0386-x).

### 7.2 Candidates

| dataset | licence / access | size | labels | maps to our classes | HR / intervals | 6-day verdict |
|---|---|---|---|---|---|---|
| **Chapman-Shaoxing** (figshare; also in PhysioNet `ecg-arrhythmia` 1.0.0) | PhysioNet copy **CC BY 4.0, open**; figshare licence unclear (unverified) | 10,646 pts, 10 s, 500 Hz, 12 leads | physician-labelled, second-validated, senior adjudication | rhythm only: SR 1,826, SB 3,889, AFIB 1,780, ST 1,568 (+ flutter 445) | GE MUSE VentricularRate, QRS, QT, QTc, axis, in the figshare attribute sheet only; no PR | **Yes, optional external rhythm + HR test** |
| Ningbo (same PhysioNet record) | CC BY 4.0 | 34,905 ECGs | SNOMED | SB, ST, SA, pacing; AF/AFL mapping looks broken (AFL 7,615, AF 0; unverified) | none | No |
| **CODE-15%** (Zenodo 4916206) | CC BY 4.0, redistribution OK with attribution | 345,779 exams, 400 Hz, 7–10 s, ~47 GB | 6 labels (1dAVb, RBBB, LBBB, SB, AF, ST) from report text + Uni-G/Minnesota | AF, SB, ST; some CD; no MI/HYP/STTC | none | **No** (size) |
| **Georgia G12EC** (Challenge) | CC BY 4.0 | 10,344, 10 s, 500 Hz | SNOMED, provenance not documented per source | SB 1,677, STach 1,261, AF 570, AFL 186, LVH 1,232, NSSTTA 1,883, IAVB 769, RBBB 542; **MI 7** | none | Not this week (mapping effort, no MI) |
| CPSC 2018 (+Extra) | CC BY 4.0 via Challenge | 6,877 + 3,453, 6–60 s | SNOMED | AF 1,221, IAVB, RBBB, STD/STE; almost no SB/ST | none | **No** (variable length, poor overlap) |
| Challenge 2021 overall | CC BY 4.0 | ~88k public | SNOMED | container for the above | — | only as a container, with PTB/PTB-XL removed |
| **MIMIC-IV-ECG v1.0** | **ODbL v1.0, open access** ✔ ("Anyone can access the files"; changed from credentialed to open; only cardiologist notes stay restricted) https://physionet.org/content/mimic-iv-ecg/1.0/ | ~800k ECGs, ~160k pts, 10 s, 500 Hz | machine report text | machine statements only | `machine_measurements.csv`: RR, P/QRS/T onsets/offsets, axes | optional later HR/interval test; **no** for diagnosis. ODbL share-alike applies to derived databases [inf] |
| ECG-Image-Database (Reyna et al. 2024, arXiv 2409.16612) | **hosting/licence not verified** | 977 PTB-XL + 1,000 Emory ECGs → 35,595 real printed/photographed images | inherits PTB-XL | — | — | No unless the licence is confirmed; fold-10 IDs only |
| PM-ECG-ID (Zenodo 13617673) | GPL-3.0-or-later (unverified by me) | 100 PTB-XL ECGs → 6,000 real photos/scans, 33.9 GB | PTB-XL IDs | — | — | possible real-photo probe on fold-10 IDs only; check the fold-10 count first |

### 7.3 Recommendation

- **No extra training data this week.** Folds 1–8 already give 11.3k unique records in the manifest. Every extra source adds mapping work plus leakage or licence risk.
- **Optional external test, after v1 trains:** Chapman-Shaoxing from PhysioNet `ecg-arrhythmia` (CC BY 4.0).
  - ~400 records: SR / AFIB / ST / SB × 100, rendered with the same pipeline.
  - **HR source:** either confirm the figshare licence and use MUSE VentricularRate, or compute HR from R-peaks in the signal [inf].
  - It gives the writeup a different-hospital, different-machine result for rhythm and HR. Effort estimate: ~½ day.
