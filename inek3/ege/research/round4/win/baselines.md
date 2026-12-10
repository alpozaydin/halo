# Published baselines: multimodal LLMs reading 12-lead ECG images (PTB-XL focus)

Compiled 2026-12-09. Every number below was read on a page fetched in this session; the URL and table are given for each.
Provenance: all ECGBench rows for the named models (arXiv 2410.19008**v1** Tables 3 and 4) were re-extracted from the raw arXiv HTML; the journal PULSE-7B rows were re-checked against the raw PMC HTML; the Ahammad et al. numbers come from local text extraction of the arXiv PDF; PhysioNet 2024 numbers come from the official TSV. The GEM, ECG-R1, ECG-Chat, HeartcareGPT, Strodthoff (paper; README checked separately) and Life (Basel) numbers were read through the fetch tool's summary only and were not re-checked against raw text.

**Key new finding (verified in this session):** the ECGBench `ptb-test` subset (PTB-XL Super, 2,082 items) is entirely **PTB-XL `strat_fold` 10**. Method: pulled all 2,082 rows' `id` fields from the public HF datasets-server rows API (`https://datasets-server.huggingface.co/rows?dataset=PULSE-ECG%2FECGBench&config=ptb-test&split=test`), ids are `ptb-xl-<ecg_id>` (e.g. `ptb-xl-14149`, image `ptb-xl/14149_hr-0.png`), mapped `ecg_id` to `strat_fold` with a local `ptbxl_database.csv`: 2,082/2,082 are fold 10 (fold 10 has 2,198 records in total). Label counts over the 2,082: NORM 925, MI 532, STTC 507, CD 481, HYP 247; 489 items have more than one label. Prompt (verbatim from the rows): "You are provided with an ECG signal image. Please classify the ECG image into the following diagnostic statement classes:\nNORM: Normal ECG\nMI: Myocardial Infarction\nSTTC: ST/T Change\nCD: Conduction Disturbance\nHYP: Hypertrophy. Directly output the class name and separate with a semicolon." Gold answers look like "NORM" or "STTC;MI". The `_hr` image names suggest 500 Hz records were rendered (our inference from the filename).

Our setting for reference: LoRA-tuned 30B MLLM, 12-lead PTB-XL images (clean renders and phone-photo style), PTB-XL folds 9/10, metrics = label-set Jaccard over 5 superclasses, superclass macro-AUROC, rhythm AUROC (SR/SBRAD/STACH/AFIB), macro-F1, per-class sensitivity, HR MAE.

---

## (a) Table

Abbreviations: Sup = PTB-XL superclasses NORM/MI/STTC/CD/HYP. "Hard-label AUC" = AUC computed from 0/1 predictions (see PULSE section), which equals mean over classes of (sensitivity + specificity)/2 (our derivation from the code, not stated by the authors).

| Source (URL, table) | Model | Input | Dataset / split / task | Metric as defined | Value | ZS / FT | Comparability with our metrics |
|---|---|---|---|---|---|---|---|
| PULSE arXiv v1, https://arxiv.org/html/2410.19008, Table 3 | Random | image | ECGBench PTB-XL Super, n=2,082, fold not stated in paper but all 2,082 ids are PTB-XL strat_fold 10 (verified via HF rows, see top); 5 labels Sup | macro AUC / macro F1 / Hamming loss (hard-label, see below) | 50.3 / 33.2 / 50.1 | - | Floor for hard-label metrics |
| same, Table 3 | GPT-4o | image only (ecg-image-kit renders) | same | same | 55.6 / 28.3 / 26.2 | zero-shot | Hard-label AUC, NOT score-based AUROC. Macro-F1 over same 5 labels is the closest shared metric |
| same, Table 3 | GPT-4o mini | image | same | same | 52.0 / 20.4 / 31.7 | ZS | as above |
| same, Table 3 | Gemini 1.5 Pro | image | same | same | 50.7 / 15.3 / 27.9 | ZS | as above (no Gemini Flash in paper) |
| same, Table 3 | Claude 3.5 Sonnet | image | same | same | 54.0 / 27.5 / 29.6 | ZS | as above |
| same, Table 3 | LLaVA-Med | image | same | same | 50.0 / 12.3 / 28.1 | ZS | as above |
| same, Table 3 | LLaVA-1.6-Vicuna-7B (PULSE's base model) | image | same | same | 50.0 / 15.8 / 29.4 | ZS | **Published base row for PULSE's base->tuned gain** |
| same, Table 3 | LLaVA-OneVision-7B / -72B | image | same | same | 49.8 / 11.4 / 34.5 ; 50.6 / 29.6 / 50.4 | ZS | as above |
| same, Table 3 | Qwen2-VL-7B / -72B | image | same | same | 51.3 / 22.4 / 30.8 ; 54.0 / 28.3 / 30.2 | ZS | as above |
| same, Table 3 | InternVL2-8B / -40B / -Llama3-76B | image | same | same | 50.6 / 14.3 / 27.8 ; 51.2 / 18.7 / 34.6 ; 50.4 / 9.4 / 35.6 | ZS | as above |
| same, Table 3 | **PULSE-7B** (arXiv v1) | image | same | same | **82.4 / 74.8 / 11.0** | FT on ECGInstruct (>1M samples) from llava-v1.6-vicuna-7b | **Published base->tuned: AUC 50.0->82.4, F1 15.8->74.8, HL 29.4->11.0** (README gives full-model hyperparameters; no LoRA mentioned) |
| PULSE journal (npj Digit Med 2026), https://pmc.ncbi.nlm.nih.gov/articles/PMC13136441/, Table 1 | **PULSE-7B** (journal version) | image | PTB-XL Super, 2,082 samples (Table 7), fold 10 (verified via HF rows) | Macro AUC / Macro F1 / Hamming Loss | **82.9 / 76.9 / 10.2** | FT | Differs from arXiv v1; cite with version label. Pairing it with the arXiv-only base row (50.0) mixes versions. GPT-4o / Gemini 1.5 Pro / Claude 3.5 rows identical to arXiv |
| same, Table 1 | MMCL; MOMENT | not stated on fetched page | PTB-XL Super | Macro AUC | 81.6; 83.3 | not stated | Model type, modality and protocol not stated on fetched page |
| PULSE arXiv, Table 3 | MERL; ST-MEM; METS | not stated on fetched page ("† results from original papers") | PTB-XL Super | AUC; AUC; F1 | 74.2†; 71.4†; F1 65.7† | copied from original papers | Copied numbers, protocol differs |
| PULSE arXiv, Table 3 | ECG-GPT | not stated on fetched page (∗ = "obtained using the provided online software") | PTB-XL Super | AUC / F1 / HL | 69.5∗ / 53.9∗ / 20.1∗ | not stated | Scoring pipeline for this row not stated on fetched page |
| PULSE arXiv, Table 3 | GPT-4o ; PULSE-7B | image | PTB-XL Report, 500 random reports from PTB-XL test set | GPT-4o-judged score /100 (rhythm, waveform, diagnosis, 0-10 each, averaged, scaled) | 50.2 ; 61.3 (journal: 65.4) | ZS ; FT | Not comparable (LLM-judge report score) |
| PULSE arXiv, Table 3 | GPT-4o ; Claude 3.5 Sonnet ; PULSE-7B | image | ECG-QA (PTB-XL-based), n=1,317 | accuracy | 35.2 ; 34.2 ; 73.8 (journal PULSE: 71.6) | ZS ; ZS ; FT | Not comparable (QA accuracy) |
| PULSE arXiv, Table 4 | GPT-4o ; Claude 3.5 Sonnet ; PULSE-7B | image | CPSC 2018 (out-of-domain), n=2,061 | macro AUC / F1 / HL | 50.9/10.6/18.2 ; 52.8/11.5/18.9 ; 76.9/57.6/8.6 | ZS ; ZS ; FT | Not PTB-XL. Other Table 4 columns (CSN, G12EC, MMMU-ECG, ECG Arena) in section (b) |
| PULSE journal, PMC13136441, Table 5 | PULSE-7B | digital image vs printed-and-photographed | 150 cases from out-of-domain sets | CPSC F1 / CPSC AUC / CSN acc / G12EC acc | digital 59.0/75.2/96.0/81.4 ; photographed 47.8/70.6/92.0/80.0 | FT | Only published MLLM photo-vs-digital delta found; not PTB-XL |
| GEM, https://arxiv.org/html/2503.06073 (v2), Table 2 | GEM (SFT PULSE) | **signal + image** | ECGBench PTB-XL Super | AUC / F1 / HL (ECGBench) | 83.4 / 75.8 / 11.0 | FT | Not image-only; same hard-label metric |
| same, Table 2 | GEM (SFT LLaVA) | signal + image | same | same | 81.8 / 73.6 / 11.6 | FT | Not image-only |
| same, Table 2 | ablation "TS only" ; "TS+IMG" | signal ; signal+image | same | same | 81.2/72.5/11.9 ; 82.7/74.8/11.1 | FT | Shows signal-only is close to image results |
| same, Table 3 | GEM (SFT PULSE) | signal + image | PTB-XL Report ; ECG-QA | GPT-4o-judged score ; accuracy | 67.1 ; 73.6 | FT | Not comparable |
| same, Table 1 | PULSE ; GEM (SFT PULSE) | image ; signal+image | PTB-XL (out-of-domain) grounded interpretation | "Diagnosis Accuracy" (rubric criteria in App. A.2; scorer not confirmed on fetched text) | 59.24 ; 73.59 | FT | Not comparable (rubric-scored free text) |
| ECG-R1, https://arxiv.org/html/2602.04279, Table 5 (App. C.3) | ECG-R1 | paper: model takes rendered image + time series; modality used in Table 5 not stated | ECGBench PTB-XL Super | macro AUC / macro F1 / HL | 81.7 / 73.7 / 11.4 | fine-tuned; recipe not extracted | Table 5 repeats GPT-4o 55.6/28.3/26.2 and PULSE 82.4/74.8/11.0, GEM 83.4/75.8/11.0 |
| ECG-Chat, https://arxiv.org/html/2408.08849, Tables IV-VI | ECG-Chat | **signal** (1D ViT) | PTB-XL classification, label set/averaging not specified | "Classification (F1)" | 52.8 (Table IV/V); 54.6 / 52.8 / 54.4 by encoder size (Table VI(b)) | FT | Signal-based, metric undefined; do not cite next to ours |
| Ahammad et al., https://arxiv.org/pdf/2606.22889, Table 3 (LLMs) | GPT-4.1 / GPT-5.2 / Gemini-2.5 Pro | image only (6x2 renders, grid-free and grid-based) | **SPH internal test set** (1,488 images), NOT PTB-XL; binary normal vs abnormal | ROC-AUC from elicited 0-100 confidence (mean±SD over 3 runs) | grid-free 0.515±0.011 / 0.531±0.009 / 0.516±0.003; grid-based 0.531±0.014 / 0.531±0.014 / 0.522±0.005 | ZS | Score-based AUROC from a generative model (confidence elicitation), binary task, not PTB-XL |
| same, PDF results table "External Validation (PTB-XL)" | ResNet18 / DenseNet121 / VGG16 / LeadGroupECG (**non-LLM CNNs**) | image only (renders) | **PTB-XL fold 10**, 100%-validated diagnoses, n=1,685 (615 N / 1,070 AB); binary normal vs abnormal; trained on SPH, no retraining | ROC-AUC (softmax probs), mean±SD of 5 runs | 0.862±0.017 / 0.851±0.032 / 0.845±0.014 / 0.863±0.015 | trained on other data (external validation) | Non-LLM, image-based, PTB-XL fold 10, but binary NORM-vs-rest, not 5-class macro |
| PhysioNet Challenge 2024, https://moody-challenge.physionet.org/2024/results/ + official_scores_classification.tsv | AIMED (rank 1) / Inventec AIC (2) / BAPORLab (3) (**non-LLM**) | image only (scans/photos of paper ECGs) | Hidden data; results page: "paper ECGs from the PTB-XL data"; 11 classes (NORM, Acute MI, Old MI, STTC, CD, HYP, PAC, PVC, AFIB/AFL, TACHY, BRADY) | macro F-measure | Leaderboard 0.817 / 0.742 / 0.730; "Mobile phone photos of clean papers" 0.644 / 0.697 / 0.609 | trained | 11-class macro-F, not 5-superclass; only published phone-photo condition numbers on PTB-XL-derived images |
| Strodthoff et al., https://arxiv.org/html/2004.13701v1, Table II | resnet1d_wang (best single, superdiag.); xresnet1d101 (best single, rhythm); ensemble | **SIGNAL** (raw 12-lead) | PTB-XL superdiagnostic (5 classes); rhythm (12 classes) | term-centric macro-averaged AUC | superdiag 0.930 (±0.006), ensemble 0.934; rhythm 0.957 (±0.015), ensemble 0.965 | supervised | SIGNAL-based upper reference. Rhythm task is 12 classes, not our 4. Fold 10 = test per GitHub README (https://github.com/helme/ecg_ptbxl_benchmarking), README superdiag AUC resnet1d_wang 0.930, xresnet1d101 0.928 |
| Life (Basel) 2026, https://pmc.ncbi.nlm.nih.gov/articles/PMC13117897/, Table 3 (context only) | ChatGPT-5.3 / Gemini 3.1 Pro / Claude Opus 4.6 / ERNIE 5.0 / Grok 4.1 | image (source not stated) | 13 clinical ECGs, not PTB-XL | heart-rate MAE (bpm) | 14.8 / 17.5 / 19.2 / 31.7 / 46.7 | ZS | Only published MLLM HR-MAE found; n=13, image source unstated: context only |

---

## (b) Per-paper notes

### 1. PULSE / ECGInstruct / ECGBench (Liu et al., arXiv 2410.19008 v1; npj Digital Medicine 2026)
- URLs fetched: https://arxiv.org/html/2410.19008 (v1), https://pmc.ncbi.nlm.nih.gov/articles/PMC13136441/ (journal), https://github.com/AIMedLab/PULSE (README), https://raw.githubusercontent.com/AIMedLab/PULSE/HEAD/evaluation/evaluate_ecgbench.py (eval code), https://huggingface.co/datasets/PULSE-ECG/ECGBench, https://huggingface.co/PULSE-ECG/PULSE-7B.
- Tasks using PTB-XL: **PTB-XL Super** (abnormality detection, close-ended, 2,082 samples, Table 2), **PTB-XL Report** (500 reports "randomly selected from the test set of PTB-XL"), and **ECG-QA** ("constructed based on PTB-XL", 1,317 samples). The PTB-XL fold used for PTB-XL Super is not stated in either paper version, but the public HF rows show all 2,082 items are PTB-XL strat_fold 10 (see top of file); journal: "a dedicated subset is strictly held out for testing, with no overlap with training samples."
- Image generation: "For all datasets, we first synthesize images using raw signals" with ECG-image-kit (Shivashankara et al., 2024). Base style black traces, red grid, 4x3 layout; augmentations (App. C) include wrinkles/creases, random rotations "to simulate misaligned scans or prints", resolution/aspect changes, background tint, noise, grid removal "with a 0.02 probability", printed metadata, 12x1 and 6x2 layouts; roughly 1:1 augmented vs standard. Not photographs. MMMU-ECG and ECG Arena use real-world images from textbooks, case reports and web material.
- Metric definition (Sec. 3.2): "We use macro AUC, macro F1, and hamming loss (HL) for multi-label datasets, and accuracy for others." Appendix: multi-label metrics apply to PTB-XL Super, CODE-15%, CPSC 2018 "where multiple correct labels may exist". The paper does not say how AUC is obtained from generated text.
- **How AUC is actually computed (eval code)**: labels are parsed by case-sensitive substring match and AUC is computed on the resulting 0/1 vectors:
  - `label_space = ["NORM","MI","STTC","CD","HYP"]` (eval_ptb_test)
  - `predict = [label for label in label_space if label in item["text"]]`
  - `f1_scores = f1_score(y_true_bin, y_pred_bin, average=None)` then `np.mean(f1_scores_all)` (macro F1)
  - `auc = roc_auc_score(y_true_bin[:, i], y_pred_bin[:, i])` per class, then `np.mean(auc_scores)`
  - `hl = hamming_loss(y_true_bin, y_pred_bin)`
  So the "macro AUC" is a single-threshold AUC per class = (sensitivity + specificity)/2 averaged over the 5 superclasses (our derivation). Substring parsing means e.g. "NORM" also matches inside an upper-case "ABNORMAL" (our observation from the code).
- Label set: 5 superclasses NORM, MI, STTC, CD, HYP (from code; the paper itself does not list them).
- Other ECGBench columns, arXiv v1 Table 4 (out-of-domain): CSN accuracy / G12EC accuracy / MMMU-ECG accuracy / ECG Arena score: GPT-4o 57.5 / 49.2 / 43.5 / 33.5; GPT-4o mini 32.1 / 33.2 / 39.5 / 30.1; Gemini 1.5 Pro 50.5 / 36.0 / 40.0 / 31.2; Claude 3.5 Sonnet 51.5 / 51.4 / 42.0 / 37.1; LLaVA-Med 13.8 / 14.1 / 27.0 / 15.9; Qwen2-VL-72B 35.5 / 42.9 / 35.0 / 10.3; InternVL2-40B 41.0 / 45.0 / 30.5 / 28.0; LLaVA-OneVision-72B 44.0 / 42.6 / 35.0 / 15.5; PULSE-7B 85.2 / 78.2 / 58.0 / 38.9. CODE-15% (Table 3, AUC/F1/HL): GPT-4o 59.9/24.9/15.7; PULSE-7B 90.7/85.4/5.0 (journal 91.7/87.0/4.6).
- PULSE base model: README says PULSE is trained from `llava-v1.6-vicuna-7b`; 3 epochs, lr 2e-5, global batch 128 (README). The HF model card does not name the base model; it says ECGInstruct "contains over one million instruction-tuning samples".
- Journal Table 5: printed-and-photographed vs digital on 150 out-of-domain cases; authors call it "only modest performance degradation".

### 2. GEM (arXiv 2503.06073 v2), https://arxiv.org/html/2503.06073
- Inputs: raw multi-lead time series (ECG-CoCa encoder) **and** 12-lead images (LLaVA CLIP encoder), images generated from signals with ECG-image-kit. Base LLM: LLaVA-7B or PULSE, one epoch SFT.
- Uses the ECGBench metrics unchanged (Table 2), so PTB-XL Super numbers inherit the hard-label AUC. Not image-only, so not like-for-like with an image-only system.
- Grounding benchmark (Table 1) uses rubric scores (who scores them was not confirmed in the fetched text), e.g. "DiagnosisAccuracy evaluates whether the generated diagnosis is correct, specific, and supported by ECG findings." Section 4.7: no significance tests or error bars.

### 3. ECG-Chat (arXiv 2408.08849 v2), https://arxiv.org/html/2408.08849
- **Signal-based** (1D ViT on waveforms). PTB-XL used for zero-shot retrieval (2K test records, Recall@K), report generation (CE precision/recall/F1 with labels "annotated by GPT-4"; Disease/Form/Rhythm groups) and "Classification (F1)" with no label set or averaging stated. No macro-AUC, no MLLM-image baselines. Not citable next to ours.

### 4. General MLLMs zero-shot on ECG images
- **ECGBench (above)** is the only fetched source with general MLLMs (GPT-4o, GPT-4o mini, Gemini 1.5 Pro, Claude 3.5 Sonnet, Qwen2-VL, LLaVA-Med, LLaVA-OneVision, InternVL2) on **rendered PTB-XL images** with 5-superclass metrics.
- **Ahammad, Abbott, Dorraki, arXiv 2606.22889** (PDF; HTML 404). GPT-5.2, GPT-4.1, Gemini 2.5 Pro zero-shot on 1,488 rendered SPH images (750 N / 738 AB), binary. Prompt (Table 2 of paper): "Classify this ECG image as Normal or Abnormal. Provide a confidence score from 0 to 100. Return only JSON ...". "Model outputs were converted into probabilistic scores by mapping confidence values to class probabilities." Result: "near-chance level discrimination (ROC-AUC 0.51 – 0.53 across GPT-4.1, GPT-5.2, and Gemini-2.5 Pro)". The LLMs were not run on PTB-XL.
- **ECG-R1 (arXiv 2602.04279)**: dual-modality (image from ECG-image-kit + time series), Table 5 reuses ECGBench metric "macro AUC, macro F1, and hamming loss (HL)"; ECG-R1 81.7/73.7/11.4 on PTB-XL Super. Authors say ECG-R1 is "not explicitly optimized for abnormality detection".
- **HeartcareGPT (arXiv 2506.05831)**: Heartcare-Bench closed-QA accuracy (averages, Table 1: Claude-3.5 31.23, GPT5 28.30, Qwen2.5-VL-7B 32.67, HeartcareGPT-7B 83.42) on ECG-QA pairs "primarily those derived from PTB-XL"; images for image-only baselines rendered with Matplotlib ("Diverse Image Generator"). QA accuracy, not 5-superclass classification; per-source PTB-XL breakdown not given. Not in main table.
- **Life (Basel) 2026 (PMC13117897)**: 5 frontier MLLMs via web UI, 13 ECGs, 5 runs each; only published MLLM heart-rate MAE found (Table 3). Image source not stated, not PTB-XL. Context only.

### 5. Non-LLM image-based references on PTB-XL images
- **Ahammad et al. 2606.22889**: CNNs trained on rendered SPH images, externally validated on rendered PTB-XL fold 10 ("Only the test fold (Fold = 10) of PTB-XL was used for external validation, where only the diagnoses with 100% physician validation ... were considered"), 6x2 layout, 25 mm/s, 10 mm/mV, downsampled to 908x1280. ROC-AUC 0.845-0.863 (binary). Note the PDF labels both the LLM-protocol table and the CNN-results table "Table 2"; the CNN numbers are in the table captioned "The overall performance of the CNN-based models...".
- **PhysioNet Challenge 2024**: training on PTB-XL with ECG-Image-Kit synthetic images; "the evaluation metric for the classification task is the macro F-measure"; 11 classes. Results page: "The leaderboard scores are scores reported during the official phase on color and black-and-white scans of paper ECGs from the PTB-XL data. The other scores are scores for models retrained on the full test set and evaluated on variants of the paper ECGs from the PTB-XL data, including scans and photographs of clean, stained, and deteriorated ECG papers and photographs of computer monitors". The challenge main page (https://moody-challenge.physionet.org/2024/) instead says hidden sets "will have actual scans or photographs of paper ECGs" drawn from other databases; the two pages describe the hidden data differently. Full per-condition rank-1 (AIMED) row: color scans clean 0.833, B&W scans clean 0.796, phone photos clean 0.644, phone photos stained 0.636, phone photos deteriorated 0.711, color scans deteriorated 0.830, B&W scans deteriorated 0.775, monitor screenshots 0.636.

### 6. Signal-based reference: Strodthoff et al. 2020 (arXiv 2004.13701 v1)
- Primary metric: term-centric macro-averaged AUC ("which we will use as primary evaluation metric"). Superdiagnostic = "five coarse superclasses"; rhythm = 12 classes (Table I). Table II: superdiag best single resnet1d_wang 0.930, ensemble 0.934; rhythm best single xresnet1d101 0.957, ensemble 0.965. Folds: GitHub README says "we use folds 1-8 for training, fold 9 as validation set and fold 10 as test set" (the paper HTML did not state PTB-XL fold numbers in the fetched text).

### Found in search, not fetched (no numbers used)
ECG-Expert-QA (arXiv 2502.17475), CardioBench/MyoCardBench (arXiv 2607.25186), ECG-LLM (arXiv 2607.16323), JMIR AI 2025 GPT-4o ECG-image study (https://ai.jmir.org/2025/1/e74426), PMC12375907 GPT-4o 6-diagnosis study, arXiv 2607.20814 (guide-grounded MLLMs), MEIT (arXiv 2403.04945), Q-Heart, anyECG, MedXpertQA ECG subset (no results surfaced).

---

## (c) What we can cite

**Closest like-for-like**: ECGBench **PTB-XL Super** (PULSE paper, arXiv 2410.19008 v1 Table 3; journal PMC13136441 Table 1). It is the only published set of numbers for generative MLLMs reading **rendered 12-lead PTB-XL images** on the **same 5 superclasses** (NORM/MI/STTC/CD/HYP). Citable rows:
- zero-shot general MLLMs: GPT-4o 55.6 AUC / 28.3 macro-F1 / 26.2 HL; Claude 3.5 Sonnet 54.0 / 27.5 / 29.6; Gemini 1.5 Pro 50.7 / 15.3 / 27.9; Qwen2-VL-72B 54.0 / 28.3 / 30.2;
- published base->tuned pair: LLaVA-1.6-Vicuna-7B 50.0 / 15.8 / 29.4 -> PULSE-7B 82.4 / 74.8 / 11.0 (arXiv v1) or 82.9 / 76.9 / 10.2 (journal). Cite both with version labels; the base row is only in arXiv Table 3, so the clean pair is arXiv-to-arXiv (50.0 -> 82.4). Pairing 50.0 with the journal 82.9 mixes versions.

**Which metric to put next to ours**
- **Macro-F1 over the 5 superclasses** is the cleanest shared metric (sklearn `f1_score(average=None)` then mean, over the labels present in ground truth).
- **Do not put our score-based macro-AUROC beside their "macro AUC"**: their AUC is computed from 0/1 parsed predictions, i.e. mean (sensitivity+specificity)/2 per class. A score-based AUROC from token probabilities or confidence will usually be higher than a hard-label AUC for the same model. To be comparable, recompute on our outputs: hard-label per-class AUC (= (sensitivity+specificity)/2, so per-class specificity is needed as well as sensitivity), macro-F1 and Hamming loss over the 5 labels. Because ECGBench ptb-test is exactly 2,082 fold-10 records, we can also score on that same id list.
- **Jaccard**: no published label-set Jaccard for MLLMs on PTB-XL images was found; Hamming loss is the nearest set-level metric they report.
- **Rhythm AUROC (SR/SBRAD/STACH/AFIB)**: no MLLM-on-PTB-XL-image rhythm number was found. Strodthoff rhythm AUC (0.957 single model, 0.965 ensemble) is signal-based and over 12 rhythm classes, so it is an upper-bound context only.
- **HR MAE**: no PTB-XL number; the only MLLM HR-MAE found is the 13-ECG Life (Basel) study (ChatGPT-5.3 14.8, Gemini 3.1 Pro 17.5, Claude Opus 4.6 19.2, ERNIE 5.0 31.7, Grok 4.1 46.7 bpm), context only.
- **Phone photos**: the only published photo-condition numbers are PhysioNet 2024 (non-LLM, 11-class macro-F, e.g. rank-1 0.644 on phone photos of clean papers vs 0.833 on color scans) and PULSE journal Table 5 (150 out-of-domain cases, CPSC AUC 75.2 digital vs 70.6 photographed).

**Caveats to state when citing ECGBench**
1. Fold: the paper does not state it, but the HF rows show all 2,082 ptb-test items are PTB-XL strat_fold 10 (2,082 of fold 10's 2,198 records). Ours is folds 9/10, so report a fold-10-only number (ideally on the same 2,082 ids) for a like-for-like line. Whether ECGInstruct training data used fold 9 is not checked.
2. Renderer: ECG-image-kit with paper-artifact augmentations, 4x3 base layout (ours: own renders + phone-photo style).
3. Label parsing: case-sensitive substring matching of NORM/MI/STTC/CD/HYP in free text.
4. Prompt: not given in the paper; the HF rows show it (quoted at top): list the 5 classes with names, "Directly output the class name and separate with a semicolon."
5. Base->tuned in PULSE is fine-tuning of a 7B LLaVA-1.6 model on >1M ECG instructions (README lists lr 2e-5, 3 epochs, ZeRO-2; no LoRA mentioned), not LoRA on a 30B model.
6. GEM (83.4) and ECG-R1 (81.7) use signal + image models and should not be cited as image-only.
7. Score-based AUROC for zero-shot frontier MLLMs from elicited confidence is reported only on non-PTB-XL binary data (Ahammad et al.: 0.515-0.531), so a "GPT-class AUROC near chance" statement is supported but not on PTB-XL superclasses.

---

## (d) Pages tried that could not be loaded / used
- https://huggingface.co/datasets/PKU-Alignment/ECGBench: HTTP 401 (wrong org; the real card is PULSE-ECG/ECGBench, which loaded).
- https://huggingface.co/datasets/PULSE-ECG/ECGBench and https://huggingface.co/PULSE-ECG/PULSE-7B: loaded, but leaderboard/results are images only, so no numbers taken from them.
- https://raw.githubusercontent.com/AIMedLab/PULSE/main/evaluation/evaluate_ecgbench.py: 404 (the HEAD path worked).
- https://arxiv.org/html/2606.22889: 404; used the arXiv PDF instead (1.7 MB, text extracted locally).
- https://www.nature.com/articles/s41746-026-02551-3: redirect to Nature login/cookie flow, not followed; used the PMC copy instead.
- https://arxiv.org/abs/2505.04653 (AMIE multimodal): loaded, no PTB-XL ECG numbers on the abstract page; not pursued.
- GitHub API unauthenticated tree call returned an error; the authenticated `gh api` read-only call worked.

---

## Appendix: full ECGBench rows for the named models (arXiv 2410.19008 v1, re-extracted from raw HTML)

Table 3 (in-domain): PTB-XL Super AUC / F1 / HL | PTB-XL Report score | CODE-15% AUC / F1 / HL | ECG-QA acc

| Model | PTB-XL Super | PTB-XL Report | CODE-15% | ECG-QA |
|---|---|---|---|---|
| Random | 50.3 / 33.2 / 50.1 | 0 | 48.8 / 15.0 / 32.1 | 16.2 |
| GPT-4o | 55.6 / 28.3 / 26.2 | 50.2 | 59.9 / 24.9 / 15.7 | 35.2 |
| GPT-4o mini | 52.0 / 20.4 / 31.7 | 37.1 | 57.5 / 22.0 / 15.1 | 14.9 |
| Gemini 1.5 Pro | 50.7 / 15.3 / 27.9 | 35.9 | 56.7 / 20.0 / 15.9 | 33.2 |
| Claude 3.5 Sonnet | 54.0 / 27.5 / 29.6 | 43.7 | 58.3 / 20.3 / 17.8 | 34.2 |
| LLaVA-Med | 50.0 / 12.3 / 28.1 | 24.3 | 69.2 / 27.0 / 33.4 | 29.5 |
| LLaVA-1.6-Vicuna-7B | 50.0 / 15.8 / 29.4 | 16.5 | 50.1 / 1.0 / 13.6 | 13.3 |
| LLaVA-OneVision-7B | 49.8 / 11.4 / 34.5 | 30.0 | 58.7 / 17.0 / 20.6 | 20.4 |
| LLaVA-OneVision-72B | 50.6 / 29.6 / 50.4 | 40.6 | 52.3 / 7.0 / 13.1 | 25.0 |
| Qwen2-VL-7B | 51.3 / 22.4 / 30.8 | 43.0 | 60.7 / 24.8 / 20.5 | 20.4 |
| Qwen2-VL-72B | 54.0 / 28.3 / 30.2 | 48.9 | 60.6 / 23.6 / 16.1 | 23.7 |
| InternVL2-8B | 50.6 / 14.3 / 27.8 | 38.1 | 55.8 / 16.1 / 17.7 | 22.3 |
| InternVL2-40B | 51.2 / 18.7 / 34.6 | 41.8 | 56.7 / 16.2 / 17.4 | 18.2 |
| InternVL2-Llama3-76B | 50.4 / 9.4 / 35.6 | 41.4 | 59.0 / 20.2 / 20.5 | 21.8 |
| PULSE-7B | 82.4 / 74.8 / 11.0 | 61.3 | 90.7 / 85.4 / 5.0 | 73.8 |

Table 4 (out-of-domain): CPSC 2018 AUC / F1 / HL | CSN acc | G12EC acc | MMMU-ECG acc | ECG Arena score

| Model | CPSC 2018 | CSN | G12EC | MMMU-ECG | ECG Arena |
|---|---|---|---|---|---|
| Random | 51.2 / 15.1 / 28.8 | 11.6 | 12.1 | 24.2 | 0 |
| GPT-4o | 50.9 / 10.6 / 18.2 | 57.5 | 49.2 | 43.5 | 33.5 |
| GPT-4o mini | 49.2 / 11.0 / 25.5 | 32.1 | 33.2 | 39.5 | 30.1 |
| Gemini 1.5 Pro | 50.1 / 7.4 / 20.5 | 50.5 | 36.0 | 40.0 | 31.2 |
| Claude 3.5 Sonnet | 52.8 / 11.5 / 18.9 | 51.5 | 51.4 | 42.0 | 37.1 |
| LLaVA-Med | 50.0 / 2.5 / 20.2 | 13.8 | 14.1 | 27.0 | 15.9 |
| LLaVA-1.6-Vicuna-7B | 50.5 / 19.7 / 66.0 | 23.7 | 23.3 | 28.0 | 16.0 |
| LLaVA-OneVision-7B | 49.6 / 8.0 / 28.3 | 23.3 | 25.7 | 26.0 | 22.5 |
| LLaVA-OneVision-72B | 51.5 / 12.8 / 29.4 | 44.0 | 42.6 | 35.0 | 15.5 |
| Qwen2-VL-7B | 49.4 / 17.5 / 46.3 | 25.5 | 32.9 | 31.5 | 8.5 |
| Qwen2-VL-72B | 50.7 / 9.8 / 18.9 | 35.5 | 42.9 | 35.0 | 10.3 |
| InternVL2-8B | 52.1 / 8.2 / 22.2 | 47.7 | 37.5 | 30.0 | 22.9 |
| InternVL2-40B | 52.4 / 8.2 / 21.4 | 41.0 | 45.0 | 30.5 | 28.0 |
| InternVL2-Llama3-76B | 51.3 / 6.5 / 20.4 | 26.6 | 34.7 | 38.0 | 22.5 |
| PULSE-7B | 76.9 / 57.6 / 8.6 | 85.2 | 78.2 | 58.0 | 38.9 |

Journal version (PMC13136441, raw HTML) PULSE-7B rows: in-domain 82.9 / 76.9 / 10.2 | 65.4 | 91.7 / 87.0 / 4.6 | 71.6; out-of-domain 80.7 / 65.4 / 6.8 | 87.9 | 81.4 | 64.0 | 41.5.
