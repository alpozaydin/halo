# Literature fetched for r4-recipe (by a fetcher subagent, 9 Dec ~05:20 TR). Every number from the URL given.

Q1 CoT at inference on perception/classification
- Sprague et al., https://arxiv.org/html/2409.12183 Sec.3 Fig.2: CoT gains symbolic +14.2, math +12.3, logical +6.9; all other categories 56.8 with CoT vs 56.1 without.
- Liu et al. "Mind Your Step", https://arxiv.org/html/2410.21333 Table 2 (facial recognition, visual): CoT lowered accuracy for all six MLLMs, e.g. GPT-4o 64.0->51.2, Gemini 1.5 Pro 66.0->54.6, Claude 3 Opus 44.0->29.6. Table 6 (aggregating features): CoT mostly helped (Claude 3.5 Sonnet 81->95).
- https://arxiv.org/html/2601.06993v1 Table 1, fine-grained visual classification answer-only vs CoT avg: Qwen2-VL-2B 60.5 vs 55.9; Qwen2-VL-7B 61.2 vs 57.8; Qwen2.5-VL-7B 57.7 vs 51.8.
- https://arxiv.org/html/2603.06665 Table 1 (medical VQA): CoT below direct for all 7 models; avg gaps Qwen3VL-8B -3.33, Lingshu-7B -8.54, Hulu-Med-7B -14.33, Gemini-3-Flash -5.09.

Q2 Rationale SFT vs label-only SFT
- Distilling step-by-step, https://ar5iv.labs.arxiv.org/html/2305.02301 Table 2 (T5-Base, 100% data, e-SNLI/ANLI/CQA/SVAMP): label-only 88.38/43.58/62.19/62.63; single-task rationale+label 88.88/43.50/61.37/63.00; multi-task (rationale as separate output) 89.51/49.58/63.29/65.50. Paper: single-task "can at times leads to worse performance than standard finetuning".
- LLaVA-CoT, https://arxiv.org/html/2411.10440 Table 3 (MMStar, direct vs CoT training): fine-grained perception 48.0 vs 46.8; instance reasoning 65.6 vs 63.2; coarse perception 68.4 vs 68.8; math 51.6 vs 64.0; logical 52.0 vs 58.0.
- "To Think or Not To Think", https://arxiv.org/html/2503.16188v6 Table 5 (Qwen2-VL-2B, 11 classification sets, 4-shot): SFT 70.65, Thinking-RFT 81.25, No-Thinking-RFT 84.39; Table 7 (7B): 77.29 vs 81.93; Table 6 train time 1587 vs 94 min.

Q3 ECG MLLMs
- GEM, https://arxiv.org/html/2503.06073 Sec.4.1/App.A.1: 30k ECG-Grounding pairs (MIMIC-IV-ECG), GPT-4o writes rationales given image + machine measurements (FeatureDB: HR, RR, P amp/dur, PR, QRS amp/dur, T, ST, QT, QTc) + true report; <=300 words; no rationale-vs-none ablation. Table 2 PTB-XL Super AUC/F1: TS-only 81.2/72.5, TS+IMG 82.7/74.8 (PULSE listed 83.4/75.8 there).
- PULSE/ECGInstruct, https://arxiv.org/html/2410.19008: targets mostly direct labels; Table 3 PULSE-7B (image) PTB-XL Super AUC 82.4, F1 74.8; GPT-4o 55.6/28.3. Sec 4.6: step-wise reasoning data = future work.
- ECG-Chat https://arxiv.org/html/2408.08849: signal input, not image.

Q4 STaR faithfulness: https://arxiv.org/html/2203.14465 Sec.6: "settings with a high level of chance performance (e.g. binary decisions) yield many poor rationales"; Sec.4.4 chance ~20% on 5-way MC regardless of reasoning quality. No absolute faithfulness rate.
