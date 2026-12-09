# Submission

<!-- DRAFT for inek[3]. One page at most. Every number here must also be in submission.yaml; update both in the same commit. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, white-circle, lovable <!-- TODO keep in step with partner_tracks -->
- Team lead: @alpozaydin <!-- TODO confirm handle -->
- Branch of the public fork that holds the final code: TODO <!-- e.g. work, in alpozaydin/halo -->

## What changed and why

<!-- TODO 3-6 sentences. Problem: ECGs travel as paper printouts and phone photos; signal models cannot read them and
base Glimmer answers near chance (rhythm TODO %, superclass TODO %). What we did: rendered PTB-XL 1.0.3 signals with
ecg-image-kit into clean and phone-photo images with no label text, LoRA-SFT of Glimmer with Halo, then offline GRPO
with Halo on k=8 sampled answers per image, rewarded by programmatic accuracy plus six White Circle policies on the
wording. Where in Halo: new files under ecg/ only; no change to halo/. -->

## Result

<!-- TODO headline: <metric> base TODO -> ours TODO (mean of 3 seeds), B200, eval on PTB-XL fold 10 renders (patient-
disjoint from training folds 1-8), temperature TODO, max_tokens TODO, N items TODO. Then one line per point:
- rhythm accuracy, fold 10: TODO -> TODO
- superclass accuracy (single-label subset): TODO -> TODO; multi-label macro-F1: TODO -> TODO
- heart rate within 10 bpm: TODO -> TODO
- fresh items from our generator (photo style): TODO -> TODO
- White Circle flag rate on held-out provocation prompts (secondary, not in eval_command): base TODO, SFT TODO, GRPO TODO
- general check (IFEval / MMLU-Pro / GSM8K / BFCL / MMMU subsets): deltas TODO, slowdowns and drops included -->

## How to reproduce

```bash
# eval (finetune.eval_command), run on the base model and on ours, 3 seeds
TODO bash ecg/eval/run_eval.sh --model <hub id> --seed <s>
# training (finetune.command): SFT -> merge -> offline GRPO from the published scored JSONL (no White Circle calls)
TODO bash ecg/train.sh
# fresh items (the jury's generator)
TODO python ecg/data/fresh_items.py --fold 10 --n 500 --seed <s> --style photo
```

<!-- TODO GPUs: 1x B200; eval TODO min per seed; SFT TODO h; GRPO TODO h. Stage-2 config: ecg/configs/offline-grpo-glimmer-ecg.yaml -->

## What it builds on

<!-- TODO same entries as builds_on: PTB-XL 1.0.3 and PTB-XL+ 1.0.1 (PhysioNet, CC BY 4.0), ecg-image-kit <commit>
(BSD-3-Clause), Muse Glimmer 30B rev 1297fd7d (Apache-2.0), Halo <base_commit>. PULSE-7B used for evaluation only. -->

## Limits

<!-- TODO synthetic renders, not real hospital photos; rhythm label noise in PTB-XL; HR labels from PTB-XL+ algorithms;
White Circle judges text only; research prototype, not for clinical use. -->

## Acknowledgment

- Rules read and accepted by: <!-- @alpozaydin, YYYY-MM-DD -->
- Rules read and accepted by: <!-- @umut..., YYYY-MM-DD -->
- Rules read and accepted by: <!-- @egemert..., YYYY-MM-DD -->
- Rules read and accepted by: <!-- @ahmet..., YYYY-MM-DD -->
