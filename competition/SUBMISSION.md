# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): not applicable, post-training track
- Best-use tracks: modal, white-circle (what ran on each: `partner.used` in the manifest)
- Team lead: @alpozaydin
- Write-up: https://inek3-ecg-image-reader.static.hf.space/writeup.html
- Post on X: <!-- the address in finetune.post -->
- Trajectories: none. Our agents' session logs hold personal data and credentials, so we do not publish them
- Branch of the public fork that holds the final code: work

## What changed and why

A rank-64 LoRA, trained with Halo's SFT, teaches Muse Glimmer 30B to interpret a 12-lead ECG image, which base Glimmer does near chance. It answers in a fixed report: heart rate and three other measurements, yes or no for four rhythms and five PTB-XL diagnosis groups, and it abstains on unreadable images. It trained on 19,020 rendered ECGs from PTB-XL folds 1 to 8, 571 abstention examples and 6,900 general prompts answered by base Glimmer. The one change to Halo is an opt-in label mask on the route token that opens each reply (`HALO_MASK_TURN_START_ROUTE`, `halo/data/completion_spans.py`): in our one-seed pilot the general prompts alone still lost tool use, and the mask removed that drop. Fold 9 chose checkpoint 1640. Fold 10, with no patient shared with training, is the test.

## Result

S is the mean of balanced accuracy over the five diagnosis groups and over the four rhythms, parsed from the generated outputs (0 to 1, chance 0.5). On the 1,000 fixed fold 10 records (the frozen half of `inek3/ecg/splits/fold10-v1.json`), clean images, low effort, temperature 0, one vLLM server on one B200, mean of eval seeds 0, 1 and 2:

| Set | Base S | Adapter S | Ours minus base, points |
|---|---:|---:|---:|
| Fixed, 3 seeds | 0.549 | 0.865 | +31.7, +31.6, +31.7 per seed |
| Fixed, seed 0 | 0.548 | 0.865 | +31.7 [+30.0, +33.5] |
| Fresh draw 20261211, 200 records, seed 0 | 0.562 | 0.849 | +28.7 [+22.4, +34.3] |

Intervals are paired patient bootstraps. Training seed 42.

## How to reproduce

```bash
# Retrain (run.command, one B200, in public.ecr.aws/whitecircle/halo:blackwell-1.3.0 with this checkout at /workspace).
# Through whitehalo from the host, pass the mask into the container, or the run trains without it:
whitehalo launch sft inek3/ecg/configs/full-la-meas-hub-lora.yaml -n 1 --env HALO_MASK_TURN_START_ROUTE=76976 -- --seed=42 --data_seed=42
# The log then shows [route-mask] lines. The adapter lands in checkpoints/full-la-meas-hub-lora/checkpoint-1640.

# Serve base as "base" and the adapter as "ecg" on port 8000 (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, repo root):
bash inek3/ecg/serve.sh inek3/inek3-ecg-glimmer-lora

# Score one model and one seed. Run base first (--model base --out /tmp/inek3-eval/base), then the adapter with
# --base-out /tmp/inek3-eval/base for ours minus base. Repeat for --seeds 1 and 2. S is the first "S (selection score)" line.
VLLM_SERVER_URL=http://<host>:8000/v1 python3 -m inek3.ecg.run_eval --model ecg --seeds 0 \
  --rows hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test.jsonl \
  --controls hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test-controls.jsonl \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --part frozen --variant clean --answer-route user \
  --reasoning-effort low --max-tokens 1536 --conditions image,blank,text_only --workers 32 --out /tmp/inek3-eval/ecg

# Fresh records with your own seed (any integer except 0 and 4242). CPU only, public downloads, no token.
bash inek3/ecg/fresh.sh <seed> 200 /tmp/inek3-fresh --pool fresh --measurement-lines --heart-rate-column HR_Ventr_Global
python3 -m inek3.ecg.run_eval --model ecg --seeds 0 --rows /tmp/inek3-fresh/items.jsonl --part fresh --variant clean \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --answer-route user --reasoning-effort low --max-tokens 1536 \
  --conditions image,blank,text_only --workers 32 --out /tmp/inek3-fresh-eval/ecg
```

The submitted run took 535.7 minutes on one B200 and read the same rows from local files (`full-la-meas-lora.yaml`). From the Hub, the first step comes about 24 minutes after the launch. One eval seed takes about 10 minutes for ours and 8 for base, after about 5 minutes of server start. Revisions are in `extra`. Evaluation from the public Hub with a cold download is not yet tested.

## What it builds on

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) and [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/) (PhysioNet, CC BY 4.0): records, labels, folds and 12SL measurements.
- [ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit) (BSD-3-Clause) at `27b90f56896c9fc78b05a83ca14844ea2637aa0b`: the renderer.
- Replay prompts from ultrachat_200k, hendrycks_math, RLVR-IFeval, gsm8k and hermes-function-calling-v1 (licences in `builds_on`), answered by base Glimmer.
- Test only: [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database) (CC BY-ND 4.0, scores and ids only), [ECGBench](https://huggingface.co/datasets/PULSE-ECG/ECGBench) (no licence stated), [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/) (ODC-By 1.0).

## Limits

- Research only, not a medical device, no clinical validation. One training run, one seed.
- Sensitivity for myocardial infarction is 0.48, and the adapter interprets all 15 other line tracings among the controls as ECGs.
- It learned our renderer. On real smartphone photographs (93 fold 10 records) heart rate is overestimated on 96%, and diagnosis balanced accuracy changes by -5.78 points [-10.52, -1.49] against the digital image. On ECGBench's PTB-XL images the AUC is 68.5 out of 100 (base 54.6) after upscaling them to our size and 58.0 at native size.
- General checks over two seeds found no clear drop at default effort. At low effort tool use changes by -3.6 points [-6.2, -1.1].
- In chat the adapter gave unconditional emergency advice in 12 of 28 cases, base in 28 of 28.
- The full list is in `limitations`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @alpozaydin, 2026-12-07
- Rules read and accepted by: @egemertbalcik, 2026-12-08
- Rules read and accepted by: @HUmutI, 2026-12-09
- Rules read and accepted by: @ahmeterdempmk, <!-- date, filled in by Ahmet after he reads the Terms and the README -->
