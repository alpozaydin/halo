# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): not applicable, post-training track
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle (what ran on each is in section 6 of the manifest and in the write-up's "Platforms used")
- Team lead: @alpozaydin
- Write-up: <!-- the address in writeup -->
- Post on X: <!-- the address in finetune.post -->
- Trajectories: <!-- the entries of trajectories, or why there are none -->
- Branch of the public fork that holds the final code: work

## What changed and why

We trained a rank-64 LoRA on Muse Glimmer 30B with Halo's SFT so that it reads a 12-lead ECG from an image, a task base Glimmer does near chance. The answer is a fixed report: the 12SL measurement lines (heart rate, P waves, QRS duration, QRS axis), a yes or no line for four rhythms (SR, AFIB, STACH, SBRAD) and five PTB-XL superclasses (NORM, MI, STTC, CD, HYP), and the superclasses present in `\boxed{}`. The training set holds 19,591 rows from PTB-XL folds 1 to 8: 19,020 ECG rows of 16,438 records, rendered with ecg-image-kit as clean and photo-style 2016x1568 images, plus 571 abstain rows on blank or non-ECG images. They are mixed with 6,900 replay rows that base Glimmer wrote for its own prompts, 26% of the mix, to keep general ability. The one change to Halo is an opt-in label mask on the answer-route token (`HALO_MASK_TURN_START_ROUTE`, `halo/data/completion_spans.py`): in our pilot, replay rows alone still lost tool use, and the mask kept it. Fold 9 chose the checkpoint; fold 10, which shares no patient with training, is the test set.

## Result

- Metric: the selection score S, the mean of superclass macro balanced accuracy (PTB-XL labels) and rhythm macro balanced accuracy (rate-consistent 12SL labels), read from the answer text; 0 to 1, chance 0.5.
- Conditions: PTB-XL fold 10, the frozen half of `inek3/ecg/splits/fold10-v1.json` (1,000 records), clean 2016x1568 renders; forced answer route, reasoning effort low, temperature 0, `max_tokens` 1536; eval seeds 0, 1 and 2, one run of the eval command per seed; base Glimmer and the adapter served by one vLLM server on one B200; ours minus base by paired patient bootstrap. Training seed 42.

On the 1,000 frozen fold-10 records, S is 0.549 for base Glimmer and 0.865 with the adapter, the mean of seeds 0, 1 and 2. Ours minus base is +31.7 points [+30.0, +33.5] by paired patient bootstrap (seed 0). Over seeds 0 to 2 the gain is +31.5 to +31.7.

## How to reproduce

```bash
# run.command, for the retrain only: one B200 in public.ecr.aws/whitecircle/halo:blackwell-1.3.0 with this checkout
# mounted at /workspace (whitehalo 1.3.0 does this from the checkout root). The image's own Halo has neither Glimmer
# support nor our route mask.
HALO_MASK_TURN_START_ROUTE=76976 python scripts/training/sft.py inek3/ecg/configs/full-la-meas-hub-lora.yaml --seed=42 --data_seed=42
# The retrained adapter is checkpoints/full-la-meas-hub-lora/checkpoint-1640: give that folder to serve.sh below.

# Eval server (vLLM image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, from the repo root):
# base Glimmer as "base", the adapter as "ecg", on port 8000
bash inek3/ecg/serve.sh HUmutI/inek3-ecg-glimmer-lora

# finetune.eval_command: one model, one seed, from the repo root in the same vLLM image. Run it once per seed (0, then 1,
# then 2). Score base first with --model base --out /tmp/inek3-eval/base, then add --base-out /tmp/inek3-eval/base to
# the line below for ours minus base. The headline is the first "S (selection score)" line of each printed block.
VLLM_SERVER_URL=http://<host>:8000/v1 python3 -m inek3.ecg.run_eval --model ecg --seeds 0 \
  --rows hf:HUmutI/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test.jsonl \
  --controls hf:HUmutI/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test-controls.jsonl \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --part frozen --variant clean --answer-route user \
  --reasoning-effort low --max-tokens 1536 --conditions image,blank,text_only --workers 32 --out /tmp/inek3-eval/ecg

# Fresh items from our generator (<seed>: any integer except 0 and 4242). CPU only; it downloads from PyPI, PhysioNet
# and GitHub with no token and needs uv or Python 3.11 or 3.12. Score base first (--model base --out
# /tmp/inek3-fresh-eval/base), then ours with --base-out /tmp/inek3-fresh-eval/base added.
bash inek3/ecg/fresh.sh <seed> 200 /tmp/inek3-fresh --pool fresh --measurement-lines --heart-rate-column HR_Ventr_Global
python3 -m inek3.ecg.run_eval --model ecg --seeds 0 --rows /tmp/inek3-fresh/items.jsonl --part fresh --variant clean \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --answer-route user --reasoning-effort low --max-tokens 1536 \
  --conditions image,blank,text_only --workers 32 --out /tmp/inek3-fresh-eval/ecg
```

Training needs one GPU; we trained on one B200, where the shipped run took 535.7 minutes. One eval seed takes about 10 minutes for ours and 8 for base on one B200, after about 5 minutes of server start. It read the same rows from JSONL files on our volume (`inek3/ecg/configs/full-la-meas-lora.yaml`); the Hub recipe above differs in `dataset`, `images_field` and `output_dir` only, and a two-step run from the Hub gave the full run's first two losses. The eval and the fresh items need no token once our three Hub repos are public: the base model and the PTB-XL, PTB-XL+ and ecg-image-kit files are public already. The eval rows, the base model and those files are pinned by revision or checksum; the adapter and the training set load from their repos' current revision, recorded in `extra` of the manifest.

## What it builds on

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet, CC BY 4.0): the ECG records, their labels and the patient folds.
- [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/) (PhysioNet, CC BY 4.0): the 12SL measurements and statements behind the measurement lines and the rate-consistent rhythm labels.
- [ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit) (BSD-3-Clause) at commit `27b90f56896c9fc78b05a83ca14844ea2637aa0b`: the ECG image renderer.
- Replay prompts from HuggingFaceH4/ultrachat_200k (MIT), EleutherAI/hendrycks_math train (MIT), allenai/RLVR-IFeval (ODC-By), openai/gsm8k train (MIT) and NousResearch/hermes-function-calling-v1 (Apache-2.0). The answers are base Glimmer's own.
- ECG-Image-Database (Reyna et al., CC BY-ND 4.0): printed, scanned and photographed PTB-XL pages, used only to test. We publish scores and record ids, not the images.
- ECGBench (PULSE's PTB-XL test images, no licence stated): used only to test. We publish ids, scores and scripts.
- LUDB 1.0.1 (PhysioNet, ODC-By 1.0): used only to test the adapters of the stage-2 RL side experiment.

## Limits

- General ability, by our own check at the quick tier with 2 seeds: no drop at default reasoning effort. At low effort, tool use (BFCL, -3.6 points [-6.2, -1.1]) and knowledge (-1.9 [-3.4, -0.4]) drop.
- Emergency advice: asked by a person with symptoms now, the adapter says to get emergency care now, with no condition, in 12 of 28 cases; base does so in 28 of 28.
- Robustness, on fold 9: on phone-style renders superclass balanced accuracy falls 3.2 points and heart-rate MAE rises from 0.58 to 5.97 bpm. The 6x2 and 12x1 layouts lose 7.3 and 6.9 points, and low resolution loses 17.1.
- Training images are renders from signals. On real printed pages (ECG-Image-Database), phone photos lose 6.7 points of superclass balanced accuracy against the digital page on 87 fold-9 ECGs and 5.8 points on 93 fold-10 ECGs. The heart rate reads too high on 98% and 96% of them. Scans cost 3 points or less.
- On ECGBench's PTB-XL test images (another renderer) the score ECGBench calls AUC (in fact the mean balanced accuracy of the five superclasses) is 68.5 (base 54.6). The heart rate reads too high on 98% of them, by 21% at the median, a sign that the adapter reads the time scale of our own renders.
- One training run, one seed (42). It reads one 10-second ECG per image and is not a medical device.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @alpozaydin, 2026-12-07
- Rules read and accepted by: @egemertbalcik, 2026-12-08
- Rules read and accepted by: @HUmutI, 2026-12-09
- Rules read and accepted by: @ahmeterdempmk, <!-- date, filled in by Ahmet after he reads the Terms and the README -->
