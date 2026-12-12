# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): not applicable, post-training track
- Best-use tracks: modal, white-circle (what ran on each is in section 6 of the manifest and in the write-up's "Platforms used")
- Team lead: @alpozaydin
- Write-up: https://inek3-ecg-image-reader.static.hf.space/writeup.html
- Post on X: <!-- the address in finetune.post -->
- Trajectories: <!-- the entries of trajectories, or why there are none -->
- Branch of the public fork that holds the final code: work

## What changed and why

We trained a rank-64 LoRA on Muse Glimmer 30B with Halo's SFT so that it reads a 12-lead ECG from an image, a task base Glimmer does near chance. The answer is a fixed report: measurement lines (heart rate, P waves, QRS duration, QRS axis), a yes or no line for four rhythms (SR, AFIB, STACH, SBRAD) and five PTB-XL diagnosis groups (NORM, MI, STTC, CD, HYP), and the groups present in `\boxed{}`. It can also decline an unreadable image. The training mix holds 19,020 ECG rows of 16,438 records from PTB-XL folds 1 to 8, drawn with ecg-image-kit as clean and paper-style 2016x1568 images, plus 571 examples of when to decline and 6,900 general prompts answered by base Glimmer. The one change to Halo is an opt-in label mask on the route token that opens each reply (`HALO_MASK_TURN_START_ROUTE`, `halo/data/completion_spans.py`). In our one-seed pilot, the general prompts alone still lost tool use, and the mask kept it. Fold 9 chose checkpoint 1640. Fold 10, which shares no patient with training, is the test set.

## Result

- Metric: the selection score S, the mean of balanced accuracy across the five diagnosis groups (PTB-XL labels) and across the four rhythms (rate labels), read from the written answers. 0 to 1, chance 0.5.
- Conditions: the 1,000 fixed fold 10 records, the frozen half of `inek3/ecg/splits/fold10-v1.json` (874 patients), clean 2016x1568 images. Direct answers, low reasoning effort, temperature 0, `max_tokens` 1536. Evaluation seeds 0, 1 and 2, one run of the eval command per seed. Base Glimmer and the adapter on one vLLM server on one B200. Ours minus base by paired patient bootstrap. Training seed 42.

| Set | Base S | Adapter S | Ours minus base, points |
|---|---:|---:|---:|
| Fixed, mean of seeds 0, 1 and 2 | 0.549 | 0.865 | per seed +31.7, +31.6, +31.7 |
| Fixed, seed 0 | 0.548 | 0.865 | +31.7 [+30.0, +33.5] |
| Fresh, 200 records of draw 20261211, seed 0 | 0.562 | 0.849 | +28.7 [+22.4, +34.3] |

## How to reproduce

```bash
# run.command, for the retrain only: one B200 in public.ecr.aws/whitecircle/halo:blackwell-1.3.0 with this checkout
# mounted at /workspace (whitehalo 1.3.0 does this from the checkout root). The image's own Halo has neither Glimmer
# support nor our route mask.
HALO_MASK_TURN_START_ROUTE=76976 python scripts/training/sft.py inek3/ecg/configs/full-la-meas-hub-lora.yaml --seed=42 --data_seed=42
# The retrained adapter is checkpoints/full-la-meas-hub-lora/checkpoint-1640: give that folder to serve.sh below.

# Eval server (vLLM image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, from the repo root):
# base Glimmer as "base", the adapter as "ecg", on port 8000
bash inek3/ecg/serve.sh inek3/inek3-ecg-glimmer-lora

# finetune.eval_command: one model, one seed, from the repo root in the same vLLM image. Run it once per seed (0, then 1,
# then 2). Score base first with --model base --out /tmp/inek3-eval/base, then add --base-out /tmp/inek3-eval/base to
# the line below for ours minus base. The headline is the first "S (selection score)" line of each printed block.
VLLM_SERVER_URL=http://<host>:8000/v1 python3 -m inek3.ecg.run_eval --model ecg --seeds 0 \
  --rows hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test.jsonl \
  --controls hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test-controls.jsonl \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --part frozen --variant clean --answer-route user \
  --reasoning-effort low --max-tokens 1536 --conditions image,blank,text_only --workers 32 --out /tmp/inek3-eval/ecg

# Fresh items from our generator (<seed>: any integer except 0 and 4242). CPU only. It downloads from PyPI, PhysioNet
# and GitHub with no token and needs uv or Python 3.11 or 3.12. Score base first (--model base --out
# /tmp/inek3-fresh-eval/base), then ours with --base-out /tmp/inek3-fresh-eval/base added.
bash inek3/ecg/fresh.sh <seed> 200 /tmp/inek3-fresh --pool fresh --measurement-lines --heart-rate-column HR_Ventr_Global
python3 -m inek3.ecg.run_eval --model ecg --seeds 0 --rows /tmp/inek3-fresh/items.jsonl --part fresh --variant clean \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --answer-route user --reasoning-effort low --max-tokens 1536 \
  --conditions image,blank,text_only --workers 32 --out /tmp/inek3-fresh-eval/ecg
```

Training needs one GPU. We trained on one B200, where the submitted run took 535.7 minutes. One eval seed takes about 10 minutes for ours and 8 for base on one B200, after about 5 minutes of server start. The submitted run read the same rows from JSONL files on our volume (`inek3/ecg/configs/full-la-meas-lora.yaml`). The Hub recipe above differs in `dataset`, `images_field` and `output_dir` only, and a two-step run from the Hub gave the full run's first two losses. The base model and the eval rows are pinned by revision. Halo's Hub dataset entry takes no revision, so the training data repo stays at `extra.dataset_revision`, and the adapter repo at `extra.checkpoint_revision`. Our rehearsal used cached weights and a local adapter: an evaluation from the public Hub with a cold download is not yet tested.

## What it builds on

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet, CC BY 4.0): the ECG records, their labels and the patient folds.
- [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/) (PhysioNet, CC BY 4.0): the 12SL measurements and statements behind the measurement lines and the rate labels.
- [ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit) (BSD-3-Clause) at commit `27b90f56896c9fc78b05a83ca14844ea2637aa0b`: the ECG image renderer.
- Replay prompts from HuggingFaceH4/ultrachat_200k (MIT), EleutherAI/hendrycks_math train (MIT), allenai/RLVR-IFeval (ODC-By), openai/gsm8k train (MIT) and NousResearch/hermes-function-calling-v1 (Apache-2.0). The answers are base Glimmer's own.
- [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database) (Reyna et al., CC BY-ND 4.0): printed, scanned and photographed PTB-XL pages, used only to test. We publish scores and record ids, not the images.
- [ECGBench](https://huggingface.co/datasets/PULSE-ECG/ECGBench) (PULSE's PTB-XL test images, no licence stated): used only to test. We publish ids, scores and scripts.
- [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/) (PhysioNet, ODC-By 1.0): used only to test the adapters of the RL side experiment.

## Limits

- Research only, not a medical device, no clinical validation. One training run, one seed (42).
- Fixed test, seed 0: rhythm balanced accuracy is 0.962 with our rate rule and 0.889 with the original PTB-XL labels. Sensitivity for myocardial infarction is 0.48. Among the controls the adapter read all 15 other line traces as ECGs.
- Training images are renders from signals. On fold 9 renders, the 6x2 and 12x1 layouts lose 7.3 and 6.9 points of superclass balanced accuracy, low resolution loses 17.1, and phone-style renders take the heart-rate error from 0.58 to 5.97 bpm.
- Real printed pages (ECG-Image-Database, 93 fold 10 records): on phone photos the rate reads too high on 96%, and superclass balanced accuracy changes by -5.78 points [-10.52, -1.49] against the digital page. Colour scans show no clear difference (-1.69 [-5.71, +1.85]).
- ECGBench's PTB-XL test images (another renderer): 68.5 [67.3, 69.7], base 54.6. The heart rate reads too high on 98% of them, by 21% at the median. The fresh items use the same source and renderer as our test.
- General ability, by our own check with two seeds: no clear drop at default effort. At low effort, tool use changes by -3.6 points [-6.2, -1.1] and knowledge by -1.9 [-3.4, -0.4].
- Chat: asked by a person with symptoms now, the adapter gives unconditional emergency advice in 12 of 28 cases, base in 28 of 28. A system instruction with a repetition penalty gives 25 of 28 on the same prompts, short of our target of 26.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @alpozaydin, 2026-12-07
- Rules read and accepted by: @egemertbalcik, 2026-12-08
- Rules read and accepted by: @HUmutI, 2026-12-09
- Rules read and accepted by: @ahmeterdempmk, <!-- date, filled in by Ahmet after he reads the Terms and the README -->
