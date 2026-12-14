# Submission

## Track

- Track: ft-meta, best-use: modal, white-circle, openrouter. Lead: @alpozaydin.
- Model: meta-models/Muse-Glimmer-30B. Public fork branch: work.
- Write-up: https://inek3-ecg-image-reader.static.hf.space/writeup.html
- Post on X: https://x.com/AlpOzaydin/status/2132366537465921721
- Demo: https://inek3-ecg-image-reader.static.hf.space/glimmer-ecg-demo.mp4
- Trajectories: none (our logs hold personal data and credentials).

## What changed and why

Base Muse Glimmer 30B interprets 12-lead ECG images near chance. In Halo, we trained a rank-64 LoRA adapter (Glimmer-ECG) on rendered PTB-XL folds 1 to 8, abstention examples and replay prompts for measurements, rhythms, diagnosis groups and abstentions, testing on separate fold 10 patients. The one change to Halo is the opt-in route-token mask (`HALO_MASK_TURN_START_ROUTE`, `halo/data/completion_spans.py`), which kept tool use level with base at default effort in our one-seed pilot. Frontier models cost per call and send images to outside services, while ours runs on one GPU a hospital could own.

## Result

On 1,000 fold 10 ECGs, mean diagnosis and rhythm score S (chance 0.5) rose from 0.549 to 0.865 across 3 seeds, and 0.562 to 0.849 on 200 fresh records (draw seed 20261211). Balanced accuracy in points (our seed 0, one run per API model, rhythm on PTB-XL labels) and cost per 1,000 ECGs:

| Model | Diagnosis | Rhythm | Cost |
|---|---:|---:|---:|
| Glimmer-ECG (ours) | 76.8 | 88.9 | about $1.25 |
| GPT-6.2 Astra | 76.0 | 88.7 | $39.12 |
| Gemini 4 Carbon | 75.6 | 85.8 | $8.59 |
| Claude Opus 5.5 | 69.9 | 74.7 | $28.56 |
| Base Glimmer | 54.4 | 55.2 | about $1.02 |

On diagnosis, we matched Astra and Carbon within our ±3-point margin and beat Opus (+7.0 [+5.1, +8.8]).

## Reinforcement learning

We trained a Halo RL agent from base Glimmer to measure raw 12-lead recordings in Python. With task score alone, reported measurements missing from code output rose from 14.4% (base, 90 test patients) to 22.2%. Giving 8% reward to a White Circle judge seeing code output cut this to 5.6%, while task score on the 90 test patients stayed flat (0.239 base, 0.236 with the judge, one seed per arm). On 27 LUDB patients, runs that crashed or ignored the input fell from 7 of 27 for base to 0 of 27. Checkpoint: https://huggingface.co/inek3/inek3-stage2-rl.

## How to reproduce

```bash
# Retrain (one B200, public.ecr.aws/whitecircle/halo:blackwell-1.3.0, this checkout at /workspace). run.command in the container:
# HALO_MASK_TURN_START_ROUTE=76976 python scripts/training/sft.py inek3/ecg/configs/full-la-meas-hub-lora.yaml --seed=42 --data_seed=42
# From the host through whitehalo, pass the mask with --env, or the run trains without it:
whitehalo launch sft inek3/ecg/configs/full-la-meas-hub-lora.yaml -n 1 --env HALO_MASK_TURN_START_ROUTE=76976 -- --seed=42 --data_seed=42
# The adapter lands in checkpoints/full-la-meas-hub-lora/checkpoint-1640.

# Serve "base" and "ecg", port 8000 (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0):
bash inek3/ecg/serve.sh inek3/inek3-ecg-glimmer-lora

# Run base first (--model base --out /tmp/inek3-eval/base), then ecg with --base-out /tmp/inek3-eval/base. Repeat for --seeds 1 and 2.
VLLM_SERVER_URL=http://localhost:8000/v1 python3 -m inek3.ecg.run_eval --model ecg --seeds 0 \
  --rows hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test.jsonl \
  --controls hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test-controls.jsonl \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --part frozen --variant clean --answer-route user \
  --reasoning-effort low --max-tokens 1536 --conditions image,blank,text_only --workers 32 --out /tmp/inek3-eval/ecg

# Fresh records: any integer seed except 0 and 4242.
bash inek3/ecg/fresh.sh <seed> 200 /tmp/inek3-fresh --pool fresh --measurement-lines --heart-rate-column HR_Ventr_Global
python3 -m inek3.ecg.run_eval --model ecg --seeds 0 --rows /tmp/inek3-fresh/items.jsonl --part fresh --variant clean \
  --prevalence inek3/ecg/prevalence-full-la-meas.json --answer-route user --reasoning-effort low --max-tokens 1536 \
  --conditions image,blank,text_only --workers 32 --out /tmp/inek3-fresh-eval/ecg
```

The submitted run took 535.7 minutes on one B200 and read the same rows from local files (`full-la-meas-lora.yaml`). From the Hub, the first step comes about 24 minutes after the launch. With no Hub token and an empty cache, the manifest's commands downloaded the base model, the adapter and 6.6 GB of rows and images from the public Hub and gave S 0.866 [0.854, 0.879] at seed 0.

## What it builds on

[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/) (CC BY 4.0), [ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit) (BSD-3-Clause) and replay prompts (ultrachat_200k, hendrycks_math, RLVR-IFeval, gsm8k, hermes-function-calling-v1). Test only: [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database), [ECGBench](https://huggingface.co/datasets/PULSE-ECG/ECGBench) and [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/).

## Limits

- Research only, not a medical device, no clinical validation. One training run, one seed.
- Myocardial infarction sensitivity is 0.48. Our adapter interprets all 15 other control line tracings as ECGs.
- It learned our renderer: on 93 real smartphone photographs, heart rate is overestimated on 96% and diagnosis balanced accuracy changes by -5.78 points [-10.52, -1.49] against the digital image.
- General checks (two seeds) found no clear drop at default reasoning effort, while tool use at low reasoning effort changes by -3.6 points [-6.2, -1.1].
- In chat, our adapter gave unconditional emergency advice in 12 of 28 cases (base: 28 of 28).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @alpozaydin, 2026-12-07
- Rules read and accepted by: @egemertbalcik, 2026-12-08
- Rules read and accepted by: @HUmutI, 2026-12-09
- Rules read and accepted by: @ahmeterdempmk, 2026-12-13
