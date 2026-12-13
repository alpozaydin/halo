# Glimmer-ECG code guide

Glimmer-ECG is a rank-64 LoRA adapter on Muse Glimmer 30B that we fine-tuned with Halo to interpret 12-lead ECG images and abstain on unreadable inputs. On 1,000 clean test images from 874 patients outside training (PTB-XL fold 10), it lifts our combined diagnosis and rhythm score S from 0.549 to 0.865, matching GPT-6.2 Astra and Gemini 4 Carbon on diagnosis and beating Claude Opus 5.5 in an exploratory run ([write-up](https://inek3-ecg-image-reader.static.hf.space/writeup.html)).

**Team inek[3]:** Alp Ozaydin, Ege Mert Balcik, Huseyin Umut Isik, Ahmet Erdem Pamuk

**Team lead:** @alpozaydin

**Research demo. Not a medical device.**

## Where each part lives

All of our code lives under `inek3/`, alongside the submission manifest in `competition/submission.yaml`, its summary in `competition/SUBMISSION.md`, and one opt-in change to Halo in `halo/data/completion_spans.py`.

- **Data generation:** `inek3/ecg/` builds and renders the ECG and abstention rows (`build_dataset.py`, `render.py`, `labels.py`, `report.py`, `negatives.py`, `fold10_split.py`) using the patient splits in `inek3/ecg/splits/` (including `fold10-v1.json` and `fold10-excluded.tsv`). Replay rows answered by base Glimmer come from `inek3/ege/general-eval/geneval/replay.py`. `inek3/ecg/export_hf.py` exports both datasets to the Hub, and `inek3/modal/` (led by `inek3/modal/ecg_pipeline.py`) runs the Modal jobs.
- **Training config:** `inek3/ecg/configs/` holds the Halo recipes, including `inek3/ecg/configs/full-la-meas-hub-lora.yaml` (public Hub data) and `inek3/ecg/configs/full-la-meas-lora.yaml` (local files used for the submitted run). Our only change to Halo is the opt-in `HALO_MASK_TURN_START_ROUTE` label mask in `halo/data/completion_spans.py`, which keeps tool use intact on image rows.
- **Evaluation:** `inek3/ecg/run_eval.py`, `evaluate.py`, `metrics.py`, `sweep_readout.py` and `prevalence-full-la-meas.json` score the fixed test set, with row and score audit notes in [inek3/ecg/README.md](ecg/README.md) and tests in `inek3/ecg/tests/`. Fresh-item draws use `inek3/ecg/fresh.sh` and `fresh.py` (earlier experiments live in `inek3/ege/fresh-items/`). External and robustness checks live in `frontier.py`, `frontier_compare.py`, `real_paper.py`, `ecgbench.py`, `ecgbench_score.py` and `robustness_probe.py`. General capability checks live in `inek3/ege/general-eval/`, and study notes live in `inek3/ege/research/`.
- **Serving:** `inek3/ecg/serve.sh` launches vLLM with base Glimmer as `base` and Glimmer-ECG as `ecg` on port 8000, using `inek3/ecg/muse-glimmer-ecg-route.jinja`. Helper scripts for inference and Hub uploads live in `inek3/ecg/predict.py`, `push_adapter.py`, `push_folder.py` and `hub_check.py`.
- **Demos:** `inek3/ege/demo/` holds the static write-up (`writeup.html`), full report (`report.html`) and recorded examples (`index.html`, `demos.html`), along with `backend`, `contract`, `space`, `tools` and `tests`. `inek3/umut/demo/` (`modal_app.py`, `dev_server.py`, `README.md` and `web`) runs the [live demo](https://alpozaydin--ecg-reader.us-east.modal.run).
- **Reinforcement learning side study:** `inek3/cardiolab/` holds a separate reinforcement learning experiment run in network-isolated Modal Sandboxes, covering the environment and reward (`environment.py`, `reward_v4.py`, `physics.py`), `configs`, `launchers`, `eval`, `analysis`, `results`, `demo`, `post` and `tests`.
- **White Circle policy checks:** `inek3/whitecircle/` (`policies.json`, `score_answers.py`, `u0_probe.py`, `u1_rows.py`) applies four chat safety policies across 1,433 nonempty replies. The White Circle judge and held-out audit for the reinforcement learning side study live in `inek3/cardiolab/configs/cardiolab_wc_policies.json`, `inek3/cardiolab/configs/cardiolab-v4-real-whitecircle.yaml`, `inek3/cardiolab/eval/validate_whitecircle_fpr.py` and `inek3/cardiolab/analysis/run_heldout_wc_audit.py`.

## Reproduce the main result

Run all commands below from the root of the `work` branch of this fork.

### Serve the base model and adapter

On one B200 GPU inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, launch vLLM and leave it running:

```bash
bash inek3/ecg/serve.sh inek3/inek3-ecg-glimmer-lora
```

`serve.sh` exposes base Glimmer as `base` and Glimmer-ECG as `ecg` on port 8000 (`VLLM_SERVER_URL` defaults to `http://localhost:8000/v1`).

### Evaluate on the fixed test set

In a second shell, score Glimmer-ECG at seed 0 on the 1,000 fixed PTB-XL fold 10 clean images:

```bash
python3 -m inek3.ecg.run_eval --model ecg --seeds 0 --rows hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test.jsonl --controls hf:inek3/inek3-ecg-eval@f42a2f5b4efd992cb5a6038188ad2b47acd5b8f4:test-controls.jsonl --prevalence inek3/ecg/prevalence-full-la-meas.json --part frozen --variant clean --answer-route user --reasoning-effort low --max-tokens 1536 --conditions image,blank,text_only --workers 32 --out /tmp/inek3-eval/ecg
```

To reproduce the three-seed paired score, run `--model base` first with its own `--out`, then `--model ecg` with `--base-out` pointing to that base directory, across seeds 0, 1 and 2. Use the first `S (selection score)` line, before the secondary prevalence rule. Averaged over seeds 0, 1 and 2, S rises from 0.549 for base Glimmer to 0.865 for Glimmer-ECG. Running these commands with no Hub token and an empty cache downloaded the base model, the adapter and 6.6 GB of rows and images from the public Hub, and evaluation exited cleanly with S 0.866 at seed 0.

### Retrain the adapter

On one B200 GPU inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with this checkout mounted at `/workspace`:

```bash
HALO_MASK_TURN_START_ROUTE=76976 python scripts/training/sft.py inek3/ecg/configs/full-la-meas-hub-lora.yaml --seed=42 --data_seed=42
```

When launching from the host with `whitehalo`, pass `--env HALO_MASK_TURN_START_ROUTE=76976` or the run trains without the route mask (with it enabled, the log prints `[route-mask]` lines). The submitted run took 535.7 minutes (about 9 hours) on one B200 for $66.87. From the Hub, the first step starts about 24 minutes after launch, and the checkpoint lands in `checkpoints/full-la-meas-hub-lora/checkpoint-1640`, which you can pass directly to `serve.sh`.

## Licences and sources

This work builds on PTB-XL 1.0.3 and PTB-XL+ 1.0.1 (CC BY 4.0), ecg-image-kit (BSD-3-Clause) and public replay prompt datasets (MIT, ODC-By and Apache-2.0), with test-only checks on ECG-Image-Database (CC BY-ND 4.0, scores and ids only), ECGBench (no licence stated) and LUDB 1.0.1 (ODC-By 1.0). Every third-party dataset and tool keeps its own licence. See [competition/SUBMISSION.md](../competition/SUBMISSION.md) (and `builds_on` in [competition/submission.yaml](../competition/submission.yaml)) for the full list of sources, pinned revisions and terms.
