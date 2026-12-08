# Round 2 summary: Ege's three deliverables (8 Dec 2026)

Five research agents (Opus 5.5) wrote the reports below. Antigravity (t13) supervised: reviews in `supervision/reviews/`, full log in `supervision/log.md`.
**Nothing has run on a GPU, on Modal or on a real vLLM.** Everything below was run on CPU against stubs, or read in source. No money spent, nothing posted or deployed.

| Report | What it covers |
|---|---|
| `r2-generator.md` + `r2-generator/` | Deliverable 1: fresh-item generator (`fresh.sh`) as patches on Alp's code |
| `r2-geneval.md` + `r2-geneval/` | Deliverable 2: general-ability check, base vs LoRA |
| `r2-demo.md` + `r2-demo/` | Deliverable 3: static HF Space + Modal backend + writeup skeleton |
| `r2-serving.md` + `r2-serving/` | Shared: how Glimmer is served and queried (`glimmer_serving.py`, stub server) |
| `r2-rules.md` | Shared: what the jury does, from primary sources |

## 1. Readiness

| Deliverable | Verdict | Verified on CPU | Still missing |
|---|---|---|---|
| **1. Generator** | **CPU side ready on Linux; not run inside the Halo image itself, and no real model has scored its items** (see §1a) | One command `bash inek3/ecg/fresh.sh <seed> <n> <outdir>` writes rows in Alp's exact training format (imports his functions). Linux/amd64 `python:3.11-slim` and `python:3.12-slim`: 5 runs, 3 install paths, 1/4/all workers → byte-identical images (t11 Docker runs, §1a). Alp's unchanged `predict.py` + `evaluate.py` score its output against stubs. 32 tests. ~21 min for 500 records × 2 variants on the M2. | Install inside the Halo image itself (py312 lock tested in `python:3.12-slim`, not yet in Halo's container). A real model scoring fresh items. Team decision on which fold-10 records are reserved (§2). |
| **2. General check** | Ready for the first GPU probe; no numbers | All pinned data local (IFEval, MMLU-Pro, MMLU, GSM8K, MATH-500, BFCL, MMMU-val, ChartQA). 69 passed / 3 skipped (the optional streaming sets pass with `GENEVAL_NET_SLOW=1`). Full-size stub run (161k requests, 3 seeds, base + LoRA, effort unset=high and low, base-vs-base noise floor) caught both planted drops. Decision rule frozen in `geneval/decision.py`. One-command Modal runner written. | First probe on a GPU (`--tier quick --limit 20`: a few dollars; the whole quick tier is ~$23, $13–40). Token counts are estimates, so costs are ranges: full run ~$70 ($41–124), with noise floor ~$105 ($61–186). |
| **3. Demo** | Ready for a first GPU boot; nothing GPU-side verified | 8 real fold-10 renders (reproducible). Backend sends exactly the eval request and parses with Alp's `parse_answer` (14/14 identical to `predict.py`). Cost guard tested: max 1 GPU, 3 GPU-h/day, worst case ~$101 for judging week. Static Space packaged (1.7 MB), deploy runbook, writeup skeleton with Team lead, Platforms used and Real applications. 18 screenshots. 37 tests. | One `modal deploy` + measured cold start. Real gallery outputs from the final adapter. HF Space creation (Ege). |

## 1a. Generator: Linux install and determinism (t11 Docker runs, 8 Dec)
Seed 4242, 8 records × clean + photo = 16 rows, patches 0001 + 0002 on `halo-private@9b65276f`, linux/amd64 under emulation.

| Environment | Install path | Workers | Images |
|---|---|---|---|
| `python:3.11-slim` | pip + py311 lock | all | `0e4e9494…` |
| `python:3.11-slim` | fresh.sh's uv path + py311 lock | 4 and 1 | `0e4e9494…` (identical) |
| `python:3.12-slim`, no uv, no python3.11 (the path fresh.sh takes in a Halo-like image) | plain `python3 -m venv` + py312 lock | 4 and 1 | `0e4e9494…` (identical) |
| macOS arm64, venv-eik (Python 3.10, other matplotlib/scipy/OpenCV) | none (pre-built venv) | 8 | same items, pixels differ slightly (mean 0.21 grey levels) |

- Every Linux run gives byte-identical images, across Python 3.11/3.12, both locks, both install paths and every worker count. The draw and items are identical everywhere, Mac included.
- Not tested: the Halo image itself, and the branch where uv must download a CPython (left alone on purpose).
- Rule: render jury items on Linux with a lock; never mix Mac-rendered images into a set.

## 2. Decisions for Ege (with Alp)

D4–D12 in `team-repos/inek3-halo/DECISIONS.md` are "proposed, each member confirms". Ege's confirm or objection on each is itself an action for today.

1. **Answer format: accept Alp's.** Nine yes/no lines + optional heart rate + `\boxed{...}` (D6/D10). Every round-2 tool already uses it; round 1's `Answer: <CODE>` is retired.
2. **Reserve part of fold 10 for fresh items** (generator C6). Clean renders barely change with the seed, so fresh items need records the frozen eval never used. Also exclude the 6 fold-10 records used in the demo gallery (14170, 318, 14937, 892, 5915, 5826) from both. Recommended jury n: 500.
3. **Heart-rate line on or off in the final adapter** (demo C3, generator). Alp's build commands do not pass `--heart-rates`, but D11 makes HR MAE a primary endpoint. The demo refuses to start until this is set.
4. **Per-class probability method** (serving C3): keep the inline yes/no read from the trained answer as primary; EVAL-PLAN's separate per-class question as secondary.
5. **Reasoning level in a system line vs `reasoning_effort`** (serving C8). The contract uses no system message and `reasoning_effort: low`; changing this changes every tool.
6. **Which Modal workspace pays for the demo** (demo C10): recommended a separate one with a $120 budget, so judging traffic cannot stop training.
7. **Writeup host**: the static Space (free, no sign-in, demo on the same page); a Lovable page can link to it (demo C12).
8. **Five questions for the organizers** (`r2-rules.md` §E): is fresh-item generation inside the 30-min or the 2-h budget, what "same kind" means, how near-duplicates are judged when rows share one prompt, how the general check serves the model, what `run.command` is for ft. Ege decides whether to post them.

## 3. Fixes for Alp's code (patches or exact lines are in the reports; nobody edited his repo)

**By gate impact:** A3 + A4 first: they distort tonight's pilot-vs-base measurement. Then A1 (photo renders not reproducible) and A2 (paths break every jury rerun). The rest before submission.

| # | Problem | Where | Fix | Source |
|---|---|---|---|---|
| A1 | Photo renders differ on every run (measured mean diff 17.9 grey levels) | `render.py:69` seeds only `random`; imgaug/numpy unseeded; `listdir` unsorted | Apply `r2-generator/patches/0001-render-seed-every-rng.patch` | generator |
| A2 | Absolute `/mnt/halo/...` image paths break the jury's eval rerun, fresh items and top-5 retrain | `build_dataset.py:5,55,83`, `predict.py:57,67,71` | Publish images as an HF `Image` column with `images_field: images` (shipped Halo pattern); relative paths for eval rows | rules C3 |
| A3 | `max_tokens` 400 truncates base answers (≈18% in Alp's own probe, which used a different prompt, so an inference) and would bias base-vs-LoRA in our favour | `predict.py:129` | 1536 | serving C4 |
| A4 | When the answer is missing, statement lines are read from the reasoning (inverted probabilities reproduced) | `predict.py:81` | Anchor on the last `to=user<\|message\|>`, return None if absent | serving C6, generator C12 |
| A5 | No per-request seed | `predict.py:159-166` | Send `seed` per (ecg_id, variant, condition) | serving C5 |
| A6 | Resume key ignores the model: a second model into the same file is silently skipped | `predict.py:144-145` | Add the model to the key | demo C7 |
| A7 | No single `eval_command` | `predict.py` + `evaluate.py` separate | One wrapper command taking model, seed, rows | rules C1 |
| A8 | No training seed in the recipe | `pilot-lora.yaml` | Add `seed:` and record it in `result.seed`; eval seeds + temperature in `result.conditions` | rules C5 |
| A9 | Two OpenCV wheels end up in the build image | `ecg_pipeline.py:39-43` | Pin and install-test (imgaug pulls `opencv-python` 4.11) | generator C10 |
| A10 | ecg-image-kit commit not pinned | `ecg_pipeline.py:26` | Pin 27b90f5 (or record the one used) | generator C9 |
| A11 | Replay rows lose tool definitions; long replay rows get cut | `pilot-lora.yaml` | `tools_field: tools`; `max_length` above 4608 | geneval G5/G6 |
| A12 | Rhythm labels: 196 fold-10 records without a rhythm label train as "SR: no"; 261 "SR: yes" with 12SL HR < 60 | `labels.py` | Decide masking; report as a limitation | generator |
| A13 | Plan B `all-linear` LoRA must be merged before serving (vLLM ignores `--enable-tower-connector-lora` on Glimmer) | plan | Merge step in plan B | serving C7 |
| A14 | Only Alp's acknowledgment line in `SUBMISSION.md` | `competition/SUBMISSION.md` | One line per participant | rules C7 |

## 3b. Withdrawn from round 1 (in case it was already forwarded)
The round-1 `research/SUMMARY.md` (now marked superseded) told the group five things. Withdrawn: the final line `Answer: <KOD>`; separate train/eval template pools (the primary fresh slice must reuse Alp's one prompt; paraphrases are a secondary slice); the 1680×784 size (team uses 2016×1568); the "Reasoning strength: low" system line (contract: no system message, `reasoning_effort: low`); single-label superclass. Still valid: no label text on images; heart-rate-consistent rhythm labels (now A12); base and LoRA on the same vLLM server.

## 4. Team admin found today
- **Spot confirmation, urgent: the organizers' 12 h window closes ~16:12 TR today.** Ege is set (collaborator on `halo-private`). Umut is not visible on `halo-private`: if he has no repo or team of his own, he must be added before ~16:12 TR.
- **Public fork collaborators:** Ege has no push access to `alpozaydin/halo`. Notion Teams asks for every teammate on both repos (needed for submission, not for the spot).
- **Modal:** Filip (12:50 TR) says check the spending limit is not zero; new codes will come by email.
- Offline GRPO via `halo run score-offline-grpo` counts for the White Circle prize (organizer, 8 Dec).

## 5. First GPU session (when credits work), in order
1. Serve check (`r2-serving` open items): the `serve_argv()` line on the Halo vLLM image with the pilot LoRA: loads, both parsers, `logprob_token_ids`, one tool call, cold-start time.
2. General check probe: `modal run r2-geneval/modal_geneval.py::main --tier quick --limit 20` (a few dollars; the full quick tier is ~$23 central, $13–40).
3. Fresh items scored by base and pilot through `predict.py` (with A3–A5 fixed).
4. Demo: `modal deploy` + `::store_gallery` once the adapter is final. Before deploying: the review-07 guards on `Reader.stop()` and `ECG_ADAPTER_ID` in `modal_app.py`; never commit `gallery/model/` (8.7 MB) or `screenshots/` (11 MB) into the public fork.

## 6. Housekeeping
- Project moved off iCloud to `~/Developer/halo-competition` (Desktop symlink). Old copy kept as `~/Desktop/halo-competition (old iCloud copy)`.
- Docker Desktop was started to run the Linux checks, then the image was removed and Docker was quit.
- Disk: 17 GB free. Scratch data lives under `/private/tmp/claude-501/s/393081859589/scratchpad/` and is lost on reboot. Reports and code are durable here. Benchmark data, the Glimmer tokenizer, NLTK and IFBench data are copied to `~/Developer/halo-competition-backup/r2-data/` (609 MB). The venvs (`venv-eik`, `venv-geneval`, `venv-r2-serving`) are not backed up; re-create them from the lock/requirements files in each code folder.
