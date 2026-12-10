# Findings on `inek3/ecg/` and `inek3/modal/`: status at `work@524a49a6`

Ege's research agents found these on 8 Dec 2026, first against `9b65276f`. This list was re-checked against `524a49a6` (Alp's "Neon review" commits). Nothing in Alp's folders was edited; fixes are proposals or patch files.

Ranked by impact on the gate and the jury reruns.

| # | Finding | Status at 524a49a6 | Evidence / fix |
|---|---|---|---|
| A1 | Photo renders differ on every run. Measured: the same record rendered twice differed by 17.9 grey levels on average. Cause: `render.py` seeds only `random`; imgaug and numpy stay unseeded; `os.listdir` order for fonts and wrinkle textures is unsorted. | **Open** (`render.py:69`) | `inek3/ege/fresh-items/patches/0001-render-seed-every-rng.patch`. It applies cleanly to 524a49a6, and all 39 `inek3/ecg/tests` pass with both patches. Clean renders are byte-identical before and after. |
| A2 | Rows name absolute image paths (`/mnt/halo/...`). The jury's eval rerun, fresh items and top-5 retrain run on their machines, where those paths do not exist. | **Open by design** (`build_dataset.py:5,55-58`) | Publish images as a `datasets.Image` column `images` and set `images_field: images` (shipped Halo pattern: `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml:14-15`). Use relative paths for eval rows. See `research/jury-rules.md` C3. |
| A3 | `max_tokens` 400 truncated base answers. | **Fixed** (`predict.py:167` default 1536) | — |
| A4 | An empty answer made the reader take statement lines from the reasoning. | **Mostly fixed**: an empty `content` now returns None (`predict.py:106-107`). `max(text.rfind(...), 0)` at `:109` still falls back to offset 0 when content is non-empty but not found. | Anchor on the last `to=user<|message|>` instead (`research/serving-code/glimmer_serving.py`, `answer_start`). |
| A5 | No per-request `seed` in the request body. | **Open** (`predict.py:195-205`) | Send `seed` derived from (run seed, ecg_id, variant, condition) and record it. At temperature 0 it changes little; it makes sampled runs reproducible. |
| A6 | Resume key ignores the model, so a second model written into the same `--out` file is silently skipped. Measured: 7 of 14 rows skipped. | **Open** (`predict.py:182`) | Add the model to the key, or require one output file per model. |
| A7 | No single `eval_command`. | **Open** (`competition/submission.yaml:112` is empty) | One command that takes the model and seed and runs predict + evaluate. Rules: "ONE command that scores a model … base model and yours, 3 seeds". |
| A8 | No training seed in the recipe. | **Open** (`configs/pilot-lora.yaml`) | Add `seed:`. In the manifest, `result.seed` holds the training seed; the 3 eval seeds and temperature go in `result.conditions`. |
| A9 | imgaug pulls the non-headless `opencv-python` next to the pinned headless 4.6.0.66; both write `cv2/`. | **Acknowledged** (`ecg_pipeline.py:50` adds libgl1) | Pin the full lock and install-test. The generator's locks (`fresh-items/fresh/inek3/ecg/requirements-fresh-py31{1,2}.txt`) were install-tested in `python:3.11-slim` and `python:3.12-slim`. |
| A10 | ecg-image-kit commit not pinned. | **Fixed** (`ecg_pipeline.py:36-37`, 27b90f5) | — |
| A11 | General replay rows: Halo drops tool definitions without `tools_field: tools`; `max_length` 4608 truncates long high-effort replay rows. | **Open** (`pilot-lora.yaml:38`) | See `general-eval/README.md` G5/G6. |
| A12 | Labels: 196 fold-10 records with no rhythm label train as "SR: no"; 261 "SR: yes" have 12SL HR < 60. | Not re-checked | Decide on masking or report as a limitation (`fresh-items/README.md`). |
| A13 | Plan B `all-linear` LoRA: vLLM 0.32 ignores `--enable-tower-connector-lora` for Glimmer. | Plan note | Merge before serving (`research/serving.md`, audit #4). |
| A14 | One acknowledgment line per participant in `competition/SUBMISSION.md`. | **Partly done**: @alpozaydin and @egemertbalcik (this branch) | Umut and Ahmet add their own lines. |

## Decisions to take together
1. Reserve fold-10 records for the jury's fresh items, so they are not the frozen eval's records. Also exclude the 6 demo-gallery records: 14170, 318, 14937, 892, 5915, 5826.
2. Heart-rate line on or off in the final adapter.
3. Which Modal workspace pays for the demo.
4. Per-class probability method: inline yes/no read (current) vs a separate per-class question (EVAL-PLAN §3).
