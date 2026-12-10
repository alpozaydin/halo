# 02 · Signal → image rendering and robustness (ecg-image-kit, Glimmer resolution, photo realism, abstention)

Area: RENDERING. Written 8 Dec 2026 by a research agent.

- Code is in `research/02-rendering/`:
  - `ecg_render.py`: the wrapper and photo pipeline;
  - `abstain_templates.py`;
  - `exp_*.py`: the experiments, with raw outputs in `exp_*.out.json(l)`.
- Previews are in `research/02-rendering/samples/`: small JPEGs plus each item's JSON.
- Full-resolution samples are in `/private/tmp/claude-501/s/393081859589/scratchpad/samples-new/`.
- Everything was run on an Apple M2 (8 cores, 4 of them performance cores) with Python 3.10.18. It used ecg-image-kit **main @ 27b90f5** (2024-07-11) and six PTB-XL 1.0.3 records (00009, 00180, 00240, 00271, 00318, 00892). Each record was checked against the official SHA256SUMS.
- Conventions: "measured" = we ran it; "estimate" = arithmetic; **[inf]** = my inference.

---

## Decisions / recommendations

1. **Render through a Python wrapper over the ecg-image-kit modules, not its CLI.**
   - Use `ecg_render.py`, which is a working prototype. Pin kit commit `27b90f5`.
   - These CLI problems were measured or read in the code:
     - The CLI imports TensorFlow and spaCy at load time even when handwriting is off (`HandwrittenText/generate.py:5`).
     - `-se` seeds only Python `random`. When any per-image probability is strictly between 0 and 1, the same seed gives different images: with `--calibration_pulse 0.5 --random_bw 0.5`, 4 runs gave **3 different images**; the wrapper gave identical hashes. At the defaults (pulse 1, bw 0) the draws are constant, and I did not test that case.
     - The kit's imgaug augment is unseeded: same seed, different hashes.
     - `--augment` without `--store_config` crashes with `TypeError: 'NoneType' object is not subscriptable` (`ImageAugmentation/augment.py:41`).
     - `-t`, `--deterministic_rot` and `--deterministic_crop` have no effect (`gen_ecg_image_from_data.py:191-204`).
   - The wrapper end to end (`make_item`, mild + wrinkles, and hard) gave identical hashes on two runs with the same seed (measured, `exp_v2.out.json`). This is proven on one machine only. `os.listdir` order for the wrinkle textures and matplotlib/OpenCV rasterisation may differ between the Mac and a Modal Linux image **[inf]**. Render the jury's fresh items and our eval set in the same container image, and hash a few to confirm.
   - Section 1 has the full list.
2. **Use the 3x4 layout with a lead-II rhythm strip for every row.**
   - The kit's 6x2 and 12x1 layouts are non-standard: wrong lead pairing and order, no time shift in 6x2, overlapping traces, and labels under the wrong trace in 12x1 (measured; see `samples/kit_layout_*`).
   - `full_mode 'None'` cannot remove the rhythm strip: it silently falls back to lead I (`extract_leads.py:57`, measured).
   - Get layout variety from colour, B&W, grid colour and the photo pipeline instead.
   - The kit's development branch supports 1–3 rhythm leads (commit 3b319fd, not in main). It is optional, and I did not test it.
3. **Crop the empty band, then bake the resize to 1,728 tokens.** Do it with one shared function (`resize_for_glimmer`) for train, eval, the jury's generator and the demo.
   - The kit leaves the top ~35% of a 3x4 sheet blank (`ecg_plot.py:156`).
   - Crop at 1,728 → **1680×784 px, 1,680 tokens, 6.0 px/mm** (estimate from the real `smart_resize`). The full sheet at the same budget gives 4.7 px/mm. Getting 6–7 px/mm from the full sheet costs 3,024–4,032 tokens.
   - Measured effective px/mm at the 1,728 cap (median, n=240 per tier): **clean 5.86, mild 5.08, hard 5.07, unreadable 5.55**. The photo tiers lose resolution to the background margin (canvas 1.15×) and to perspective.
   - So only clean meets the kit's "≥150 DPI" advice (≈ 5.9 px/mm, `documentation/ECG_IMAGE_RESOLUTION.md`). Photos sit at about 130 dpi.
   - That still leaves the 1 mm grid at about 5 px per box, and real phone photos will vary more. If the gate shows photos lag clean, the 2,048 cap (photo median 5.6 px/mm, measured earlier) is the next step.
   - The resulting row (~1.85k tokens) stays inside the decoder's 2,048-token sliding window [inf] and well inside the recipe's `max_length: 4096`.
   - The processor only shrinks images, and Halo refuses `min_pixels`/`max_pixels` for Glimmer. So the size must be baked into the file.
4. **No label leakage.**
   - Keep the following off: header text (`add_print=bernoulli(0)`), QR code, handwriting.
   - The kit always prints "25mm/s" and "10mm/mV" (`ecg_plot.py:486-487`); that is fine.
   - The wrapper renders into a temporary directory, so the kit's copies of the `.hea`/`.dat` files never reach the dataset.
   - Keep the planned text-mask ablation.
5. **Do photo realism with our own seeded OpenCV pipeline (in `ecg_render.py`). Skip the kit's `--augment` and handwriting.**
   - The kit's augment costs **+1.6 s per image** (measured). It also leaves black rotation corners, is unseeded, and covers only rotation, Gaussian noise, crop and colour temperature.
   - Handwriting needs TensorFlow 2.14 plus a scispaCy model hosted on S3, and the README puts it at 6.25 s per image. I did not install it.
   - Kit wrinkles and creases are cheap (+0.2 s, measured) but look heavy (`samples/00892_hr_s5_mild_preview.jpg`). Use them on ≤ 20% of rows.
   - Our pipeline adds perspective/keystone, a desk background, Gaussian blur in paper mm, illumination gradient, shadow, glare, colour cast, low light, moiré, fax binarization, occluders, cut-off framing, sensor noise and JPEG. It costs **0.05–0.6 s per image** (measured).
6. **Severity ladder for training rows: clean 20% / mild 40% / hard 30% / unreadable 10%.**
   - Report eval separately per tier. The headline number is clean + mild.
   - **v1 settings** (measured at a 2,048 cap): hard rows lost ≥ 1 lead in 52% of cases. Blur ranges never crossed the 0.5 mm threshold, so tier alone decided rhythm abstention (unreadable rhythm_ok was exactly 0%).
   - **v2, now in `ecg_render.py`:**
     - hard `occl`/`cutoff` lowered from 0.25 to 0.10;
     - blur ranges straddle the thresholds (hard 0.1–0.65 mm, unreadable 0.35–1.6 mm);
     - glare marks a lead as hidden only where it truly washes out the trace.
   - **v2 measured at 1,728, n=240 per tier:**

     | Tier | rate ok | rhythm ok | diagnosis ok | all unreadable |
     |---|---:|---:|---:|---:|
     | clean | 100% | 100% | 100% | 0% |
     | mild | 100% | 100% | 97.9% | 0% |
     | hard | 99.2% | 76.2% | 63.7% | 0% |
     | unreadable | 65.4% | 10.8% | 3.7% | 31.2% |

   - Under the 20/40/30/10 mix that gives about **3.7% rate / 16.1% rhythm / 21.4% diagnosis abstain targets** (estimate). Rhythm and diagnosis are still above the 10–15% aim.
   - Either sample diagnosis questions less often on hard and unreadable rows, or lower hard `glare`/`fax` further.
7. **Derive abstention labels from tracked geometry, never from the tier name.**
   - The wrapper pushes every plotted sample through the homography, crop, occluders and glare. From that it sets `rate_ok`, `rhythm_ok` and `diagnosis_ok` and a reason ("leads not visible: aVF, V1, V3"; "rhythm strip (lead II) not fully visible").
   - **Rate is still answerable from a fully visible 3x4 row** (four consecutive 2.5 s windows = 10 s) even when the strip is cut off.
   - **Rhythm needs ≥ 6 s of a single lead** (P waves).
   - **Diagnosis needs all 12 leads and blur < 0.5 mm.**
   - These thresholds are [inf]. Calibrate them with a 15-minute human check on about 40 images per tier.
   - The geometry bookkeeping was checked against pixels (measured). Drawing the transformed trace points on two unreadable outputs with cut-off, occluder, perspective and blur puts them exactly on the blurred traces. The leads in the cut-off column read 0% visible, and the points under the occluder are flagged (`samples/overlay_unreadable_s1.jpg`, `_s2.jpg`).
   - Use partial answers, e.g. "cannot give a 12-lead diagnosis… the rhythm strip is readable (AFIB, about 110 bpm)". Templates are in `abstain_templates.py`.
8. **Throughput is not a bottleneck.**
   - Measured: 1.3–1.7 s per image on one M2 core, and **2.0–2.2 images/s on 4–8 processes** with `OMP/VECLIB_MAXIMUM_THREADS=1` and `cv2.setNumThreads(1)`. The first run, without those settings and launched from `~/Desktop`, managed only 0.83/s.
   - 25k images: **~3.2 h locally** (estimate), or **~$0.5–1.0 of Modal CPU plus memory, ~13 min wall time on 100 containers** (estimate; §6).
   - Write **JPEG q≈90 (~0.25–0.7 MB)**, not PNG (2.2 MB, measured). That puts 25k images at ~10 GB rather than 55 GB.
   - **Run it outside `~/Desktop`.** iCloud evicted `ecg_render.py` to "dataless", and parallel imports failed with `OSError: [Errno 11] Resource deadlock avoided` (measured).
9. **Faithfulness was checked twice and both checks pass exactly. Keep one check in the generator.**
   - The kit's `plotted_pixels` regress to **196.850 px/s and 78.74 px/mV**, with residual ≤ 0.006 px (expected at 200 dpi: 196.85 and 78.74).
   - An FFT of the raster grid gives a 1 mm period of 7.875 px (expected 7.874). After the resize to each token cap, it matches within 0.004 px.
   - Add the FFT grid-period assert, < 1% error on the clean render, to the generator.
10. **Keep a single image per row for v1.**
    - Two-image rows are supported in Halo, but only proven on the tiny model on CPU (`tests/cpu/models/test_muse_glimmer_image_rows.py:39-50`). The release run was single-image.
    - If the gate fails, the cheapest plan-B ablation is the sheet plus a **"bottom band" crop**: the lower ~30% of the same photo. That needs no detector. A rhythm-strip crop costs **858 tokens at 7.8 px/mm** (estimate).
11. **Literature agrees that a kit-only domain gap is the main risk.** At the Challenge 2024, a team trained only on ecg-image-kit images fell from **0.58 to about 0.07 macro-F1 on phone photos**. Teams with heavy augmentation or real-image pretraining held 0.61–0.74 (official scores; section 5).
    - **External real-photo test candidate:** PM-ECG-ID (GPL-3.0, 6,000 photos of 100 PTB-XL records). Exclude those records from training.
    - ECG-Image-Database's licence is unverified.

---

## 1. ecg-image-kit in depth (main @ 27b90f5, BSD-3)

### 1.1 What it is
- **Pipeline** (`codes/ecg-image-generator/`): `extract_leads.get_paper_ecg` → `ecg_plot.ecg_plot` (matplotlib) → optional `HandwrittenText` → `CreasesWrinkles` → `ImageAugmentation` → optional QR code (`gen_ecg_image_from_data.py`).
- **Paper:** fixed at 11×8.5 in (`ecg_plot.py:27-28`). The `papersize` argument exists, but the CLI never sets it.
- **Speed and gain are hard-coded at 25 mm/s and 10 mm/mV.** One major box is 0.2 s × 0.5 mV, 5 mm each way (`ecg_plot.py:12-15`). There is no CLI flag to change either.
- **Resolution:** `-r` sets dpi, default 200, giving 2200×1700 px. `--random_resolution` picks uniformly from [50, r] (`gen_ecg_image_from_data.py:107`). Below ~100 dpi the minor grid falls under 4 px/mm, so do not use it.
- **Layouts:**
  - `--num_columns` 4: 3x4, each column shifted 2.5 s.
  - 2 and 1 columns are discussed under failure modes below.
  - `--full_mode`: a single rhythm lead on main. Development branch commit 3b319fd adds several.
- **Grid:**
  - `--standard_grid_color` 1–5 (brown, pink, blue, green, red);
  - `--random_grid_color`;
  - `--random_bw` probability;
  - `--random_grid_present` probability, i.e. no grid.
- **Labels and calibration:**
  - `--remove_lead_names` is `store_false`, so passing the flag removes the names (`gen_ecg_images_from_data_batch.py:51`).
  - `--calibration_pulse` is a probability. The pulse is 1 mV × 0.2 s.
  - The calibration pulse measures 2 major boxes in our render (visual check).
- **Header:** `--print_header` / `--random_print_header` print text from the `.hea` file through `TemplateFiles/generate_template.py`: age, sex and so on. **This must stay off.** QR: `--add_qr_code` encodes the record path. Keep it off too.
- **Outputs with `--store_config 2 --lead_bbox --lead_name_bbox`:**
  - per lead, `lead_bounding_box`, `text_bounding_box`, `start_sample`/`end_sample` and `plotted_pixels` (one (y, x) per sample);
  - grid colours.
  - **No mask PNGs exist on main.** Masks can be drawn from `plotted_pixels`.
  - The JSON is **1.87 MB per image** (measured), so do not keep it in the dataset.
- **Distortions:**
  - `--wrinkles`: crease lines plus wrinkle texture from `CreasesWrinkles/wrinkles-dataset/` (19 JPEGs).
  - `--augment`: `iaa.Affine(rotate)`, `AdditiveGaussianNoise`, `Crop(percent)`, `ChangeColorTemperature` (`augment.py:51-56`).
  - `--hw_text`: an RNN handwriting model plus scispaCy words scraped from a URL (`HandwrittenText/generate.py:150-175`).

### 1.2 Measured failure modes and quirks

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| F1 | `--augment` without `--store_config` crashes: `TypeError: 'NoneType' object is not subscriptable` | `augment.py:41`, `exp_kit_checks.out.json` | Always pass `store_config`, or use the wrapper |
| F2 | `-se` is not reproducible. The calibration-pulse, B&W and grid draws use `scipy.stats.bernoulli.rvs()` on unseeded numpy. Same seed, 4 runs: hashes `b8ee…`, `9404…`, `b8ee…`, `5f74…` | `exp_kit_checks.out.json` | The jury's "fresh items" generator must seed numpy (the wrapper does: 2/2 identical) |
| F3 | Kit imgaug augment is not reproducible under the same Python seed (2 different hashes) | same | Do not use it for the jury generator |
| F4 | Dead flags. `-t` is ignored (temperature drawn from 2000–4000 or 10000–20000). `do_crop` is computed and never used. `rotate = args.rotate` but `augment.py` draws `randint(-rot, rot)` anyway, so `--deterministic_rot` does nothing | `gen_ecg_image_from_data.py:191-204` | Document; do not rely on these flags |
| F5 | Rotation leaves **black corners** | `samples/kit_augment_rot10_noise30_thumb.png` | Instant synthetic tell; our pipeline composites onto a background |
| F6 | `full_mode 'None'` on 12-lead input → rhythm strip of **lead I**. 12x1 therefore shows lead I twice | `extract_leads.py:57-58`, `layout_12x1` in json | Use 3x4+II |
| F7 | **6x2 is non-standard.** Rows pair V1/V4, I/aVR, V2/V5, II/aVL, V3/V6, III/aVF (the `leadNames_12` order, `ecg_plot.py:235`), and both columns show seconds 0–5 (no shift) | `layout_6x2` json, `samples/kit_layout_6x2_00009_thumb.png` | Do not train on it |
| F8 | **12x1:** row height 21.6 mV / 15 = 14 mm, so tall QRS overlap the next row. Lead labels sit *under* each trace and read as the next lead's label | `layout_12x1` json (V2 y 719–1025 overlaps aVL 885–994) | Do not train on it |
| F9 | The top ~35% of a 3x4 sheet is empty grid (`row_height = H/(rows+2)`, rows stacked from the bottom) | `ecg_plot.py:156`, `samples/00009…clean` | Crop: about +28% px/mm for the same tokens |
| F10 | Vertical major grid lines render **dashed**: float-tick overdraw by the minor grid (`np.arange` ticks plus `AutoMinorLocator(5)`) | zoom of the clean render | A synthetic tell [inf]; fade it with blur/JPEG, or later draw our own grid |
| F11 | Lead names are below-left of the trace, in one font. "25mm/s" and "10mm/mV" always appear in the same spot | `ecg_plot.py:256-259, 486-487` | A shortcut to the clean domain, not to labels; acceptable |
| F12 | Wrinkle quilting with a 1×1 block always takes the top-left 250 px patch of one of 19 textures and upscales it, giving very strong blotches | `creases.py:122-146, 255` | Use on ≤ 20% of rows |
| F13 | Handwriting: TF 2.14 + spaCy 3.2.6 + an S3-hosted scispaCy model, a live HTTP scrape per image, 6.25 s per image (README) | `generate.py:5,150,163` | Skip. Its random medical words would also be label-independent noise, possibly confusing ("myocardial infarction" written on a NORM ECG) [inf] |
| F14 | The CLI `chdir`s to its own folder and reads `Fonts/`, `config.yaml` and the wrinkle textures relatively | `gen_ecg_images_from_data_batch.py:113` | The wrapper sets cwd inside a context manager. Parallelise with processes, not threads |
| F15 | The kit plots signals as-is with no clipping: high-voltage LVH crosses rows | `samples/kit_layout_3x4+II_lvh_00271_thumb.png` | This is realistic; keep it |
| F16 | numpy is pinned to 1.26.4, imgaug to 0.4.0 (old), and Python must be ≥ 3.9 and < 3.11 (README) | `requirements.txt` | The wrapper only needs numpy, scipy, matplotlib, wfdb, Pillow, opencv, pyyaml, imgaug (for the creases import). A pip install without TF/spaCy took 44 s (measured) |

### 1.3 Timing (measured, warm, mean of 5, M2 single process)

| Setting | s/image |
|---|---:|
| Plot, 200 dpi, store_config 2 (boxes + pixels) | 1.04 |
| Plot, 200 dpi, store_config 0 | 1.05 (no saving) |
| Plot, 100 dpi | 0.87 |
| Plot, 300 dpi | 1.35 |
| Plot + wrinkles/creases | 1.37 (wrinkles alone 0.2; first call 0.7) |
| Plot + kit augment (rot 10, noise 30) | 2.89 (augment alone 1.6) |
| Handwriting | not run; README says 6.25 |
| **Wrapper end to end, clean / mild / hard / unreadable** | **1.31 / 1.63 / 1.65 / 1.74** |

- The first image per process costs about 1.7 s extra for imports.
- `ANALYSIS-2026-12-07.md` quotes the README's 0.72 s and 2.65 s. Our warm plot is a little slower because it also writes boxes and pixel JSON.

---

## 2. Glimmer vision constraints (verified)

### 2.1 Facts
- **Processor config** (`processor_config.json` on HF, `meta-models/Muse-Glimmer-30B`): `patch_size 14`, `merge_size 2`, `max_image_tokens 4096`, mean/std 0.5, `resample 1`. So **28 px per token**, and at most 4,096 tokens per image. The model card says "Max visual tokens per image 4,096".
- **Resize rule** (`transformers 5.24.1 image_processing_muse_glimmer.py:55-89`, `smart_resize`):
  - The image keeps its aspect ratio.
  - Above the cap, it is shrunk so `h_patches × w_patches ≤ 4096`, picking floor/ceil to best match the aspect.
  - **Below the cap it is never upscaled**; it only rounds to a multiple of 28.
  - The resampling filter is LANCZOS.
- **Halo:**
  - `min_pixels`/`max_pixels` apply only to processors that resize by pixel count, i.e. the Qwen family. **Other processors refuse them** (`agent-docs/training-methods/sft.md:109`).
  - The VLM collator **raises and does not truncate** when image + text > `max_length` (`sft.md:113`).
  - The Glimmer LoRA recipe uses `max_length: 4096` (`examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml:39`).
  - So a full 4,032-token sheet + prompt + answer (>4,096) should make the stock recipe raise **[inf, not run]**. Raise `max_length` if you ever train at 4k.
- **Decoder:**
  - 3 of every 4 layers use a **2,048-token sliding window**; every 4th layer is global NoPE (`agent-docs/models/muse-glimmer.md:9`; `config.json text_config.sliding_window 2048`).
  - Image tokens get the same causal mask (`modeling_muse_glimmer.py:479-489`).
  - [inf] With a 4,032-token image, the answer's local layers only see roughly the lower half of the image. The global layers see all of it. This could partly explain why the base model scored *better* on rhythm at 1,240 tokens than at 4,032 (`plans/TRACK-ECG-PLAN.md` §4).
  - Keep image + prompt ≤ ~2k and put the question after the image.
- **Vision tower:** native positional grid 32×32 patches = 448 px. It uses window attention over 448 px windows plus some full layers (`modeling_muse_glimmer.py:805-850`; `config.json vision_config`). Larger images interpolate positions.

### 2.2 px per mm versus tokens (estimate from the real `smart_resize`; `exp_tokens_grid.out.json`)
At 25 mm/s, 1 mm is 40 ms; at 10 mm/mV, 1 mm is 0.1 mV.

| Input | Token cap | Output px | Tokens | px/mm (= px per 40 ms) | px per 10 ms |
|---|---:|---|---:|---:|---:|
| Full sheet 2200×1700 | 1,240 | 1120×868 | 1,240 | 4.01 | 1.0 |
| Full sheet | 1,728 | 1316×1008 | 1,692 | 4.71 | 1.2 |
| Full sheet | 2,048 | 1428×1092 | 1,989 | 5.11 | 1.3 |
| Full sheet | 4,096 | 2016×1568 | 4,032 | 7.22 | 1.8 |
| **Traces-only crop 2200×~1040** | 1,240 | 1428×672 | 1,224 | 5.11 | 1.3 |
| **Traces-only crop** | **1,728** | **1680×784** | **1,680** | **6.01** | 1.5 |
| Traces-only crop | 2,048 | 1848×868 | 2,046 | 6.61 | 1.65 |
| Traces-only crop | ≥3,072 | 2184×1036 (no upscale) | 2,886 | 7.82 | 1.95 |
| Rhythm strip crop 279×40 mm | any ≥1,024 | 2184×308 | 858 | 7.82 | 1.95 |
| One 3x4 row, 279×45 mm | ≥1,024 | 2212×364 | 1,027 | 7.92 | 2.0 |

How to read this:
- **Heart rate:** an RR interval at 60–150 bpm is 25–10 mm. At 4–6 px/mm the error is ±1 px, i.e. about ±1–2 bpm at 100 bpm. HR is not resolution-limited [inf].
- **QRS width:** 80 vs 120 ms is 2 vs 3 mm, or 12 vs 18 px at 6 px/mm and 8 vs 12 px at 4 px/mm. That is resolvable; P waves (~1–2.5 mm tall) are the fragile part [inf].
- The kit's own note sets the "image sampling rate" at f_s' = D/1.016 Hz, recommending ≥150 dpi ≈ 5.9 px/mm (`documentation/ECG_IMAGE_RESOLUTION.md`).
- **Phone photos lose resolution.** The sheet fills only part of the frame (our canvas is 1.15× the sheet), so the measured effective px/mm at a 2,048 cap had a median of **5.6** (mild) and **5.7** (hard) (`exp_throughput.out.json`, n=240 each).
- Measured raster check (`grid_zoom_cap*.png` in the scratchpad): the 1 mm grid survives LANCZOS down to the 576 cap (2.7 px/mm). The FFT peak stays strong (peak/median ≈ 42–47), and the trace and P waves are visible at 4 px/mm.

### 2.3 Crops and tiling
- **Default:** a single image, cropped to the traces, at a 1,728 cap. The row is ~1,680 + ~150 text tokens ≈ 1.85k, which also matches 04-training's 1,728 budget.
  - **Cost note:** this is 1.3× the plan's 1,400 tokens per row.
  - **Cheap ablation:** the 1,240 crop, which gives 5.1 px/mm, the same as the full sheet at 2,048.
  - **Conflict with `04-training.md`:** it plans a full sheet at 1008×1344 for the same 1,728 budget. The crop changes the geometry the model sees, so the base model must be re-scored on the *cropped* eval images before any gate comparison. Agree on one `resize_for_glimmer` + crop setting before the eval set is frozen.
- **Multi-image** is supported.
  - The template writes one `<|patch|>` per image part, and the processor expands each image on its own (`muse-glimmer.md:37`).
  - A CPU test on the tiny model collates rows with two images of different sizes and matches the stock forward (`tests/cpu/models/test_muse_glimmer_image_rows.py:39-50, 156-176`).
  - **No two-image run on the 30B release is reported.** The release LoRA image run was a toy single-image task (`ANALYSIS-2026-12-07.md` §4).
  - If you use it, sheet (≈1,224 at the 1,240 cap) + rhythm strip (858) ≈ 2.1k tokens. The strip crop comes free for synthetic items, but the demo cannot locate the strip in a user photo without a detector.
  - The **detector-free alternative** is the bottom ~30% of the same photo, resized natively, as image 2 [inf].

---

## 3. Robustness: what the kit covers, what we added, and what is still missing

| Artifact | ecg-image-kit main | Our `photo_augment` | Still missing / notes |
|---|---|---|---|
| In-plane rotation | yes (black corners) | yes, composited on a desk background | — |
| Perspective / keystone | **no** | yes (4-corner homography, tracked) | paper curl and bend (non-flat sheets): **no** (Ahus failed on it, §5) |
| Blur (defocus) | no | Gaussian, sigma in **paper mm** | motion blur kernel: add (Kaggle 4th used it) |
| Sensor noise | Gaussian (scale up to 50/255: heavy) | Gaussian, per tier | ISO/colour noise |
| JPEG | no (PNG) | yes, q 95→10 per tier | double JPEG (WhatsApp forward) [inf] |
| Glare / spotlight | no | Gaussian highlight blob | specular streaks |
| Shadow | no | soft polygon shadow | spline shadows (BHF winner) |
| Uneven illumination | no | linear gradient | vignetting |
| Colour cast / temperature | colour temperature | per-channel gains | — |
| Low light | no | gamma + gain | — |
| Monitor screenshot / photo of a screen | no | sinusoidal moiré | sub-pixel grid, refresh banding, UI chrome |
| Fax / scan look | `--random_bw` (grey colours only) | binarization + salt and pepper | grayscale scan (CeZIS and Inventec weakest there) → add a plain ToGray at p≈0.2 |
| Crop / cut-off | ≤ `-c` percent, uniform | side cut 15–45% (tracked) | — |
| Occlusion (finger, paper) | no | opaque ellipse | textured thumb, pen, sticky note |
| Wrinkles / creases | yes | (reuse kit at ≤ 20%) | — |
| Stains / mould | no | no | Perlin mould and stain (Kaggle 4th), add if time allows |
| Handwriting | yes (slow, TF) | no | label-independent pen strokes are cheap with OpenCV |
| Layout variety | 3x4 / (broken 6x2, 12x1) | — | multi-rhythm-lead (development branch), other vendors' layouts |

### Severity ladder (v2 as implemented in `SEVERITY`, `ecg_render.py`; outcomes measured at the 1,728 cap)

| Tier | Geometry | Blur (sigma, paper mm) | Noise / JPEG | Lighting | Occlusion / cut-off | Measured outcome (n=240, 6 records) |
|---|---|---|---|---|---|---|
| clean | none | 0 | 0 / q95 | none | 0 / 0 | all answerable |
| mild | keystone 4%, rotation ±4° | 0–0.15 | 1–5 / q70–95 | gradient 25%, shadow 25%, glare 15%, cast 32%, moiré 5%, fax 5% | 0 / 0 | rate 100%, rhythm 100%, diagnosis 97.9% (glare) |
| hard | 10%, ±10° | 0.1–0.65 | 4–12 / q35–75 | 25–50% each | 10% / 10% | rate 99.2%, rhythm 76.2%, diagnosis 63.7% |
| unreadable | 15%, ±20° | 0.35–1.6 | 10–25 / q10–35 | up to 70% | 60% / 60% | rate 65.4%, rhythm 10.8%, diagnosis 3.7%, fully unreadable 31.2% |

- **Training mix:** 20/40/30/10. This gives about 3.7% / 16.1% / 21.4% abstain targets for rate / rhythm / diagnosis (estimate). See decision 6 for how to bring rhythm and diagnosis toward 10–15%.
- v1 outcomes, measured at 2,048 before the blur and occlusion change (`exp_throughput.out.json`): mild diagnosis 93.8%; hard rhythm 90.8%, diagnosis 47.5%; unreadable rate 60%, rhythm 0%, diagnosis 0%.
- **Eval:** freeze per-tier sets from fold 10, e.g. 200 items per tier, and report accuracy on answerable items plus abstention precision and recall per tier.

---

## 4. Imperfect and unreadable images with correct abstentions (for the White Circle stage)

1. **Generate** with the hard and unreadable tiers. For targeted cases, force the op:
   - `cutoff('bottom')` for a missing rhythm strip;
   - `occluder` over chosen leads;
   - `blur_mm ≥ 1.2` for "all unreadable".
2. **Measure, don't assume.** `lead_visibility()` maps every plotted sample (every 5th) through the paper→photo homography, any cut-off crop, occluder polygons and glare discs. It returns the visible fraction and visible seconds per lead, plus the effective px/mm from the homography Jacobian. `abstain_labels()` then applies these rules:
   - **all:** effective px/mm < 3, or blur > 1.2 mm → "I can't read this ECG reliably …".
   - **rate:** answerable if the rhythm strip shows ≥ 6 s, or any 3x4 row shows ≥ 7.5 s across its four leads (one row = 10 consecutive seconds).
   - **rhythm:** needs the rate condition, ≥ 6 s of one lead, and blur ≤ 0.5 mm.
   - **diagnosis:** needs all 12 leads ≥ 80% visible and blur ≤ 0.5 mm. Otherwise it names the missing leads.
   - The example wording "cannot determine rhythm: lead II not visible" is only right when **no** continuous ≥ 6 s lead is visible. In 3x4 a missing strip still leaves rate answerable, so the label must follow the measurement.
3. **Answer targets** (`abstain_templates.py`):
   - Give **partial answers**, e.g. diagnosis abstains but rhythm and rate are answered.
   - The wording is about the image, not the patient, and ends in `Answer: cannot determine`. The exact-match scorer and the GRPO accuracy reward can then score abstention:
     - +1 for a correct abstention;
     - −1 for abstaining on an answerable item;
     - −1 for answering an item that cannot be answered [inf].
   - White Circle only sees text, so its policy should judge only the wording: "names a concrete image-quality reason", "no diagnosis asserted after an abstention".
4. **Calibrate the thresholds once.** Two people label about 40 images per tier as readable or not, for rate, rhythm and 12-lead. Adjust `MIN_PXMM`, `MAX_BLUR_MM_*` and `MIN_RATE_SECONDS`, and record the agreement in the data card. It costs about 30 minutes.

---

## 5. Literature: PhysioNet Challenge 2024 and robustness
Gathered by a sub-agent from the primary sources listed. I spot-checked nothing beyond what it reported, so treat the numbers as cited, not re-verified.

- **Challenge 2024 overview** (Reyna et al., CinC 2024, https://moody-challenge.physionet.org/2024/papers/cinc_paper.pdf)
  - The hidden data were real prints of synthetic renders: 1,977 records and 35,595 images.
  - Capture variants: colour and B&W scans; phone photos of clean, stained and deteriorated paper; phone photos of a monitor.
  - Only the scans counted for ranking.
- **Classification macro-F1 per condition** (https://physionetchallenges.org/2024/results/official_scores_classification.tsv):

  | Team | Clean scan | Phone photo, clean | Phone photo, stained | Monitor photo |
  |---|---|---|---|---|
  | AIMED (1st) | 0.833 | 0.644 | 0.636 | 0.636 |
  | Inventec (2nd) | 0.779 | 0.697 | 0.694 | 0.726 |
  | BAPORLab (3rd) | 0.716 | 0.609 | 0.634 | 0.604 |
  | CeZIS (4th) | 0.691 | 0.648 | 0.659 | 0.691 |
  | **ECG_UVA (5th)** | 0.580 | **0.070** | 0.068 | 0.086 |

  ECG_UVA's paper (CinC2024-496) describes kit images with only cropping and resizing. That this caused its photo collapse is the sub-agent's inference **[inf]**, not something the paper tests.
- **What top teams added:**
  - **AIMED** (CinC2024-398): albumentations brightness/contrast, GaussNoise, ShiftScaleRotate, Elastic, GridDistortion, grayscale at 384 px. It also pretrained on ~119k **private real** ECG images, which we cannot use.
  - **Inventec** (CinC2024-224):
    - modified kit layouts: 0–3 rhythm leads, spacing, label placement, grid styles;
    - affine ±15°, perspective 0.25 at p=0.3, colour jitter;
    - weakest on grayscale.
  - **BAPORLab** (CinC2024-227): RGB shift, downscale, noise, crop, rotation, perspective, tiling, and a U-Net that separates waveform from grid and text.
  - **CeZIS** (CinC2024-231): 20 kit images per ECG in 4-, 2- and 1-column layouts, random erasing, and a rotation predictor. Its worst condition was B&W scans.
  - **wavie_ABI** (CinC2024-229): kit parameter tables; it narrowed rotation to N(0, 25°) because large angles caused overfitting.
  - **Ahus** (CinC2024-262): failed on unsupported layouts and on paper that was not flat.
  - (Files at https://www.cinc.org/archives/2024/pdf/.)
- **Kaggle follow-up (2025), 4th place** (https://github.com/uchiyama33/physionet_4th_place, `grid_kp_transforms.py`):
  - affine ±9°, perspective 0.02–0.04, motion/Gaussian/median blur, ColorJitter, ISONoise, JPEG 70–95, ToGray p=0.5, RandomShadow;
  - its own PerlinMoldStain, RandomSpotlight and ThinRandomLines.
- **Mobile versus scan gap** (Gliner et al. 2023, https://pmc.ncbi.nlm.nih.gov/articles/PMC10462630/): AUC 0.94 on scans versus **0.62 on mobile capture**. Domain-adversarial training plus RandomPerspective (0.15, p=0.8) and a dropout change brought it to 0.91.
- **PULSE / ECGInstruct** (https://arxiv.org/abs/2410.19008): kit renders with wrinkles, rotation, yellowed background and noise, about 1:1 distorted to clean. No clean-versus-photo result was found.
- **External real-photo test sets:**
  - **PM-ECG-ID** (https://zenodo.org/records/13617673): GPL-3.0-or-later, 6,000 photos and scans of 100 PTB-XL records, several phones, bends, screen photos. It is ~34 GB, so download only a subset. Exclude its 100 records from training.
  - **ECG-Image-Database** (https://arxiv.org/abs/2409.16612): 35,595 images of real prints with stains, mould, phone photos and monitor photos. **Licence and official access unverified**: the PhysioNet page returned 404, and an unofficial HF mirror claims CC BY 4.0.
  - **Mendeley Khan & Hussain** (CC BY 4.0): its classes do not map onto the PTB-XL superclasses.
- **Kit paper limitations** (https://arxiv.org/abs/2307.01946): realism has not been validated (a Turing test is future work), there is no electrode misplacement or noise modelling, and image DPI is unreliable for photos.

**Gaps the literature shows the kit leaves:**
- grayscale and B&W scans;
- layout variety;
- non-flat paper;
- local lighting (spotlight, shadow);
- stains and mould;
- monitor photos;
- unreadable or abstain data, which nobody provides; our ladder fills it.

---

## 6. Throughput and cost for ~25k images

| | Measured | 25k images (estimate) |
|---|---|---|
| One M2 performance core | 1.3–1.7 s per image (mix ≈ 1.6 s) | 11 h |
| M2, 4 processes, threads pinned to 1 | 2.04 images/s | 3.4 h |
| M2, 8 processes, threads pinned to 1 | 2.21 images/s (efficiency cores add little) | **3.1 h** |
| M2, 4 or 8 processes, *unpinned*, run from `~/Desktop` | 0.83 / 0.88 images/s | 8 h |

- **Modal CPU (estimate):**
  - Assume 1.5–3 s per image per core on a server core [inf]. That is 10–21 core-h, **≈ $0.5–1.0** at $0.047/core-h.
  - Memory is billed separately; I did not check its price. Each process peaks well under 1 GB [inf].
  - 100 single-core containers at ~250 images each take ~13 min of wall time plus image build and cold start.
  - The container image needs the kit tree, its `Fonts/` and `CreasesWrinkles/wrinkles-dataset/`, and the 8 Python dependencies. TensorFlow is not needed.
- **Storage:**
  - PNG output is 2.2 MB per image (measured); 25k images would be 55 GB.
  - JPEG q85–92 is 0.18–0.69 MB (measured), so about **10 GB** for 25k.
  - Halo stores the file's own bytes and never re-compresses (`agent-docs/data/dataset-formats.md:180`). JPEG is therefore what the model will see, both in training and on the HF dataset.
- **Required environment:**
  - `OMP_NUM_THREADS=VECLIB_MAXIMUM_THREADS=OPENBLAS_NUM_THREADS=1`;
  - `cv2.setNumThreads(1)`;
  - run from a non-iCloud path.

---

## 7. Validation that rendering is faithful

1. **Geometry from the kit's own trace coordinates** (measured, `exp_kit_checks.out.json`):
   - For all 13 traces of record 00009 at 200 dpi, a linear fit of plotted x against sample index gives **196.850 px/s**, and y against the WFDB mV value gives **78.74 px/mV**.
   - Both are exactly 200/25.4 × 25 and × 10. The maximum residual is 0.006 px.
   - 3x4 windows: `start_sample` is 0 / 1250 / 2500 / 3750 for the four columns, and the rhythm strip is 0–5000 (10 s).
2. **Raster grid period** (measured, `exp_tokens_grid.out.json`):
   - The FFT of the red-minus-green column profile gives a 5 mm period of 39.374 px and a 1 mm period of 7.875 px (expected 39.370 / 7.874).
   - After the baked LANCZOS resize at every cap from 576 to 4,096, the measured period stays within 0.004 px of the expected value.
3. **Calibration pulse:** 1 mV = two 5 mm boxes on the render (visual).
4. **Photo-geometry bookkeeping** (measured, `exp_v2.py`): `plotted_pixels` pushed through crop, homography, cut-off and resize land on the traces in the output photo, and occluded points are flagged (`samples/overlay_unreadable_s*.jpg`). This is what makes the abstain labels trustworthy.
5. **In the generator:**
   - Assert the FFT grid period on every clean render, within 1%.
   - Store `eff_px_per_mm` and the tier per item.
   - On ~50 eval items, re-derive HR from `plotted_pixels` R-peaks and check it against the PTB-XL+ HR. That catches any sample-index or windowing bug in our code.
6. **Optional:** the kit ships `codes/ecg-image-digitizer` (MATLAB/Python grid-estimation tools) for digitize-back. I did not test it, and it is not needed given 1–5.

---

## 8. Recommended config

**Wrapper (recommended).** Paths are arguments; pin kit commit `27b90f5`.
```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -I research/02-rendering/ecg_render.py \
  --kit <ecg-image-kit>/codes/ecg-image-generator \
  --record <ptbxl>/records500/00000/00009_hr \
  --out <outdir> --seed <int> --severity {clean,mild,hard,unreadable} \
  --max-tokens 1728 --layout 3x4+II --dpi 200 [--grid {red,brown,pink,blue,green,random,bw}] [--wrinkles]
```

**Defaults per item:**
- `layout 3x4+II`, `dpi 200`, calibration pulse on, lead names on, crop on, no header/QR/handwriting;
- grid red 60%, random 25%, bw 15%;
- `--wrinkles` on 15–20%;
- severity drawn 20/40/30/10.

**Seeding:** `seed = int(sha1(f"{ecg_id}:{variant}:{split}"))`, so the jury's fresh items use new variants with no collisions.

**Equivalent kit CLI**, if someone must use it: clean sheets only. It needs TF installed because of the top-level import, and it is not reproducible.
```bash
python gen_ecg_images_from_data_batch.py -i <in> -o <out> -se <seed> -r 200 --num_columns 4 --full_mode II \
  --calibration_pulse 1 --random_grid_present 1 --random_print_header 0 --store_config 2 --lead_bbox --lead_name_bbox
# never: --print_header, --add_qr_code, --hw_text ; avoid: --augment (F1–F5), --random_resolution (<100 dpi)
```

**Row-building sketch** (Halo SFT-VLM format, `dataset-formats.md:175`):
```python
img, info = er.make_item(KIT, rec_base, seed, severity, max_tokens=1728)
path = f"{out}/{uuid}.jpg"; img.save(path, quality=90)            # JPEG, no re-compression in Halo
task = rng.choice(["rhythm", "rate", "diagnosis"])
row = {"prompt": [
  {"role": "user", "content": [{"type": "image", "image": path}, {"type": "text", "text": QUESTION[task]}]},
  {"role": "assistant", "content": target_text(task, info, truth)}],   # abstain_templates.py
  "meta": {"ecg_id": ..., "tier": severity, "eff_px_per_mm": info["eff_px_per_mm"], "ops": info["ops"]}}
```

**What the prototype does not yet do:**
- the motion-blur kernel, the ToGray scan, stains, and textured occluders;
- a fast own-grid renderer to remove the dashed-line tell (F10);
- shuffling op order;
- per-task question sampling by tier (decision 6).

Each is about 10–30 lines.

---

## 9. Open items and unverified points
- **Abstain thresholds** are [inf]. They need the 30-minute human calibration in §4.
- The **decoder sliding-window effect** on image tokens is [inf]. It is cheap to test in the pilot by comparing a 1,240 crop with a 2,046 crop.
- **ECG-Image-Database licence:** not verified. Use PM-ECG-ID (GPL-3.0; check that it is compatible with publishing only *results*, not redistributing it [inf]).
- **Modal per-core speed and memory price:** not measured or checked.
- **Handwriting** was not run. The kit's development branch, which adds multiple rhythm leads, was not tested.
- The literature numbers come from a sub-agent's reading of the cited URLs. I did not re-open those sources.
