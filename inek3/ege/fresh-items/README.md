> Part of `inek3/ege/` (owner: Ege, @egemertbalcik). Written on 8 Dec 2026 by research agents under Ege's direction, supervised by a second agent. Paths in the text such as `research/deep/r2-generator/...` refer to this folder; `team-repos/halo-private` means this repository. Nothing here has run on a GPU unless the text says so.

# r2-generator · Deliverable 1: the jury's fresh-item generator (round 2)

Written 8 Dec 2026, 12:58–13:40 TR, by research agent `r2-generator` for Ege (team inek[3], track `ft-meta`).
- Code: `research/deep/r2-generator/`.
- Running notes: `supervision/agent-notes/r2-generator.md`.

Tags:
- **[V]** = I checked it now in the source named.
- **measured** = I ran it; the command is given.
- **[inf]** = inference.
- **estimate** = arithmetic, not run.
- **[relayed]** = read in another agent's verified notes.

All timings come from an Apple M2 (4P+4E cores) with `venv-eik`: CPython 3.10.18, numpy 1.26.4, matplotlib 3.10.9, scipy 1.15.3, opencv-python 4.6.0.66, imgaug 0.4.0, Pillow 10.3.0. That is **not** Alp's Modal pin set (matplotlib 3.11.2, scipy 1.17.1, headless OpenCV, CPython 3.11). Every image hash below is specific to `venv-eik`.

---

## Readiness

> **Update by t11 after this report (see Addendum at the end):** the Docker runs were done. Linux/amd64 determinism under the py311 lock is confirmed (3 runs, 2 install paths, 1/4/all workers, identical images), and fresh.sh's own install path works in `python:3.11-slim`. Later the same afternoon the py312 lock was also run in `python:3.12-slim` with no uv and no python3.11 (fresh.sh's plain venv path): images byte-identical to the py311 runs, workers 4 and 1. Still untested: the Halo image itself and the uv-downloads-CPython branch. Mac-vs-Linux pixels differ slightly (package versions differ), so jury items must be rendered on Linux.

**Verdict (as written by r2-generator): not ready.**
- Items 1, 3, 4 and 5 are shown working, but only on this Mac, in `venv-eik`, and with `fresh.sh`'s venv/lock-install step bypassed (`INEK3_FRESH_PYTHON=venv-eik`).
- Items 2 (Linux determinism) and 6 (install in the jury's environment) are unverified. No image has been rendered with either lock file's package set.
- The blocker: **the Docker daemon was not running**, and I may not start it.
- A substitute route was also refused. Downloading a standalone CPython 3.11 to build Modal-equivalent venvs on this Mac was denied by the harness permission check, and I did not work around it.
- On this Mac, `fresh.sh` without `INEK3_FRESH_PYTHON` would stop at "no lock for Python 310".

What does work:
- One command (`bash inek3/ecg/fresh.sh <seed> <n> <outdir>`) runs from a copy of Alp's tree with two patch files applied. It fetches pinned public inputs, renders with the real ecg-image-kit through Alp's own `render.py` and writes rows in exactly Alp's training format. It imports his functions, so the format cannot drift.
- It is deterministic across processes, worker counts and job orders on this machine.
- The rows go through Alp's **unchanged** `predict.py` and `evaluate.py` against two stub servers.

Alp's photo variant really was non-deterministic. The patch fixes it and is verified on this machine.

| # | Definition of ready | Status | Evidence |
|---|---|---|---|
| 1 | One command → N fresh items with real kit renders, Alp's prompt/answer format, manifest with labels | **Done on macOS with the install step bypassed** | `bash checkout/inek3/ecg/fresh.sh 4242 8 out/fresh-sh` produced 16 rows / 8 records; identical images to the `python -m inek3.ecg.fresh` run (measured). Rows built by `build_dataset.build_row` + `report.build_question` (imported). Manifest: labels per class, hashes, inputs, timings, environment |
| 2 | Same seed → same items and images on macOS arm64 and linux/amd64 `python:3.11-slim` | **Partly.** Same machine: done. Linux: **not run** | Same seed, 8 vs 3 workers, separate runs: identical `draw_sha256`, `items_portable_sha256` and all image hashes (measured). Record draw identical under CPython 3.9/3.10/3.13/3.14 (measured). Linux comparison script ready: `docker-determinism.sh` |
| 3 | Seconds per item, single and parallel; jury N within known limits | **Done** (M2); Linux node **estimate** | clean 1.25 / 0.54 / 0.41 s/image at 1/4/8 workers; photo 3.75 / 1.55 / 1.17 (measured). 500 records × 2 variants ≈ 21 min wall on 8 M2 cores including downloads (estimate from parts). Whether generation counts toward the 30-min or the 2-h budget is **UNKNOWN** [relayed r2-rules Q1]; I assume the 30 min |
| 4 | Fresh items flow into Alp's predict.py + evaluate.py, proven with a stub | **Done** | 60 fresh rows × 4 conditions through unchanged `predict.py` → `evaluate.py --base-preds` (measured; numbers in §6) |
| 5 | Leakage: no label text in image, overlap check vs training rows, prompt pools vs Alp's builder | **Done, with one redefinition** | No header/ID/QR in Alp's argv (code + visual check). Fresh patients ∩ folds 1–8 = 0 (asserted every run). `--train-rows` overlap report (records, patients, exact/8-gram question, answers). Template pools are **not** disjoint by design: the primary slice must reuse Alp's single prompt (supervisor review 01). Paraphrase slice max 8-gram share 0.36 |
| 6 | Requirements install in the jury's environment; exact pins | **Not verified.** Lock files written; install **never run** (Linux or Mac) | Alp's pins resolve for linux x86_64 cp311 (pip `--dry-run --report`, measured), but imgaug pulls in a second OpenCV. On cp312 (the Halo image is Python 3.12) `scikit-image==0.21.0` has no wheel (measured), hence a separate py312 lock |

---

## Round-1 claim audit

Round-1 sources: `research/03-question-generator.md` (03), `research/02-rendering.md` (02) and `research/01-data.md` (01).

| Round-1 claim (tag then) | Now | Evidence |
|---|---|---|
| 03 D7 / 02 F2: kit `-se` seeds nothing in single-file mode; numpy and imgaug are unseeded (code read [V], effect "not yet measured") | **Confirmed, measured on Alp's path** | Alp's `render.py:69` photo, record 9, seed 7, two runs: `164ad221…` vs `7ae7ba29…`. Mean abs diff 17.9 grey levels; 63% of pixels differ by >10. Clean stays identical (only `random` is used, and it is seeded) |
| 02 F3: kit imgaug augment is not reproducible | **Confirmed, cause found** | `imgaug/random.py` `get_global_rng()` seeds from unseeded `np.random`. AdditiveGaussianNoise in `augment.py:53-60` uses it |
| 02 D1: `os.listdir` order for wrinkle textures may differ Mac vs Linux [inf] | **Confirmed as a mechanism** (Linux not run) | With a reversed listdir and no sort, photo hashes change for 3 of 4 records. With the patch's sort they are unchanged. The font pick (`gen_ecg_image_from_data.py:121`) never reaches pixels: `font_type` appears only in the `extract_leads.py:19` signature, and clean hashes are unchanged under reversal |
| 02 F1: `--augment` without `--store_config` crashes | Not re-run; **moot** | Alp passes `--store_config 1` (`render.py:67`) |
| 03 §4.3: kit render 0.72 s plain, 2.65 s augmented (team, ANALYSIS) | **Corrected for Alp's path** | Including resize and JPEG: 1.25 s clean, 3.75 s photo (`--wrinkles --augment`), single worker (measured) |
| 03 §4.3: 500 images ≈ 21 CPU-min; 1–2 min on 16–32 cores (estimate) | **Confirmed for 500 mixed images**; the team's format doubles it | 500 images at a mean of 2.5 s ≈ 21 CPU-min (measured 1.25 clean / 3.75 photo). Alp's eval renders both variants per record, so 500 records = 1,000 images ≈ 42 CPU-min. 8 M2 workers: 1.58 s/record → ~13 min. 16–32 cores: estimate only |
| 03 §4.3: waveforms 500 records ≈ 60 MB (estimate) | **Confirmed** | 60 records = 7.7 MB → ~64 MB per 500 (measured) |
| 03 §4.3: whole generation 5–10 min on ≥16 cores (estimate) | **Still open** | Cold PhysioNet metadata alone took 184 s, and records about 0.23 s per file with 16 threads (measured). See §5 |
| 03 D2: fresh items must reuse fold-10 records | **Confirmed and sharpened** | Clean renders barely change with the seed: record 9 at seeds 7 and 8 is byte-identical; seed 123 vs 8 differs by 0.23 grey levels on average. For clean images, "fresh" = a new record or nothing (§2) |
| 03 D3: two disjoint template pools; Alp must import the train pool | **Withdrawn** | Alp's builder writes one fixed prompt (`report.py:34-42`). The primary fresh slice uses it verbatim; a paraphrase pool is only a secondary slice |
| 03 D4 / 01: strict single superclass, masking of 1–49 likelihoods, HR = mean of 12SL and Uni-G | **Conflict (C3)** | Alp counts every diagnostic code at any likelihood (`labels.py:83`) and takes one 12SL column |
| 03 §2.2: fold-9/10 patients never in folds 1–8 | **Confirmed** | 0 of 1,942 fold-9 and 0 of 1,904 fold-10 patients appear in folds 1–8; 0 shared between 9 and 10 (measured) |
| 03 D4: SBRAD follows <60 (122/126) | **Confirmed (fold 10)** | SBRAD with 12SL HR ≥ 60: 2 of 63. STACH with HR ≤ 100: 3 of 82 |
| 03 D4: 503 of 3,333 SR records have HR < 60 (folds 9+10) | **Confirmed (fold 10)** | 261 of 1,673 fold-10 SR (Alp's eligible set) |
| 03 §3: perceptual hashing not implemented; pixel duplicates not expected [inf] | **Corrected** | dHash-256 Hamming: same record re-rendered clean under another seed = 8–17; different records, clean = 21–58. Re-renders are near-duplicates, and a loose threshold also flags different records (§7) |
| 03 §5: 37 tests pass | **Confirmed** | `python3 -I -m unittest discover -s tests` → Ran 37, OK (1 skipped: real-data test) |
| 03 §1: no manifest field for the generator; own keys only under `extra`, quoted strings | **Confirmed** [relayed r2-rules RULES v3 Q1, which re-read `competition/submission.yaml`] | — |
| 03 §1 / 07: vLLM 0.32 refuses the training row's `{"type":"image"}`; needs `image_url` | **Confirmed handled** | `predict.py:_image_part` sends a data URI [V code]; CONTRACT item 9 |
| 03 D9: ask on Discord whether generation is in the 30-min budget | **Still open** | r2-rules: UNKNOWN |
| 02 D3: crop + 1,728-token budget | **Conflict (C4)** | Alp trains at 2016×1568 = 4,032 tokens (`render.py:26`); CONTRACT item 9 |
| 02 D5: our own OpenCV photo pipeline, skip kit `--augment` | **Conflict (C5)** | Alp uses kit `--wrinkles --augment -rot 5` (`render.py:67`) |
| 02 F16: pip install without TF/spaCy in 44 s | Not re-run | Alp's handwriting stub (`render.py:44-55`) makes TF unnecessary [V code] |
| 03 D8: host fold-9/10 WFDB on our HF with SHA list | **Still open, now argued by timing** | PhysioNet: two 502s, 302 redirects (plain `curl -f` writes 0-byte files), 184 s cold metadata (measured) |

---

## Conflicts for Ege

Never resolved here, and nothing in `team-repos/` was edited. For each: round 1 vs Alp, then my recommendation.

| # | Topic | Round 1 / other | Alp's code | Recommendation |
|---|---|---|---|---|
| C1 | Answer format | `Answer: <CODE>` MCQ, 15 types (`03-question-generator.md:193-214, 305`; `ecgqa/templates.py`) | 9 yes/no lines + optional HR + `\boxed{}` (`report.py:34-69`), parsed by `report.py:72` | **Alp's.** It is what gets trained. The fresh generator uses it by import |
| C2 | Prompt wording | Disjoint train/eval template pools (03 D3, lines 37-41) | One fixed prompt (`report.py:34-42`) | **Primary fresh slice = exact training prompt** (`fresh.py --prompt train`, the default). Paraphrase = secondary robustness slice (`--prompt paraphrase`). The jury's text-overlap check *will* find identical question text; the writeup must say this is by design and that freshness is record + patient + render (§7) |
| C3 | Labels | Strict single superclass, 1–49 masked, HR = 12SL/Uni-G consensus, rhythm/HR cross-check (03 D4 lines 42-59; 01) | Any likelihood counts (`labels.py:83`); rhythm = presence of the code; HR = one PTB-XL+ column (`build_dataset.py:46`, `labels.py:50`) | Keep Alp's for training and fresh items (consistency matters more). Report the shaky subsets as slices (§8): 214 fold-10 records with a 1–49 code, 261 "SR: yes" at HR < 60, 196 with no rhythm label |
| C4 | Image size | Crop + 1,728-token cap (02 D3, lines 33-40) | 2016×1568, 4,032 tokens (`render.py:26`) | Alp's; CONTRACT item 9 already standardises on it |
| C5 | Photo realism | Own OpenCV pipeline, no kit augment (02 D5, lines 46-50) | Kit `--wrinkles --augment -rot 5` (`render.py:67`) | Alp's, **with patch 0001**. Round-1 F5 (black corners on rotation) is a known synthetic tell; worth an ablation, not a blocker |
| C6 | Which records are "fresh" | Reuse fold 10, new renders (03 D2) | EVAL-PLAN uses all ~1,900 unprobed fold-10 records for the frozen primary analysis (`EVAL-PLAN.md:20-22,44`) | If the frozen eval takes all of fold 10, fresh clean items are near-copies of frozen ones (§2). **Recommend reserving a fresh pool**: split unprobed fold 10 by patient, about half frozen and half for the jury's draws (`--exclude-ecg-ids frozen.jsonl --exclude-ecg-ids probed.jsonl`). Cost: wider CIs on the frozen eval. Ege/Alp decide |
| C7 | Headline metric | MCQ macro-recall, gate balanced accuracy (`03-question-generator.md:60-72, 386`) | Macro-AUROC from P(yes), paired patient bootstrap (`evaluate.py`; D11) | Alp's |
| C8 | Seeds | — | `build_dataset.py:121` default `--seed 0` for every split | Fresh refuses seed 0 (`TEAM_SEEDS`). Alp should record every build seed so the list can grow |
| C9 | Kit version | Pin 27b90f5 (02 D1) | `ecg_pipeline.py:26`: whatever is in `$ECG_IMAGE_KIT`, no commit pin | Pin and record the commit Alp actually used. Fresh fetches 41 SHA-checked files at 27b90f5. If Alp's copy differs, images differ |
| C10 | OpenCV in the build image | — | `ecg_pipeline.py:39-43` pins `opencv-python-headless==4.6.0.66`, but imgaug 0.4.0 requires `opencv-python` → pip also installs **opencv-python 4.11.0.86** (dry-run report, measured) | Both wheels write `cv2/`, so which version renders is undefined. The GUI wheel probably needs libGL, which debian_slim lacks [inf, not run]. Fix: install a full lock with `--no-deps` (my `requirements-fresh-py311.txt`) |
| C11 | Reproducibility of existing photo renders | — | Any photo image rendered before patch 0001 | Cannot be re-rendered by anyone (measured non-determinism). Publish the rendered training/eval images (HF `Image` column, r2-rules Q4) rather than relying on the recipe re-rendering them. Clean renders are unchanged by the patch (same hashes) |
| C12 | Scoring settings for fresh items | — | `predict.py:129` `--max-tokens 400`; `predict.py:81` falls back to offset 0 when content is empty | Documented fresh-eval command passes `--max-tokens 1536` (CONTRACT item 10). The offset-0 fallback reproduced on my stub: truncated replies got confidently **inverted** P(yes) from draft lines in the reasoning (§6). Alp should return None when content is empty |

---

## Decisions / recommendations

1. **Adopt patch 0001 now, before any more photo renders** (`patches/0001-render-seed-every-rng.patch`, 17 lines in `render.py`). It seeds `random`, numpy and imgaug per job, and sorts `os.listdir` in the worker. Clean outputs do not change.
2. **Adopt patch 0002 as the jury's generator**: `inek3/ecg/fresh.py`, `kit_files.py`, `fresh.sh`, two lock files and `tests/test_fresh.py`. New files only. Both patches `git apply --check` cleanly on halo-private@9b65276f, and Alp's tests plus mine pass (30/30, measured).
3. **Document it as**:
   - `bash inek3/ecg/fresh.sh <seed> <n> <outdir>`, then the same eval command on `<outdir>/items.jsonl`;
   - in SUBMISSION.md, `notes` and `extra.fresh_items_command` (quoted string) [relayed r2-rules: no manifest field].
4. **Primary fresh slice = training prompt; paraphrase = secondary slice.** Never headline the paraphrase slice.
5. **Reserve a fresh record pool in fold 10 (C6)**, and always exclude the 286 records probed on Dec 7 (`exp/ecg-baseline/run1/items.jsonl`; copy that id list into the submission repo).
6. **Jury size: n = 500 records, both variants.** Below n = 300, P(no SBRAD positive) reaches 7e-5 at 300 and 2e-3 at 200; with few positives, `metrics._macro_mean` silently averages fewer classes and the CIs balloon. Seen in n = 60: SBRAD had 0 positives (§6). If time is tight, use n = 300 clean+photo.
7. **Mirror fold-10 WFDB plus metadata on our HF dataset** (CC BY 4.0 allows it with attribution). Keep the PhysioNet fallback. Cold PhysioNet metadata alone cost 184 s.
8. **Give the renderer its own venv; never `pip install` its pins into the Halo image's Python.** The Halo image is Python 3.12 (`pyproject.toml:6`), and numpy 1.26/imgaug 0.4 would clash with it. `fresh.sh` uses `uv venv --python 3.11` (uv is in the Halo image, `Dockerfile:109`) and installs the full lock with `--no-deps`.
9. **Run `docker-determinism.sh` once the daemon is up** (Ege's machine or anyone's). It is the only missing piece of item 2. If pixels drift, isolate clean first: matplotlib/Agg vs imgaug/OpenCV.
10. **Contamination story for the writeup:** fresh = new records (patient-disjoint from folds 1–8, asserted), new render seeds. Question text is identical to training by design; answers come from a closed label set. Our manifest carries record and patient ids and dHash so the jury can check.
11. **External waveforms (G12EC, CODE-test) are a separate external test, not "fresh items of the same kind"** (§2).

---

## 1. How the jury calls it

- **Rules** [relayed, r2-rules RULES v3 Q1/Q2]:
  - fresh items come "from your eval's generator if it has one";
  - the gain must hold on them;
  - no manifest field exists (own keys only under `extra`, as quoted strings);
  - jury nodes have internet (downloads only);
  - pinned `pip install` and vendored code are fine;
  - whether generation time counts in the 30-min or 2-h bucket is UNKNOWN.
- **If the generator fails**, the jury "write[s] them ourselves" [relayed PT step 2]. That is the downside of a fragile generator: items we did not design, possibly in another format our LoRA was never trained on [inf]. Hence pinned inputs, SHA checks, retries and a clear error message for every failure mode.
- **Proposed text** for `extra`:
  `fresh_items_command: "bash inek3/ecg/fresh.sh <seed> <n> <outdir>  # then the eval command with --rows <outdir>/items.jsonl"`.
  The eval command (Alp's or r2-serving's wrapper) must accept a rows path. `predict.py --rows` already does.

## 2. What "fresh" means here

- **Allowed source waveforms:**
  - PTB-XL fold 10 only (`--split test`, the default).
  - Never folds 1–8 (training).
  - Fold 9 (`--split val`) exists only for dry runs: the team tunes on it (gate D7, thresholds; `EVAL-PLAN.md:42`).
- **Patient freshness:** PTB-XL's folds are patient-disjoint. Measured: 0 fold-10 patients in folds 1–8. `fresh.py` re-asserts it on every draw.
- **Record freshness:** only the draw provides it. Fold 10 has 2,158 eligible records (with a superclass). If the frozen eval consumes them all, the jury's draw repeats frozen records.
- **Render freshness is weak for clean images.** In Alp's clean path the only seeded draw that reaches pixels is the trace grey level (`ecg_plot.py:189`):
  - record 9 is byte-identical at seeds 7 and 8;
  - seeds 8 vs 123 differ by 0.23 grey levels on average, with 0.9% of pixels off by more than 10 (measured).
  - Photo renders get new noise, crop, colour temperature, rotation and wrinkle draws, so they are fresh images.
- **Recommendation: a reserved pool (C6).** Implement it with `--exclude-ecg-ids` (repeatable). The manifest records the excluded count.
- **External waveforms for patient- and hospital-fresh items:**
  - **Licences:** G12EC is CC BY 4.0 ([V] physionet.org/content/challenge-2021/1.0.3, "Creative Commons Attribution 4.0"). CODE-test is CC BY 4.0 ([V] Zenodo API record 3765780: `cc-by-4.0`). Both can be rendered with the kit and republished with attribution.
  - **Why they are not "the same kind":** their label semantics differ. G12EC needs a SNOMED→superclass crosswalk (EVAL-PLAN §2). CODE-test has only six labels and cannot establish NORM. Their sampling and lead conventions differ too (CODE-test 400 Hz [relayed EVAL-PLAN]).
  - **Contamination:** they are not in our training. They may be in Glimmer's pretraining, like PTB-XL, a limitation EVAL-PLAN already states.
  - **Use:** as the planned external test, reported separately, not as the jury's fresh items [inf].

## 3. The generator (patch 0002)

```bash
# from the repo root, after git apply patches/0001-*.patch patches/0002-*.patch
bash inek3/ecg/fresh.sh 4242 500 /tmp/ecg-fresh \
    --exclude-ecg-ids <copy of inek3-halo exp/ecg-baseline/run1/items.jsonl>   # the 286 probed ids; + frozen eval rows if C6
python -m inek3.ecg.predict  --rows /tmp/ecg-fresh/items.jsonl --out /tmp/ecg-fresh/preds.jsonl \
    --base-url $VLLM_SERVER_URL --model ecg-lora --max-tokens 1536 --conditions image
python -m inek3.ecg.evaluate --rows /tmp/ecg-fresh/items.jsonl --preds /tmp/ecg-fresh/preds.jsonl \
    --base-preds /tmp/ecg-fresh/preds-base.jsonl --variant clean --out /tmp/ecg-fresh/report-clean.json   # and --variant photo
```

**Revision after supervisor review 05** (S1, N1). `patches/0002` was regenerated; its SHA-256 is now `13d6b7f3…`. Patch 0001 is unchanged (`aed03cdb…`).

- **S1, local inputs are never written:** `--ptbxl` now treats the folder as read-only. `ptbxl_database.csv` and `scp_statements.csv` are SHA-256-checked against the pins, `SHA256SUMS.txt` is not required, and nothing is fetched into the folder.
- The 12SL table comes from the new `--heart-rates <path>` (checked, never copied; like `build_dataset.py:116`) or is fetched into `--cache/ptb-xl-plus/`, never into the PTB-XL tree.
- **N1, faster portable hash:** the hash now replaces only each row's own image path instead of scanning every row for every path (O(N²) before). The value is unchanged: `1741927a…` for seed 4242, n=8 (measured).
- **Re-tests** (measured, all passing):
  - **Unit tests:** 32 tests OK, including two new read-only tests on a chmod 0500/0400 copy of Alp's layout, where `ptb-xl-plus/` sits next to `ptb-xl-1.0.3/`. Wrong or missing metadata is refused.
  - **End to end, read-only tree:** the run used a `chmod -R a-w` tree in Alp's layout holding the 8 drawn records, with `--heart-rates` pointing at its sibling `ptb-xl-plus/` and an empty `--cache`.
    - The tree listing was unchanged and the cache stayed empty.
    - Images were identical to the first run.
    - The portable hash (`e833…`) equals a cache-mode run with the same flags.
  - **End to end, cache mode:** a run without the heart-rate line still gives `1741927a…`.

**What `fresh.py` does:**
1. Fetches PTB-XL 1.0.3 `SHA256SUMS.txt`, `ptbxl_database.csv` and `scp_statements.csv` into `--cache`, with pinned SHA-256 values that match PhysioNet's list. With `--ptbxl`, it only verifies the two CSVs, read-only.
2. With `--heart-rate-column`, also gets PTB-XL+ `12sl_features.csv` (pinned): from `--heart-rates`, or fetched into `--cache/ptb-xl-plus/`.
3. Draws records with Alp's `select_records` (`build_dataset.py:35-50`; `random.Random(seed).sample`).
4. Asserts there is no patient overlap with folds 1–8.
5. Fetches only the drawn `.hea`/`.dat` files: 16 threads, 6 retries, redirects followed, each file checked against `SHA256SUMS.txt`.
6. Fetches the 41 kit files the renderer reads, at commit `27b90f5` (`kit_files.py`, SHA-256 each, 13 MB), or verifies a local `--kit` against the same list.
7. Builds jobs with Alp's `build_jobs` (render seed = `seed·10⁶ + ecg_id`) and renders through `render.render_all`. It refuses photo renders if `render.py` lacks the patch.
8. Writes rows with Alp's `build_row`, then `images.sha256` and `manifest.json`.

**The manifest carries:**
- seed, split, folds, record and patient counts, variants;
- prompt variant and the training prompt's SHA-256;
- label counts per class;
- `draw_sha256`, the record/variant/seed list;
- `items_portable_sha256`: rows with absolute image paths replaced by their path relative to `--out`. It covers records, seeds, labels and text but not pixels, so it compares across folders and machines;
- `images_sha256_list_sha256`: pixel identity, kept separate on purpose;
- the overlap report;
- dHash per image;
- input hashes, kit commit and patch flag;
- Python, platform and package versions;
- timings.

**Defaults mirror the pilot's eval build:**
- `--variants clean,photo` and `--size full`, as the pilot val build in `ecg_pipeline.py:7`;
- no heart-rate line unless `--heart-rate-column HR_Ventr_Global` is given. Use it only if training used it, since the prompt text changes.

`fresh.sh` makes or reuses a venv under `<outdir>/.cache` (`uv venv --python 3.11`, else `python3.11`, else `python3`), installs the matching lock with `--no-deps`, sets single-thread BLAS env vars and runs the module. `INEK3_FRESH_PYTHON` skips the venv; `INEK3_FRESH_CACHE` moves the cache.

**Option runs** (measured, warm cache):
- `--kit <full checkout>`: kit SHA-checked; the same images as the fetched kit.
- `--exclude-ecg-ids <inek3-halo exp/ecg-baseline/run1/items.jsonl>`: 286 ids excluded; drawn ∩ probed = 0.
- `--heart-rate-column HR_Ventr_Global`: every question carries the heart-rate line; every reference answer parses complete with HR = round(row HR).
- `--photo-share 0.5`: 10 clean + 20 photo of 30 records; label counts are per unique record.

**Never run:** the venv/lock-install branch of `fresh.sh`.

## 4. Determinism (item 2)

### 4.1 Alp's render.py seeding test (requested by supervisor review 01)

Command: `experiments/alp_render_test.py <out> <workers> <variant> <ids> <seed>` imports `inek3.ecg.render` read-only. Runs used `venv-eik`, kit 27b90f5, records 9, 180, 240, 271, 318, 892 (fold 10), seed 7.

| Setup | Photo | Clean |
|---|---|---|
| Original, record 9, two fresh processes | `164ad221…` ≠ `7ae7ba29…` | `14dea5b5…` = `14dea5b5…` |
| Original, 6 records, 1 worker vs 3 workers reversed order | all 6 differ | all 6 equal |
| Patched (0001), record 9 twice | `63ba8f47…` = `63ba8f47…` | `14dea5b5…` (= original) |
| Patched, 6 records, 1 vs 3 workers reversed | all 6 equal | all 6 equal |
| Seed fix only (no sort), listdir reversed vs normal | 3 of 4 differ | 4 equal |
| Patched, listdir reversed vs normal | 4 equal | 4 equal |
| Patched, OMP/VECLIB/OPENBLAS env unset vs =1 | equal | equal |
| Patched, 24 records, 1 vs 8 workers | all equal | all equal |

**Causes** (kit 27b90f5, code read [V]):
- `run_single_file` seeds only if `args` has an attribute `st`, which argparse never sets (`gen_ecg_image_from_data.py:101-103`). Alp seeds `random` himself.
- imgaug's global RNG is created from unseeded numpy (`imgaug/random.py` `get_global_rng`) and drives `AdditiveGaussianNoise` (`augment.py:53-60`).
- Two picks use `random.choice(os.listdir(...))`, whose order depends on the filesystem: the wrinkle texture (`creases.py:255`) and the font (`gen_ecg_image_from_data.py:121`, unused for pixels).
- `scipy.stats.bernoulli(p).rvs()` draws on global numpy, but p is 0 or 1 at Alp's settings, so the output is constant.

### 4.2 Cross-platform

**Not run** (no Docker daemon; standalone CPython download refused). What is known:
- The record draw is pure-Python Mersenne Twister and gives the same id lists under CPython 3.9.6, 3.10.8, 3.13.5 and 3.14.7 (measured, `experiments/draw_check.py`).
- `draw_sha256` and `items_portable_sha256` cover the text, labels and seeds, not pixels (image paths are replaced by relative paths), so they should match on any platform [inf]. `images_sha256_list_sha256` and `images.sha256` carry the pixels and may drift. The script can therefore tell text drift from pixel drift.
- Plausible drift sources [inf]:
  - matplotlib version (3.10.9 here vs 3.11.2 pinned) and Agg antialiasing;
  - OpenCV build (4.6 headless vs 4.11 GUI, C10) in imgaug's affine/colour ops;
  - libjpeg-turbo build inside each Pillow wheel;
  - numpy SIMD paths in the noise add.
- The order of these drift sources follows from the code paths; it is not measured.
- `docker-determinism.sh` renders the same 8 records on the Mac and in `--platform linux/amd64 python:3.11-slim` with the py311 lock, compares the three manifest hashes, and prints the pixel diff for any differing image.
- Why it matters: (a) the jury reproducing a stated fresh set; (b) the top-5 retrain if the recipe re-renders data (C11). It does not matter for the jury's own fresh seed, which they never compare to ours.

## 5. Time (item 3)

Measured on M2 with the patched renderer and 24 fold-10 records. Wall time includes worker start and kit import.

| Workers | clean s/image | photo s/image |
|---|---:|---:|
| 1 | 1.25 | 3.75 |
| 4 | 0.54 | 1.55 |
| 8 | 0.41 | 1.17 |

Whole command, measured:
- **cold, n=8:** 215 s, of which PhysioNet metadata 184 s, records 2.9 s, kit 9.0 s, render 18.4 s.
- **warm, n=60 clean:** 54 s (120 record files in 27.7 s, render 24.9 s).
- **warm, n=30, `--photo-share 0.5 --heart-rate-column HR_Ventr_Global --exclude-ecg-ids <286 probed>`:** 49 s (records 7.5 s, render 38.4 s).
- **The heart-rate table is a big download:** with `--heart-rate-column`, `12sl_features.csv` (93 MB) must come from PhysioNet. Throughput measured today: 0.41 MB/s on a 5 MB range request, and about 0.08 MB/s implied by the 184 s metadata fetch (15 MB). That puts it at **≈ 4–19 min** (estimate), which would blow the 30-min budget at the slow end. Another reason for the HF mirror.
- JPEGs are 1.46 MB (clean) and 1.28 MB (photo) on average, so 1,000 images ≈ 1.4 GB of output.

**Jury budget** (estimate from the parts): n = 500, both variants, 8 M2-class cores:
- venv and lock install 1–3 min (not measured);
- metadata about 3 min cold, plus 4–19 min if the heart-rate line is on;
- records about 4 min;
- render about 13 min;
- **≈ 21 min without the heart-rate line**, which fits 30 min on ≥ 8 cores.

On a 32-vCPU x86 node the render should drop to roughly 4–6 min [estimate; vCPUs are hyperthreads]. On 1–2 cores it does not fit: use n = 300 or clean only. An HF mirror (Decision 7) removes most of the download time and the PhysioNet 502 risk.

The 2-h eval budget covers the vLLM reads, not the generation [relayed DFAQ]. 1,000 rows at about 4.2k prompt tokens is r2-serving's area.

## 6. Scoring proof (item 4)

Command: `experiments/score_e2e.sh`, then `python -m inek3.ecg.evaluate … --base-preds …`. Alp's `predict.py` and `evaluate.py` were not modified.

**Setup:**
- 60 fresh clean rows, seed 777. Stubs:
  - "tuned" = `fresh/stub_oracle.py`:
    - knows the labels through the image SHA-256;
    - skill 0.6;
    - CONTRACT-shaped replies: a `to=self` reasoning segment, logprobs over every token, top_logprobs on yes/no;
    - every 10th reply truncated (empty content);
    - every 7th reply without logprobs;
    - `--require-no-system`.
  - "base" = r2-serving's `stub_server.py` (glimmer-base).
- 4 conditions, `--max-tokens 1536`.

**Results:**

| Condition | complete | superclass macro-AUROC [95% CI] | rhythm macro-AUROC | Δ superclass vs base |
|---|---:|---|---:|---:|
| image | 0.917 | 0.836 [0.767, 0.897] | 0.929 | +0.277 |
| text_only | 0.883 | 0.575 | 0.441 | +0.075 |
| blank | 0.900 | 0.585 | 0.456 | +0.085 |
| shuffled | 0.900 | 0.557 | 0.561 | +0.037 |

**What the run shows:**
- Rows, conditions, logprob parsing, the patient bootstrap and the paired comparison all work on fresh items. Controls fall toward chance.
- No system message reached the stub (it answers 400 if one does; CONTRACT item 15).
- **SBRAD had 0 positives** at n = 60. Its AUROC is NaN and the rhythm macro averaged 3 classes silently (`metrics.py` `_macro_mean`).
- **Truncated replies:**
  - `predict.py:81` anchors at offset 0 when content is empty, so it read the decoy draft lines in the reasoning;
  - the result was P(yes) such as SR 0.01, AFIB 0.98 and STACH 0.99, confidently inverted;
  - this is CONTRACT delta 7 reproduced;
  - the fix belongs in `predict.py` (Alp): return None when content is empty.
- Paraphrase slice (n = 30) also parses and scores (`experiments/results/eval-para.json`).

## 7. Leakage and red team (item 5)

- **Text in the image:** Alp's argv never passes `-ph`, `--add_qr_code` or `--hw_text`; `random_print_header` defaults to 0 (`gen_ecg_image_from_data.py:31,35,58`) [V]. A visual check of a fresh photo render (record 943) shows only lead names, "25mm/s" and "10mm/mV". File names are `<ecg_id>.jpg` on disk but never appear in the image or the question.
- **Overlap vs training rows** (`--train-rows`, demo against another fresh draw as stand-in): it reports shared ecg_ids, shared patients, identical questions, max 8-gram share and identical answers.
  - Primary slice: every question is identical to training (by design), answers repeat (closed label set), and records and patients must be 0. The check caught the one shared record in the demo.
  - Paraphrase slice: max 8-gram share 0.36, all of it from the statement list.
  - **What the jury's check will flag** [inf from their wording "exact and near-duplicate overlap", relayed r2-rules Q1]: identical question text on every row. The writeup must pre-empt this. Image near-duplicates would only arise if fresh records overlapped training records, which the fold split rules out.
- **Image near-duplicates** (dHash 16×16, `experiments/redteam.py`, measured):

  | Pair | Hamming distance (min / median / max) |
  |---|---|
  | clean, different records | 21 / 38 / 58 |
  | photo, different records | 18 / 122 / 143 |
  | same record, clean vs photo | 77 / 113 / 123 |
  | same record, clean, seed 8 vs 123 | 8 and 17 |

  The grid dominates clean images, so perceptual hashing cannot separate "same record" from "different record" with any safe margin. Ids are the real guard, and the manifest lists them.
- **Text-only answerability:** the question is one constant string. A model without the image can only output a constant, so per-statement AUROC is 0.5 by construction. The stub's text_only/blank rows sit near chance (0.44–0.59); the deviations come from injected truncation and missing logprobs. There are no option letters, so position bias does not apply.
- **Class balance:** the draw is unstratified, so prevalence matches fold 10 (SR 1,673, NORM 963, MI 550, STTC 521, CD 496, HYP 262, AFIB 144, STACH 82, SBRAD 63 of 2,158). Hypergeometric P(no positive) and expected count (`experiments/redteam.py`):

  | n | SBRAD | STACH | AFIB |
  |---|---|---|---|
  | 100 | 4.8e-2 (exp. 2.9) | 1.9e-2 (exp. 3.8) | — |
  | 200 | 2.0e-3 (5.8) | 2.9e-4 (7.6) | — |
  | 300 | 6.9e-5 (8.8) | 3.6e-6 (11.4) | — |
  | 500 | 4.6e-8 (14.6) | 2.5e-10 (19.0) | 7e-18 (33.4) |

- **Near-duplicates across seeds:** different seeds draw overlapping records (two draws of 60 and 8 shared 1 record). Clean renders of a shared record are near-identical.
- **Missing PTB-XL+ features:** 12SL `HR_Ventr_Global` is present for all 21,799 records. `build_dataset.py:46` drops **0** records in every split (measured, `experiments/hr_drop.py`).
- **AFIB heart rate:** 12SL and Uni-G differ by more than 5 bpm on 15 of 1,514 AFIB records (more than 10 bpm on 6), against 67 of 16,748 SR. It is the ventricular rate, so it is well defined in AF. Not a blocker.

## 8. Domain correctness

**Superclasses** come from PTB-XL `scp_statements.csv` `diagnostic_class` (`labels.py:44-47`) [V code]:
- NORM normal ECG;
- MI myocardial infarction (includes old infarcts);
- STTC ST/T change;
- CD conduction disturbance;
- HYP hypertrophy.

**Rate thresholds:**
- PTB-XL's SBRAD and STACH follow the traditional <60 and >100. Measured fold 10: SBRAD with HR ≥ 60 = 2/63; STACH with HR ≤ 100 = 3/82.
- The 2018 ACC/AHA/HRS bradycardia guideline uses "sinus rate <50 bpm" [relayed, round-1 03 §2.1].
- AF criteria per the 2023 ACC/AHA/ACCP/HRS guideline [relayed, round-1].
- **HR source:** PTB-XL+ `feature_description.csv` maps unified id `HR_Ventr_Global` to 12SL `VentRate` and Uni-G `GM_Ventricular_Rate` [V]. The 12SL column header in `12sl_features.csv` is `HR_Ventr_Global` (column 156) [V]. EVAL-PLAN's unchecked item is now checked: `--heart-rate-column HR_Ventr_Global`. `HR__Global` in 12SL is derived from it (`$ HR_Ventr_Global`) and gives identical counts.

**Clinically shaky labels under Alp's rules** (fold-10 eligible, measured):

| Subset | n | Why it is shaky |
|---|---:|---|
| No rhythm statement at all | 196 | 76 SARRH, 14 SVARR, 3 SVTAC, 2 AFLT, 1 PACE, 1 TRIGU. They train "SR: no / AFIB: no / STACH: no / SBRAD: no". For sinus arrhythmia, "SR: no" is clinically wrong. **The shakiest label** |
| "SR: yes" with 12SL HR < 60 | 261 | PTB-XL codes SR without SBRAD; a reader applying <60 would say SBRAD. 7 more have HR > 100 |
| NORM together with another superclass | 51 | Any-likelihood rule (C3) |
| Any diagnostic code at likelihood 1–49 counted present | 214 | Round 1 masked these (C3) |
| Pacemaker records | 2 | — |
| Noise-flagged records | 513 | Kept by Alp, dropped by round 1. Report as a slice |

Rhythm label errors in PTB-XL are documented (Doggart & Kennedy, CinC 2022) [relayed via round-1 03 §6]. **Recommendation:** keep the labels (consistency with training) and report these subsets as slices.

## 9. Dependencies (item 6)

- **Alp's `build_image` pins** (`ecg_pipeline.py:39-43`) resolve for cp311 manylinux x86_64. pip `--dry-run --report` returned 38 packages (measured; `experiments/results/pins-report-py311.json`) **including opencv-python 4.11.0.86 from imgaug** (C10). `imutils==0.5.4` is sdist-only (PyPI JSON, measured).
- **The Halo training image is Python 3.12** (`pyproject.toml:6` `requires-python = ">=3.12,<3.13"`, base `nvcr.io/nvidia/pytorch:26.03-py3`, `Dockerfile:6`) [V]. There `scikit-image==0.21.0` has no wheel (measured); 0.22.0 resolves (py312 lock).
- **Lock files** in `fresh/inek3/ecg/`: `requirements-fresh-py311.txt` (exact Alp pins) and `-py312.txt` (scikit-image 0.22.0). Both are full transitive locks without `opencv-python`, installed with `--no-deps`. **Not install-tested on Linux.**
- **The kit itself** is not pip-installable. `fresh.py` fetches 41 files (13 MB) from `raw.githubusercontent.com/alphanumericslab/ecg-image-kit/27b90f5…`, each SHA-256-checked.
  - The kit's `Fonts/` holds Microsoft TTFs; we download them from the kit's repo and never redistribute them.
  - All ten must exist, because `random.choice` over their count shapes the RNG stream.
- **Eval side** (`predict.py`, `evaluate.py`): requests, numpy and Pillow. These already ship in the Halo image [inf].

## 10. Image paths for Halo SFT (supervisor review 01)

`build_dataset.py:55,83` writes absolute `/mnt/halo/ecg/...` paths (resolved).

Halo's VLM path [V code and docs]:
- A string image path goes to `open(path)` (`halo/data/vlm_render.py:213-216`), so relative paths resolve against the process cwd.
- The `image` field also accepts a data URI, bytes or a `datasets.Image` `{bytes, path}` (`agent-docs/data/dataset-formats.md:178`).
- An `images` column / `images_field` pairs with `{"type":"image"}` placeholders (`dataset-formats.md:186-194`).

This agrees with r2-rules Q4, which also found the shipped pattern `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml:14-15` [relayed]. **Recommendation:** the public dataset carries images as a `datasets.Image` column with bytes embedded, and the recipe points `dataset:` at the Hub id. Not test-loaded (needs the Halo image).

Fresh items only need the paths at eval time on the same machine. Absolute paths are fine there; `predict.py` reads them directly.

## 11. Round-1 `ecgqa` vs Alp's `inek3/ecg`: merge path

**Keep from Alp** (everything that defines a row or a score): `report.py`, `labels.py`, `build_dataset.py` select/jobs/rows, `predict.py`, `evaluate.py`, `metrics.py`.

**Keep from round 1:**
- seed-every-RNG and listdir sorting (now patch 0001);
- pinned, hashed inputs;
- the manifest with hashes and the portable item hash;
- record- and patient-level contamination checks;
- a paraphrase pool as a secondary slice;
- the kit commit pin;
- the "fetch only drawn records" idea.

**Drop:**
- MCQ templates and the 15 question types;
- `score.py`, which would score a different task;
- the placeholder renderer and `kit_shim.py`, superseded by Alp's real `render.py` path.

**Merge without touching Alp's files:** patch 0002 adds files only. Patch 0001 is the single edit to an existing file, offered to Alp as a patch.

## 12. Open items

1. **Linux determinism:** run `docker-determinism.sh`. It needs the Docker daemon started by a human, or a Modal CPU job, which needs Ege's go-ahead because it costs money.
2. **Lock install test** on linux/amd64 for py311 and py312 (the same Docker run covers py311). Then decide `uv venv --python 3.11` vs the py312 lock inside the Halo image.
3. **Ege/Alp decisions:** the reserved fresh pool (C6), heart-rate line on/off (must match training), jury n (500 recommended), HF mirror of fold-10 WFDB, and the `predict.py` empty-content fix (C12).
4. **Discord question** (r2-rules owns it): does fresh-item generation count toward the 30-min budget?

## Files

**Patches** (`research/deep/r2-generator/patches/`):
- `0001-render-seed-every-rng.patch`: the `render.py` fix for Alp (SHA-256 `aed03cdb…`).
- `0002-fresh-item-generator.patch`: new files; regenerated after review 05 (SHA-256 `13d6b7f3…`).

Both apply cleanly to halo-private@9b65276f `inek3/`.

**Fresh generator** (`research/deep/r2-generator/fresh/`):
- `inek3/ecg/{fresh.py, kit_files.py, fresh.sh, requirements-fresh-py311.txt, requirements-fresh-py312.txt, tests/test_fresh.py}`: the same content as patch 0002.
- `stub_oracle.py`: the label-aware vLLM-shaped stub.

**Determinism script:** `research/deep/r2-generator/docker-determinism.sh` (not run; see §4.2).

**Experiments** (`research/deep/r2-generator/experiments/`):
- `alp_render_test.py`, `draw_check.py`, `redteam.py`, `hr_drop.py`, `score_e2e.sh`, `run_module.py`;
- `results/`: eval JSONs, manifests and pip resolve reports.

**Scratch** (deletable):
- `scratchpad/r2gen/`: the patched checkout and one 16-image fresh set, 24 MB;
- `scratchpad/dl-r2-ptbxl-rec/`: 60 records, 7.4 MB;
- `scratchpad/dl-r2-fresh-cache/`: metadata, records and kit, 39 MB.

Total new data is about 75 MB.

## Sources

**Team code** (halo-private @9b65276f):
- `inek3/ecg/{render,build_dataset,labels,report,predict,evaluate,metrics}.py`;
- `inek3/modal/ecg_pipeline.py`;
- `pyproject.toml`, `Dockerfile`, `halo/data/vlm_render.py`, `agent-docs/data/dataset-formats.md`.

**Team docs** (inek3-halo): `EVAL-PLAN.md` §0, §2; `exp/ecg-baseline/run1/items.jsonl` (286 probed ids).

**ecg-image-kit** @27b90f56896c9fc78b05a83ca14844ea2637aa0b (github.com/alphanumericslab/ecg-image-kit, BSD-3): `gen_ecg_image_from_data.py`, `extract_leads.py`, `ecg_plot.py`, `CreasesWrinkles/creases.py`, `ImageAugmentation/augment.py`, `helper_functions.py`.

**Libraries:** imgaug 0.4.0 `imgaug/random.py`.

**Data:**
- PTB-XL 1.0.3, physionet.org/content/ptb-xl/1.0.3 (CC BY 4.0), with SHA256SUMS.txt;
- PTB-XL+ 1.0.1 `feature_description.csv`, `12sl_features.csv`, `unig_features.csv`.

**Licences:**
- G12EC / Challenge 2021: physionet.org/content/challenge-2021/1.0.3 (CC BY 4.0) [V];
- CODE-test: zenodo.org/api/records/3765780 (cc-by-4.0) [V].

**Other agents:**
- r2-serving CONTRACT v3 and `contract-v3-deltas.md`;
- r2-rules RULES v3 (Q1, Q2, Q4);
- supervisor reviews 01, 02 and 04.

---

## Addendum by t11 (parent session), 8 Dec 2026: Docker determinism and install runs

Run by the parent session after this report was written. Docker Desktop was started for this and quit afterwards, and the image was removed. Checkout: a detached worktree of our local `halo-private` clone at 9b65276f with patches 0001 and 0002 applied (the earlier 0002, before the `--ptbxl` fix; render path identical). Seed 4242, n = 8 records, variants clean + photo = 16 rows. Logs: `scratchpad/r2-gen-docker/run.log`, `run2.log`.

| Run | Platform / install | Workers | draw | items (portable) | images |
|---|---|---|---|---|---|
| linux | `python:3.11-slim` linux/amd64 (emulated), `pip -r requirements-fresh-py311.txt` | all CPUs | b4b0c4a6… | 1741927a… | 0e4e9494… |
| linuxA | same image, **fresh.sh's own path** (uv 0.9.5 venv + `uv pip install --no-deps` lock) | 4 | b4b0c4a6… | 1741927a… | 0e4e9494… |
| linuxB | same venv as A | 1 | b4b0c4a6… | 1741927a… | 0e4e9494… |
| mac | macOS arm64, venv-eik (Python 3.10, matplotlib 3.10.9, scipy 1.15.3, opencv-python GUI build) | 8 | SAME | SAME | DIFFERENT (16/16) |

**Measured conclusions**
- **Linux is fully deterministic** under the py311 lock: three runs with two install paths and 1, 4 or all workers give byte-identical images (same image-list hash). This is the comparison that matters for jury/Modal nodes. Item 2 of the definition of ready: **met for linux/amd64 + py311 lock**.
- **fresh.sh's own install path works** in `python:3.11-slim`: uv venv + `--no-deps` lock install built `imutils==0.5.4` (sdist) and imports numpy 1.26.4, scipy 1.17.1, matplotlib 3.11.2, shapely, cv2 4.6.0, imgaug together without ABI errors. Item 6: **met for python:3.11-slim**; the Halo image itself and the py312 lock remain **untested**.
- **Mac vs Linux:** the records, labels and prompts are identical (same draw and item hashes). Pixels differ slightly on every image (clean renders: mean |diff| 0.21 grey levels, 0.22% of pixels > 10 levels). This is **not** attributable to OS/arch: the Mac side ran a different Python, matplotlib, scipy and OpenCV build (review 05 S2). Consequence: generate jury items on Linux with the lock, never mix Mac-rendered and Linux-rendered images in one set.
- Time under amd64 emulation on the M2: 8 records × 2 variants in 45 s (1 worker, warm cache) to 138 s (cold cache, all workers).

**Second Docker session (py312, same day):** `python:3.12-slim` (Python 3.12.16, no uv, no python3.11), so fresh.sh created a plain `python3 -m venv` and installed `requirements-fresh-py312.txt` (scikit-image 0.22.0). Runs C (workers 4, cold) and D (workers 1): draw `b4b0c4a6…`, items `1741927a…`, images `0e4e9494…`, all identical to the py311 runs (0 of 16 images differ). Log: `scratchpad/r2-gen-docker312/run.log`. Image removed and Docker quit afterwards. This run used the regenerated patch 0002 (with the `--ptbxl` fix).
