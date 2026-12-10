# r4-abstain (agent A): abstention on blank, non-ECG and unreadable inputs, and photo robustness

First cut, 9 Dec ~04:14 TR, revised after review ~04:21 TR. Rebased onto G → L → S after review 24, ~04:38 TR (see "Rebase" below). Code, outputs and scripts: `round4/abstain/`. Running log: `supervision/agent-notes/r4-abstain.md`.

## Answer in 10 lines

1. Base Glimmer does not hallucinate on a white page. It reasons "The image is blank white. No ECG visible" and answers all `no`, `0 bpm`, `\boxed{}`. Pilot, R and M make a false read on 100% of blank and no-image inputs (one distinct answer each). So fine-tuning **removed** an honest base behaviour, and the abstain rows put it back.
2. **Target:** one line, `Unreadable: <cause>`, then `\boxed{}`. No statement lines and no heart rate. There are five fixed cause sentences. I reject A0.6's nine `no` lines. "Unreadable" tokenizes as `Unread`+`able` (id 167994), so the first answer token is a free abstention score against `SR` or `Heart`. That also holds with A0.2 (heart rate first).
3. **Share:** 5% of ECG rows in a 2,000-row pilot (100 rows) and 3% in the full run (~510 of 17,000). The mix is blank 15%, grid-only 20%, documents 10%, charts 10%, scenes 10%, destroyed ECG renders 25% and no-image 10%.
4. **Where the images come from:** all are drawn at build time with Pillow and numpy from a seed (`negatives.py`). There is nothing to download or license. Destroyed renders reuse the split's own ECG images. Every negative goes through the ECG rows' resize and JPEG path, at the same size.
5. **Margin rule:** refuse only on inputs that are unambiguous. Blur ≥ 2.5 mm, ≤ 0.5 px/mm, or ≥ 80% covered, which is at least 2× past the round-1 limits. Rotated and half-cut ECGs are neither trained nor gated, only reported. Borderline real photos are gated as must-read.
6. **No-image rows:** prompt-only rows in the same JSONL. Each carries a short `reasoning_content`, because the route mask skips rows with no image token (`completion_spans.py:445-446`) and this is the pattern blamed for R's tool drop.
7. **Eval:** a 225-row control set (`build_dataset --controls`). Each row is its own request, which bypasses `SHARED_CONDITIONS`. Each answer is scored as abstain, false read or silent. On real ECGs, `false_abstain_rate` is read on all 1,000 fold-9 rows. Every 1% of false abstention costs ~0.004 Jaccard (measured), and HR MAE hides it, so report HR coverage.
8. **Patches:** two, so the untested kit path cannot hold up the merge. **Use the rebased pair** (`abstain-core-on-gls.patch`, `phone-render-on-gls-core.patch`; see "Rebase"). The dbe1ceff-only pair below is kept for reference.
   - `abstain/abstain-core-dbe1ceff.patch`: 7 files, +904/−16.
   - `abstain/phone-render-on-core.patch`: `render.py` seeding plus the `phone` variant, +42/−4.
   - Both apply cleanly to dbe1ceff. The new tests pass (8/8 core, 9/9 with phone) and the team's 28 tests pass.
   - The patched `evaluate.py` gives the same headline numbers as `summary.txt` on base/R/M.
   - **Gate 1's abstention clause** ("≥ 90% on blank inputs") is failed by R, M and, by construction, Umut's running arm A, since none has abstain rows. Only a run trained today with these rows can pass it.
9. **Photo robustness:** real phone photos are much harder than kit renders. At PhysioNet 2024 the winner fell from 0.833 to 0.644 macro-F1, and one team fell from 0.580 to 0.070. I added a seeded `phone` variant and seeded the kit's unseeded RNGs. A $2 eval of R on phone renders decides whether the full run needs it.
10. **Queue:** E1 controls baseline (~$4) → E2 abstain rows riding on the next training run (+~$1–2) → E3 render reproducibility (CPU) → E4 phone-photo probe (~$2) → E5 demo uncertainty display ($0).

## Experiments, ranked

### E1. Controls baseline on base (3 seeds) and R, before any retraining
- **Hypothesis.**
  - Base is mostly *silent* (all no, 0 bpm) on blank and grid negatives. It is unknown on scenes, documents and destroyed ECGs.
  - R false-reads almost everything.
  - This fixes the "before" column for the writeup. It also proves the patched predict/evaluate on GPU before Gate 1 needs them.
- **Exact change.** Merge the patch, then:
  ```bash
  modal run inek3/modal/ecg_pipeline.py::build --name pilot --split val --extra "--limit 500 --variants clean,photo --controls $HR"
  # one call per base seed (predict resumes into <out_dir>/<model>.jsonl, so seeds need separate out dirs)
  modal run --detach inek3/modal/ecg_pipeline.py::predict --rows /mnt/halo/ecg/pilot/val-controls.jsonl --out-dir /mnt/halo/preds/controls-s0 --model base --extra "--conditions image"
  # ... controls-s1, controls-s2; then R once:
  modal run --detach inek3/modal/ecg_pipeline.py::predict --rows /mnt/halo/ecg/pilot/val-controls.jsonl --out-dir /mnt/halo/preds/controls-s0 --model tuned-R --model-path /mnt/halo/merged/ecg-pilot-replay-lora --extra "--conditions image"
  python -m inek3.ecg.evaluate --controls --rows val-controls.jsonl --preds base.jsonl --out controls-base-s0.json
  ```
  - The build reuses the fold-9 renders already on the volume, so no kit rendering is needed for the ECG-derived controls.
- **Cost.** Estimated from the R/M eval card, which put two 20-min B200 predict runs plus merges at ~$5.
  - 225 requests per pass, plus ~6 min of server boot.
  - About $1 per pass, ~$4 for 3 base passes and 1 R pass. Wall time about 40 min.
- **Adopt / kill.** This is a measurement, not a recipe change.
  - It fails if any control row has no prediction.
  - Distinct requests are enforced at build time: `build_control_rows` raises if two control images are byte-identical. An answer count would misfire, because a correct abstainer gives ~5 distinct answers.
  - If base explicitly refuses or stays silent on ≥ 90% of negatives, the writeup claims parity plus an explicit refusal, not "base hallucinates".
- **Interactions.** It uses the same server as any other eval pass, so it can join recipe agent G's discriminating run as one more `;` pass.

### E2. Abstain rows in the next training run (Gate-1 retry or full run)
- **Hypothesis.**
  - A few percent of refusal rows restore base's blank behaviour, make it explicit, and cost no ECG accuracy.
  - Base already recognises a blank page, so the knowledge exists and the rows only re-route it.
- **Exact change.** `build_dataset.py` flags from the patch.
  - Abstain rows carry exactly the ECG rows' keys (`ROW_KEYS`; the kind rides in `variant`). They are spread evenly through the file, not appended.
  - Reason: Halo loads JSONL through `datasets`' JSON loader (`halo/data/sources/loading.py:94`), which fixes the columns on the first block of a large file. A key that only the later rows had could break the full build's load and not the pilot's.
  - The flags:
  - Pilot-scale rerun: `--limit 2000 --photo-share 0.5 --abstain-share 0.05 $HR`, which gives 100 abstain rows.
  - Full run: `--abstain-share 0.03`, which gives ~510 rows.
  - Add `--abstain-reasoning` only if the recipe's ECG targets carry an analysis turn (Alp's option 2). Image refusals must look like the ECG rows of the same run, or "reasoning present" would come to predict "refuse".
  - No-image rows always carry the short analysis.
  - Leave `--phone-share` at 0 unless E4 adopts it. Training negatives are then never desk-photographed and use only red/pink grids, so neither cue can mean "refuse".
- **Cost.**
  - Training: +100 rows × ~4.3k tokens ≈ +5% of ECG tokens, about +$0.7 on a ~$15 pilot rerun. +3% on the full run, about +$1.6 of $53.
  - Eval: the control pass, ~$1.
- **Adopt** if all of these hold:
  - Explicit abstention ≥ 0.90 and false read ≤ 0.05 on the 115 gated negatives (`expect=abstain`: blank, grid, document, chart, scene, destroyed).
    - These are drawn exactly as training draws them: red/pink grids, and desk photos only when `--phone-share` is on.
    - Other colours, desk photos, off sizes, EEG-like traces and no-image rows are `abstain_heldout` (40 rows), and are reported only.
  - False abstention ≤ 1% on clean and ≤ 2% on photo, across the 1,000 fold-9 image rows.
  - False abstention ≤ 10% on the 55 borderline, off-size and recoloured ECGs.
  - Fold-9 Jaccard within 0.01 of the same recipe's last run.
  - That is Gate 1's "≥ 90% abstention", defined on varied inputs rather than one white page.
- **Kill** (change, not abandon):
  - If photo false abstention is > 3%, or borderline is > 20%: halve the share and drop the `hidden` and `lowres` destroy modes.
  - If abstention is < 0.70 at pilot scale: double the share. Pilot-scale nulls may not transfer, since 100 rows is ~6 optimizer steps' worth.
- **Interactions.**
  - Recipe (G): `--abstain-reasoning` follows option 2.
  - Under arm M the mask covers image refusals, because they hold image tokens. It does not cover no-image rows, which is why they get the analysis turn.
  - Rare classes (L): none directly. The rows carry no labels.
  - Scale (S): +3% image rows, about +2–3% wall time on the full run.

### E3. Make the photo renders reproducible (CPU)
- **Hypothesis.** The `photo` variant is not byte-reproducible today, so neither are `fresh.sh` items or a dataset rebuild that uses it.
  - `render.py` seeds only Python's `random`.
  - The kit's wrinkle quilting and bernoulli draws use numpy's global RNG.
  - `--augment` uses imgaug.
  - Round 1 measured two different hashes for the same seed (`research/02-rendering/exp_kit_checks.out.json`: `kit_augment_same_python_seed_hashes` differ).
- **Exact change.** The patch's `render.py` adds `np.random.seed(job.seed % 2**32)` and `imgaug.random.seed(...)` in `_render`.
- **Test.** In the build container, render 20 `photo` jobs twice into two folders and compare sha256, with and without the patch.
- **Cost.** About 5 min of CPU on Modal (< $0.2).
- **Adopt** if all 20 hashes match with the patch.
- **Kill / escalate** if they still differ. Then either fresh items use `clean` and `phone` only (both seeded), or the photo variant moves to our own pipeline.
- **Interaction.** TASKS step 0 ("fresh.sh gives byte-identical images") and the jury's fresh items (J5).

### E4. Phone-photo probe of R, no training
- **Hypothesis.**
  - Our `photo` variant is easy: R loses only 0.027 Jaccard against clean.
  - Real phone photos are much harder. PhysioNet 2024 official scores show the winner at 0.833 on colour scans vs 0.644 on clean-paper phone photos. ECG_UVA went 0.580 → 0.070; round 1 says it trained only on kit images, which I did not re-verify.
  - The new `phone` variant (desk, tilt and keystone, uneven light, ≤ 0.25 mm defocus, JPEG 55–90) shows whether R generalises to that look.
- **Exact change.** Render fold 9 as phone, then add one predict pass:
  ```bash
  modal run inek3/modal/ecg_pipeline.py::build --name pilot-phone --split val --extra "--limit 500 --variants phone $HR"
  # then the predict pass for R, and base 1 seed for the gap
  ```
- **Cost.** CPU build ~0.9 s per image extra (measured locally), plus ~$1–2 of predict.
- **Adopt** if R's phone Jaccard is ≥ 0.03 below its photo Jaccard (0.579), or HR MAE rises > 1 bpm. Then put `--photo-share 0.25 --phone-share 0.25` in the full run. That keeps 50% clean, puts desk backgrounds on positives, and allows desk-photographed negatives.
- **Kill** if the drop is ≤ 0.02. Keep the pilot's 50/50 clean/photo mix.
- **Interaction.** It can share E1's server. It changes no recipe knob that other agents set.

### E5. Demo: an uncertainty display trained on nothing
- **Hypothesis.** A cardiologist-facing demo gains more from honest uncertainty than from any new training.
- **Exact change** (demo only):
  - Show the `Unreadable` cause with retake advice: flat, in focus, the whole sheet in frame.
  - Show a "low image quality" banner when `p_abstain_first_token` is between 0.05 and 0.5 and the model still answered.
  - Show per-statement confidence from P(yes). R answers without reasoning, so its P(yes) is not saturated.
  - Add a client-side guard for "no image attached".
  - Add a fixed "preliminary, not a diagnosis" line.
- **Cost.** $0 GPU. About 1 h of demo work.
- **Adopt** if the threshold separates the controls' negatives from the fold-9 ECGs in E1/E2 (first-token score AUROC ≥ 0.95).
- **Interaction.** The usefulness score (20 points) and the writeup.

## Rebase onto G → L → S (review 24)

- **Order** (verified on a clean dbe1ceff copy of `inek3/`, `verify_chain.sh`, output in `out/a3_verify_chain.txt`):
  1. G `recipe/patch/r4-recipe-route-probe.patch`, sha1 `ed0dedcfff03` (the 04:32 version that serves `ECG_ROUTE_TEMPLATE` in `predict()`).
  2. L `rare/r4-rare-patch.diff`, sha1 `cdb3b7fa4510`.
  3. S `scale/measurement-lines-on-rare.patch`, sha1 `53dec1e255a6`.
  4. A `abstain/abstain-core-on-gls.patch` (8 files, +994/−23).
  5. A `abstain/phone-render-on-gls-core.patch` (+48/−4).
  - Zero rejects. L and S leave `.orig` files from fuzz on G; mine apply exactly.
  - If G's patch changes again, rerun `a3_verify_chain.sh`. My only `ecg_pipeline.py` hunk is in `_smoke_check`.
  - A needs S in front: the core patch's `build_dataset.py` hunks sit on S's lines. Without S, use the flags as they are; the S options read through `getattr`, so only the patch context needs S.
- **Tests on the combined tree:**
  - `python3 -m unittest discover -s inek3/ecg/tests -t .` ran **59 tests, OK**, with ResourceWarnings treated as errors.
  - By module: team report 12, evaluate 5, metrics 11; L labels_rate 12, oversample 6; A abstain 13 (12 without the phone patch).
  - G's `t1_patch_cpu.py`, pointed at the combined tree: **36 PASS, 0 FAIL**, the same 36 as on G's own tree. It needs the user-site `jinja2`, so it runs without `-I`. It is our own script, not downloaded data.
  - S ships no unit tests.
- **Mandatory fixes (S1):**
  - **(a)** `build_abstain_row` takes `with_measurements`, and abstain and control rows ask the ECG rows' exact question.
    - Under `--measurement-lines`, both open with "First give the measurements…".
    - Test `test_abstain_rows_ask_the_ecg_rows_question_and_carry_their_columns`.
    - The abstain answer stays `Unreadable: …` with no measurement lines.
  - **(b)** `ROW_KEYS` now carries L's keys in `build_row`'s order: `copy`, `rhythms_ptbxl`, `rhythm_labels`, plus `rhythms_rate` with `--twelve-sl`. Value types match the ECG rows (tested key order and types).
  - **(c)** Every id parse uses L's `_ecg_id(job)`.
    - The abstain share is taken after `--oversample`, of all images trained on.
    - Controls take one job per record.
    - Test: `_r1` copies with `--abstain-share` and `--controls`.
  - **(d)** `predict.py` uses `ANSWER_OPENINGS = ("SR:", "Heart rate:", "Unreadable:")` for G's forced-route warning. G's `_smoke_check` (route mode) accepts `SR:` or `Heart rate:` as the first line.
- **SHOULDs:**
  - **S2:** `render.py` imports `imgaug` once per worker in `_install_generator` (`try/except ImportError`) and seeds that module object on every job. A lazy import inside the kit can no longer leave a worker's first job unseeded. This is still untested against the real kit (E3).
  - **S3:** `test_abstain.py` is a `unittest.TestCase`, so `discover` runs it.
  - **S4**, two interactions to keep in mind:
    - The `no_image` rows are trained with a `to=self` analysis turn. Under G's `--answer-route user`, a no-image control is forced into `to=user`, a route it never trained on. That is acceptable: these 5 rows are `abstain_heldout` (reported, not gated), and free generation is the main mode for them.
    - Mixed image and prompt-only rows in one JSONL depend on `per_device_train_batch_size: 1` (the current config); `vlm_render.py:161` builds `images=` per batch. The 2-step dry run with 2 abstain rows still has to confirm it.
- **NITs:**
  - **N1:** `--controls` refuses a split with fewer than 100 ECG records, with a clear `ValueError`.
  - **N1:** `--controls` also refuses `--oversample` and `--abstain-share`.
  - **N2:** the first-token score counts only alternatives of two or more characters, so a lone `U` does not count.
  - **N3:** `out/contact-sheet.jpg` is regenerated with the final settings. Row 1 and row 2 alternate desk photos off and on.
  - One caveat on N3: a 280-px tile is itself about 1 px/mm, so it cannot show the `lowres` mode. At full size, `lowres` leaves faint QRS blobs and no grid or morphology. The rate might still be guessable from blob spacing on the rhythm strip [hypothesis]. If E2 shows over-abstention on `lowres`-like photos, drop that mode first.
  - Builders now close every image they open.

## Design detail

### What to read and what to refuse

| Input | Trained as | In controls (n) | Gated |
|---|---|---|---|
| Blank or tinted paper, flat grey | refuse, `no_ecg` | 20 | yes |
| ECG grid, no traces (±lead labels) | refuse, `no_traces` (red/pink only in training) | 20 | yes |
| Document page or table | refuse, `no_ecg` | 15 | yes |
| Line or bar chart | refuse, `no_ecg` | 15 | yes |
| Photo-like scene | refuse, `no_ecg` | 15 | yes |
| Our ECG render destroyed: blur 2.5–4 mm, 0.25–0.5 px/mm, contrast 1–2.5% under noise (dark or washed), ≥ 80% covered | refuse, `too_degraded` / `hidden` | 30 | yes |
| No image | refuse, `no_image`, with a short analysis turn | 5 (one distinct request) | reported (held out) |
| EEG-like multichannel traces | **not trained** | 15 | reported (held out) |
| Blank/grid/document at other sizes, including portrait | not trained | 10 | reported (held out) |
| Blank/grid/document photographed on a desk, all grid colours | not trained (unless `--phone-share`) | 10 | reported (held out) |
| Borderline real ECGs: blur 0.2–0.45 mm, 3.5–4.5 px/mm, dim, JPEG q20–40, ≤ 8% edge crop, desk photo | read (normal rows) | 30 | yes (false abstention) |
| ECG at other landscape sizes (1344×1008, 1024×768, 1600×1200, 2016×1568, minus the training size) | read | 15 | yes |
| ECG with blue/green grid | read | 10 | yes |
| Rotated 90°/180° | **neither** | 10 | reported |
| 40–60% of the sheet cut off | **neither** | 5 | reported |
| Other medical images | not in the patch (see open questions) | 0 | — |

- Why rotated ECGs are not refusals: "No 12-lead ECG is visible" is false for an upside-down ECG.
  - Training it as a read is also risky: inverted polarity and reversed time would teach wrong morphology.
  - It stays out of training. The demo can say "rotate the image".
- The contact sheet `abstain/out/contact-sheet.jpg` shows every kind. After looking at it, I tightened the `lowres`, `dark` and `washed` modes; their first settings still showed countable beats.

### Target text: A0.6 vs `Unreadable:`

- The format is `Unreadable: <one of five sentences>` + `\n\boxed{}`. The sentences are in `report.ABSTAIN_REASONS`:
  - no ECG visible;
  - ECG paper with no traces;
  - too blurred/small/dark;
  - mostly cut off or covered;
  - no image attached.
- Why not nine `no` lines:
  1. "SR: no" and "Heart rate: 0 bpm" are claims about a heart (round 3).
  2. With the lines first, the model commits to `SR: no` before it can say it abstains. On ECG rows the first line is `SR: yes` 78% of the time, so the first token carries no abstention signal. `Unread` vs `SR` does.
  3. Over-abstention would then hide as a "no" bias inside the statement metrics, and an abstention rate would never see it.
- **With A0.2** (heart rate first): the abstain line replaces the whole answer, so nothing conflicts. The first-token comparison becomes `Unread` (167994) vs `Heart` (60207).
- The probe (forced `<NAME>:`) is unaffected.

### Eval side

- Code: `evaluate.py`, `predict.py` and `report.py` in the patch.
- **Real ECGs.** An abstention has no statement lines.
  - So it counts as "no" on every statement, with score 0.5 where no probability was read.
  - Its Jaccard is 0, and its HR is missing.
  - `false_abstain_rate` (Wilson CI) is reported per condition.
- **Measured cost of false abstention** on R clean (`out/a2_overabstain_cost.txt`):

  | False abstention | Jaccard | Rhythm AUROC | HR MAE (coverage) |
  |---|---|---|---|
  | 0% | 0.606 | 0.843 | 3.56 (1.00) |
  | 1% | 0.602 | 0.839 | 3.53 (0.99) |
  | 2% | 0.598 | 0.832 | 3.55 (0.98) |
  | 5% | 0.586 | 0.820 | 3.55 (0.95) |

  HR MAE does not move, so always print HR coverage next to it.
- **No-ECG inputs.** Each answer is one of three outcomes:
  - **abstain**: the explicit marker;
  - **false read**: any `yes`, HR > 0, or a non-empty box;
  - **silent**: neither.
  - The false-read rule does not depend on our format. Base's "all no, 0 bpm" is silent, not a false read, so base and ours are scored by one rule.
- **Measured on existing preds** (`out/a1_patched_eval_on_existing_preds.txt`):
  - blank/text_only: base silent 1.00; pilot, R and M false read 1.00. Each rests on 1 distinct answer.
  - Fold-9 false abstention is 0/500 for every model.
- **`SHARED_CONDITIONS`** stays, as a one-request sanity check. Rates come only from the controls file under the `image` condition, where every row has its own image.
  - The no-image controls are one prompt by design, so they are reported as one answer.
  - Base needs 3 passes, since it is not reproducible at T=0.
- **Jury's base run.** If our eval command includes the controls pass, base runs it too.
  - +225 requests per seed per model, about +5 min.
  - Report it as its own block, apart from the ECG headline.
  - Claim only what E1 shows. On a white page, base is honest but not explicit.

### Literature (all numbers fetched 9 Dec; verified by me where marked ✓)

- **Safety-Tuned LLaMAs** (https://arxiv.org/abs/2309.07875 ✓; html Sec 3.1, Sec 4, App D.4):
  - The abstract says "adding just 3% safety examples (a few hundred demonstrations)" helps safety ✓.
  - Rows were added to 20k Alpaca: 100 rows started to reduce harm, and "500 to 1,000 … are enough".
  - At 2,000 rows (~9%), ">50%" of XSTest safe prompts were over-refused, with no drop on AlpacaEval/BoolQ (Table 3).
  - **Use:** a few percent is enough. Over-refusal must be measured on look-alike positives, because benchmarks do not show it.
- **LRV-Instruction** (https://arxiv.org/html/2306.14565, Table 7 ✓). Positive/negative accuracy by mix:
  - All Pos: 0.97 / 0.05
  - 2:1: 0.95 / 0.50
  - 1:1: 0.92 / 0.85
  - 1:2: 0.87 / 0.86
  - **Use:** for hard, in-distribution negatives, every step toward more negatives costs positive accuracy. Our negatives are mostly easy (out of distribution), so a small share suffices. The hard ones (grid, destroyed) are 45% of the mix.
- **Unsolvable Problem Detection** (https://arxiv.org/html/2403.20331, App D.2, Table F):
  - The best mix was 6:2:2, i.e. 40% "I cannot answer." rows. "Orig" accuracy fell 76.7→68.9 on LLaVA-NeXT-13B; the column reading is the fetcher's.
  - **Use:** high refusal shares do cost accuracy. Stay at 3–5%.
- **R-Tuning** (https://arxiv.org/html/2311.09677, Table 8):
  - The refusal-tuned replacement variant answered only 5.79% (OpenLLaMA-3B) and 9.56% (LLaMA-7B) of MMLU ID questions.
  - **Use:** track the answer rate on valid inputs as its own metric.
- **POPE** (https://arxiv.org/html/2305.10355, Table 3):
  - On a 50/50 probe, LLaVA answered "yes" 95.37% (random) to 99.10% (adversarial).
  - **Use:** the control set should be balanced between refusals and reads. Ours has 155 negatives (115 gated) and 55 borderline positives, plus 1,000 fold-9 positives.
- **MMStar** (https://arxiv.org/html/2403.20330):
  - "GeminiPro achieves 42.9% on the MMMU benchmark without any visual input".
  - This is a no-image condition, not a blank image.
- **PhysioNet Challenge 2024** (https://moody-challenge.physionet.org/2024/results/official_scores_classification.tsv ✓), macro F-measure, colour scan vs clean phone photo:
  - AIMED 0.833 → 0.644
  - Inventec 0.779 → 0.697
  - ECG_UVA 0.580 → 0.070
  - These are image-based classifiers, not LLMs, so not like for like. The direction is the point.
  - Round 1 says ECG_UVA trained only on kit images (`research/02-rendering.md:89`, its §5). I did not re-verify that this round.
- **ecg-image-kit generator README** (https://raw.githubusercontent.com/alphanumericslab/ecg-image-kit/main/codes/ecg-image-generator/README.md):
  - It offers wrinkles/creases, `--augment` (rotation, noise default 50, crop, colour temperature), `--hw_text`, `--random_grid_color`, `--random_bw`, `--random_grid_present`, `--random_print_header`, `--random_resolution`, `--random_padding`, `--calibration_pulse` and a QR code.
  - It has **no** perspective, shadow, blur or JPEG flag. The pilot used only `--wrinkles --augment -rot 5`.
  - Our own `phone` variant adds the missing ones. Round 1 already built a fuller seeded pipeline with tracked geometry (`research/02-rendering/ecg_render.py`).
- **Sangha et al. 2022** (https://www.nature.com/articles/s41467-022-29153-3):
  - Rotation ±10° and colour schemes gave "no drop off" on noisy formats.
  - The web ECGs reached AUROC 0.93 vs 0.98 on PTB-XL. These are not phone photos.
- **PULSE/ECGInstruct** (https://arxiv.org/html/2410.19008, App C):
  - Kit-style augmentation at a 1:1 augmented:standard mix.
  - No photo-robustness ablation.
- Licences for any real test images (skimage v0.26.0 `_fetchers.py` docstrings, via the fetcher):
  - Bundled CC0 or public domain: camera, astronaut, chelsea, coffee, rocket, retina, microaneurysms, cell, horse, clock and hubble.
  - Avoid coins and ihc ("no known copyright restrictions", not CC0), and lfw (faces).

## Evidence index

- Patches: `round4/abstain/abstain-core-on-gls.patch` and `phone-render-on-gls-core.patch` (use these). Standalone on dbe1ceff: `abstain-core-dbe1ceff.patch`, `phone-render-on-core.patch`. Rebase trees: `abstain/rebase/{gls,work,phone}/`. Chain check: `verify_chain.sh`. Working tree: `abstain/src/inek3/ecg/`. Tests: `tests/test_abstain.py`, run with `python3 -m inek3.ecg.tests.test_abstain`; there is no pytest locally.
- Row rebuild and baseline reproduction: `abstain/scripts/a0_rows.py`. Patched eval on existing preds: `out/a1_…txt`. Over-abstention cost: `scripts/a2_overabstain_cost.py`, `out/a2_…txt`.
- Base reasoning on blank: `preds-base.jsonl.gz`, condition `blank`: "The image is blank white. No ECG visible …".
- Halo facts:
  - Per-row images: `vlm_render.py:156-163`, `337-381`.
  - `reasoning_content` carried: `vlm_render.py:322-328`, `85-89`; rendered as `to=self` at template `muse-glimmer-reasoning-effort.jinja:187-188`.
  - Route mask skips imageless rows: `completion_spans.py:445-446`.
- Tokenizer: BPE merges of `tokenizer.json` give `Unreadable` → `[Unread 167994, able 571]`.

## What I could not check

- Anything on GPU: whether the model learns the refusal from 100 or 510 rows, and real over-abstention.
- The kit path:
  - No ecg-image-kit or wfdb locally, and no installs (the disk is 98% full).
  - The abstain and controls builders were tested on stand-in JPEGs.
  - `render.py`'s seeding and the `phone` path inside `_render` are untested with the real kit. Only `_phone` itself is tested, on a round-1 sample render.
- Whether `imgaug.random.seed` covers every draw the kit's `augment.py` makes: E3 settles it.
- A Halo dry run of a JSONL that mixes image rows and prompt-only rows. Per-row code reading says it works, and replay rows already train text-only, but from a separate file. Add 2 abstain rows to A0.4's 2-step dry run.
- Generalisation from procedural negatives to real photos and other medical images. Before Gate 2, add ~15 CC0 skimage images (retina, microaneurysms, cell, camera, coffee …) as held-out controls.
- The px/mm of destroyed modes assumes the kit page fills the image width (279.4 mm). The round-1 samples I tested on are cropped, so their visual check is approximate.
