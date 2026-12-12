> Part of `inek3/ege/` (owner: Ege, @egemertbalcik). Written on 8 Dec 2026 by research agents under Ege's direction, supervised by a second agent. Paths in the text such as `research/deep/r2-demo/...` refer to this folder; `team-repos/halo-private` means this repository. Nothing here has run on a GPU unless the text says so.

# r2-demo · Deliverable 3: HF Space demo + Modal backend (round 2)

Written 8 Dec 2026 (13:00–14:00 TR) for Ege. Code: `research/deep/r2-demo/`. Notes: `supervision/agent-notes/r2-demo.md`.
Built on CONTRACT v3 (`supervision/agent-notes/r2-serving.md`, deltas in `supervision/contract-v3-deltas.md`) and RULES v3 (`supervision/agent-notes/r2-rules.md`).
Tags: **[V]** checked by me now · **measured** (command given) · **[inf]** my inference · **estimate** · **[relayed]** from another agent or document, not re-checked.

---

## R11 update (12 Dec 2026, Alp's agent on branch `alp/demo-recorded`): real stored answers, no GPU

`contract/stored_outputs.json` now exists, so the page shows real answers. They are not a new GPU run. Each one is the
answer the fold-10 test run (A3.1, team repo card `exp/ecg-final/results/2026-12-11-a31-fold10-c1640.md`) recorded for
the same image file, seed 0, the eval's request. `tools/build_recorded_gallery.py` reads those answer files with the
demo's own parsers and writes the page's files. The page's question equals the eval rows' question text (checked).

- **New gallery.** The earlier six records are outside the 1,000 scored fold-10 records, so no answers were recorded
  for them. Six new ones, one per kind (normal, AFIB, several classes, tachycardia, bradycardia, MI), are drawn from the
  1,000 by their labels only, seed 20261212, before any answer was read: 7793, 15958, 10660, 3246, 3984, 16532. Some
  answers are wrong (the MI record reads as normal). Two controls from the same run: a shrunk and blurred page
  (`c0086-destroyed`, record 20893) and a plain page with no ECG (`c0002-blank`).
- **No photo examples.** The test run read clean pages only. Photo-style examples would need a GPU run.
- **References** are the eval's labels (rate rhythms) and the row's heart rate. The P-wave, QRS and axis references
  are not in the eval rows, so those cells show a dash.
- `gallery/recorded.json` gives each item's model input on the Volume, its sha256 and the answer key. The old gallery
  files (`gallery.json`, `rows.jsonl`, the old display images) stay for the mock and stub views.
- The write-up block on the page is a short summary with the fold-10 numbers and a link slot to the full write-up.
- `node --test tests/` passes (7 pass, 1 skip). The backend tests were not rerun (no backend change).

## R10 update (11 Dec 2026): the demo sends the eval's request

Everything in this section is current. Where an older section below disagrees, this one wins; those places are marked
"(superseded, see R10)". Nothing here ran on a GPU.

**Request.** `backend/ecg_demo_core.request_body` builds predict's `ask()` body under run_eval's defaults:
- one user turn: `predict._image_part(jpeg)`, then `report.build_question(True, with_measurements=True)` (answer
  format (b): measurement lines first); no system message;
- `temperature 0`, `max_tokens 1536`, `logprobs true`, `top_logprobs 20`, `seed 0`;
- `chat_template_kwargs {"reasoning_effort": "low", "answer_route": "user"}` (decision D14's forced answer route);
- served with the eval's route template `inek3/ecg/muse-glimmer-ecg-route.jinja` (Halo's ignores `answer_route`).

`backend/tests/test_eval_request.py` runs `run_eval.main` and `predict.main` themselves (HTTP captured) and checks the
two bodies are equal but `model` (`glimmer-base`/`ecg-lora` here, `base`/`ecg` in serve.sh). A reasoning turn in a
reply fails the read, as in predict.

**Reading.** `report.parse_answer` (decisions, heart rate, box, `abstained`), `predict.resolve_statement_probs`
(P(yes) from the top-20 alternatives), `ecg_demo_core.parse_measurements` (P waves, QRS duration, QRS axis, which
report.py writes but does not read) and `ecg_demo_core.abstain_line` (the model's own "Unreadable:" line).

**Page.**
- Rows in the answer's order: Measurements (heart rate, P waves, QRS duration, QRS axis), Rhythm, Diagnostic
  class, boxed set, time. The gallery reference now carries 12SL's P waves, QRS duration and axis
  (`tools/build_gallery.py --add-measurements`). The heart rate is marked outside the IEC 60601-2-27 tolerance
  (5 bpm or 10%); P waves when they differ; QRS duration and axis show "off by N" only.
- When a model abstains, its "Unreadable: <cause>" line is shown as written above the table, its cells show a dash
  and the tally says so. The hard-image and blank-page callouts now say the adapter was trained to abstain.
- "How this was asked" lists the answer format, the answer route, the seed and the top-20 probabilities.
- The base model's reasoning box is gone: under the forced route neither model reasons.

**Uploads** (`upload.js`, unit tests in `tests/upload.test.mjs`): any image the browser decodes (JPEG, PNG, WebP,
AVIF; HEIC in Safari, with a plain message elsewhere). EXIF orientation is applied before the canvas re-encode drops
it: the browser's own (checked once with a probe JPEG), else upload.js's. A portrait upload shows a hint and a
**Turn 90°** button, for photos saved upright with the page on its side (4 of 87 D0 phone photos). No automatic
straightening (see the R10 report: it would change what the model sees on clean images).

**Outputs.** `contract/mock_outputs.json` (invented, format (b), the adapter abstains on the hard image and the blank
page) and `contract/stub_outputs.json` (the real request path; the stub's LoRA abstains on near-uniform images by an
invented rule) were regenerated. `stored_outputs.json` still needs one GPU run:
`modal run modal_app.py::store_gallery --model-dir <folder holding clean/ photo/ hard/ blank/>`. The model inputs
are not in the repo, so `ecg_demo_core.gallery_inputs` finds and hash-checks all eight before the GPU starts (it
also looks where `gallery/rows.jsonl` names them); before R10 the entrypoint read `gallery/model/` and would have
stopped on the first item.

**Tests (R10, all local).** From the worktree root, with `V=<venv with fastapi, httpx, pillow, requests, modal>`:
```
$V -I -B inek3/ege/demo/backend/tests/test_demo_backend.py                       # 44 checks: API, stub, predict.py cross-check
$V -I -B -m unittest discover -s inek3/ege/demo/backend/tests -p test_eval_request.py
$V -B -m pytest -q -p no:cacheprovider inek3/ecg/tests                          # team ecg tests (unchanged)
node --test inek3/ege/demo/tests/                                                 # upload.js
```
Screenshots: `tools/shoot.mjs` drives 26 states (13 at 1440 px, 13 at 390 px) and checks what the page shows (69
checks). From `inek3/ege/demo`:
```
$V -I -B tools/make_upload_fixtures.py $FX                                       # test photos (EXIF, sideways, blank, HEIC)
$V -I -B backend/local_server.py --port 8770 --boot-seconds 8 --scaledown-seconds 45 --with-heart-rate 1
python3 -m http.server 8781 --bind 127.0.0.1
"<Chrome>" --headless=new --user-data-dir=<fresh scratch profile> --remote-debugging-port=9333 about:blank
node tools/shoot.mjs 9333 http://127.0.0.1:8781 <out dir> $FX http://127.0.0.1:8770 http://127.0.0.1:8799
```

---

## Readiness

Verdict: **ready for a first GPU run; nothing GPU-side is verified.** Everything that can run without a GPU has run end to end.
- The gallery is 8 real, reproducible fold-10 renders: 3 clean, 3 photo style, 1 deliberately degraded, 1 blank page.
- (superseded, see R10) The request the backend sends is byte-identical to `glimmer_serving.ecg_request` with Alp's own `build_question`. A test diffs them.
- The page parses answers with Alp's own `parse_answer`. On the same images against the same stub, Alp's unmodified `predict.py` and the demo parse identical answers (14/14).
- The API, cost guard and every page state have been driven in headless Chrome against r2-serving's stub on desktop and at 390 px. Three real bugs surfaced that way and are fixed.
- The cost ledger is tested under a patched clock: boot time counted, a dead container bounded, day rollover. 37/37 checks pass.
- The Modal app imports cleanly against Modal 1.7.0 with no credentials. It was never deployed.

**Open items, in order:**
1. A GPU run nobody has done yet: one `modal deploy` plus a measured cold start. This also proves `--enable-lora` on Glimmer in the Halo vLLM image.
2. Two team answers: the heart-rate line on/off for the final adapter (C3) and which Modal workspace pays (C10).
3. Real stored outputs for the gallery (`modal run modal_app.py::store_gallery`, one GPU boot).

| # | Definition of ready (brief) | Status | Evidence |
|---|---|---|---|
| 1 | Gallery uses real renders (clean, photo, ≥1 unreadable); mock answers in the team format, parsed by the eval's parser | **Done** | `tools/build_gallery.py`: Alp's `render.py` + r2-generator seeding patch 0001; 6 records drawn by seed 20261208, one per stratum, plus a hard-to-read copy and the blank page. Re-render with workers 1 vs 3 gives 8/8 identical sha256 (measured). `tools/make_mock_outputs.py`: raw team-format texts → vLLM-shaped replies → `model_read` (Alp's `parse_answer` + `gs.statement_probs`). Stamped mock. |
| 2 | Request identical to the eval (system line, prompt, image function, decoding), documented in one contract file the backend imports | **Done** (vs CONTRACT v3); eval side still has the predict.py differences in C2 | `contract/schema.md`; `backend/ecg_demo_core.py` imports `glimmer_serving` + `inek3.ecg.report`; test `body == gs.ecg_request` for both models × both heart-rate settings; no system message; T=0, effort low, 1536, `logprob_token_ids` (37/37 pass, measured). |
| 3 | Modal backend checked against current docs and vLLM flags; static checks pass; cost guard with numbers | **Done, not deployed** | Signatures read in the Modal 1.7.0 source (fresh venv). `modal_app.py` imports with `env -i HOME=<scratch>`, 3 functions registered, snapshot on/off both load (measured). Flags = `gs.serve_argv`. vLLM 0.32 has no `--disable-log-requests` (round 1 used it). Cost guard in section D. |
| 4 | HF static Space: limits, external API, CORS, secrets, endpoint protection, runbook | **Done** | Section E (docs [V]); runbook in section F; `tools/package_space.sh` builds the 1.7 MB Space folder; served from that folder it renders all 8 examples (measured). |
| 5 | Design: calm clinical look; desktop + 390 px screenshots of every state; accessibility; responsible-use wording per EVAL-PLAN §8 | **Done** | 18 screenshots in `screenshots/` (9 states × 2 widths, real flows). Contrast ≥ 5.6:1 everywhere (computed). Tab reaches every control, Enter opens an example (CDP check). Alt text on every image. Not done: a screen-reader pass. |
| 6 | Writeup integration: Space hosts the writeup; "real applications" skeleton | **Done (skeleton)** | `index.html` below the demo: `Team lead: @alpozaydin` in the masthead, sections with slots only (no prose, so nothing reads "generated in one go"), Platforms used table, Real applications skeleton, limits text from EVAL-PLAN §8. |

## Round-1 claim audit

Round-1 source: `research/07-demo.md` (cited as 07:§). Status: confirmed / corrected / still open.

| # | Round-1 claim (tag then) | Now | Evidence |
|---|---|---|---|
| 1 | Static Spaces are free; Gradio/Docker need a paid plan (cited) | **confirmed** | [V] hf.co/docs/hub/spaces-overview: "Static Spaces are free for everyone. Gradio and Docker Spaces … require a paid plan"; free accounts may host 2 ZeroGPU Gradio Spaces |
| 2 | Static Space reads `ECG_ENDPOINT` from `window.huggingface.variables` (design) | **confirmed** | [V] spaces-sdks-static, "Space variables"; spaces-overview: for static Spaces "both [variables and secrets] are available through client-side JavaScript" |
| 3 | A static Space cannot hide a secret (07:§8.5) | **confirmed, stronger** | Same page: even *secrets* reach the browser. So the endpoint needs no key, and protection must be server-side (section E) |
| 4 | H100 $4.29/h, A100 $2.69/h, H200 $4.99/h, B200 $7.49/h (cited) | **confirmed** | [V] modal.com/pricing per-second: H100 $0.001192, A100-80 $0.000747, H200 $0.001386, B200 $0.002081. Notion Modal page says "about $3.95/hr" for H100 [V dl-r2-notion/modal.txt], so I use the pricing page |
| 5 | `scaledown_window` 2 s–60 min (cited) | **confirmed** | [V] modal.com/docs/guide/cold-start |
| 6 | `max_containers` "name not re-checked" | **confirmed** | [V] Modal 1.7.0 `app.py` `cls(...)`/`function(...)` signatures include `max_containers`, `min_containers`, `scaledown_window`, `startup_timeout`, `enable_memory_snapshot`, `experimental_options` |
| 7 | Cold start 1.5–3 min (estimate) | **still open** (not measured) | No published number for a 30B on Modal. Cited parts are in section G. Measurement procedure: runbook step 5 (the Reader logs `vLLM ready after N s`) |
| 8 | vLLM compile "about ten seconds when loaded from the cache" | **confirmed** | [V] modal.com/docs/examples/vllm_inference |
| 9 | Web endpoint request limit "check before relying on long requests" | **confirmed** | [V] guide/webhook-timeouts: 150 s, then a 303 redirect to a result URL. The 503-and-retry design never holds a request through the boot |
| 10 | One vLLM server serves base + LoRA (`--enable-lora`), unverified | **still open on GPU** | r2-serving [V source]: LM-only LoRA maps, needs `--max-lora-rank 64` (CONTRACT item 3). Halo reports vLLM served a Glimmer adapter [relayed, muse-glimmer.md:86]. Proven only by runbook step 5 |
| 11 | Sketch flag `--disable-log-requests` | **corrected** | vLLM 0.32: the flag does not exist; `enable_log_requests: bool = False` is the default (`vllm/engine/arg_utils.py:3193,3208` in the 0.32.0 sdist) [V]. The old line would have stopped the server at startup |
| 12 | Image `<halo vllm image used by the eval>`, template at `/workspace/jinja-templates/...` | **corrected** | `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (CONTRACT item 1). The image's `ENTRYPOINT ["vllm","serve"]` (Dockerfile.vllm:153) ships no Halo templates, so `modal_app.py` adds the jinja file from the team repo. It must also `pip install modal==<client>` inside the image, because Halo's sitecustomize shadows Modal's (human-docs/modal.md:327-343) [V] |
| 13 | Prompts "Answer: X", three questions, `option_probs` only for single-token options | **corrected** | The team format is nine `NAME: yes/no` lines, an optional heart rate and `\boxed{}` (report.py:34-56). Exact P(yes) at every line comes from `logprob_token_ids` (CONTRACT item 7) |
| 14 | Image budget 1,240 or 4,032 tokens; client downscale to 2,048 px | **corrected** | Server: `gs.prepare_image` → 2016×1568 (4,032 tokens, render.py:26). Client downscale only caps the upload at 2,400 px |
| 15 | PULSE-7B Spaces dead (measured 8 Dec) | **confirmed** | Measured today via the HF API: `paralym/PULSE-7B` RUNTIME_ERROR, `aidhlab/PULSE-7B` CONFIG_ERROR |
| 16 | `MHkhan50/ecg-superclass-check` running static | **confirmed** | Measured: RUNNING, static |
| 17 | `fmenegui/...` needs an HF token per request (unconfirmed) | **still open** | Measured: SLEEPING; I did not open it |
| 18 | ZeroGPU sizes, quotas, 2 min/day anonymous (cited) | **not re-checked** | Not needed: ZeroGPU stays a rejected option (bf16 needs `xlarge`; not the judged serving stack) |
| 19 | HF Inference Endpoints A100 $2.50/h (cited) | **not re-checked** | The spaces-overview table shows Space A100-large at $2.50/h [V]; Inference Endpoints pricing not opened |
| 20 | `min_containers` can change on a schedule without redeploy (cited) | **still open** | Not on the cold-start page I fetched. Not needed: the design never keeps warm |
| 21 | bf16 weights ≈ 59.6 GB [inf] | **confirmed** | 59.55 GB from the index metadata (CONTRACT item 14) [relayed r2-serving] |
| 22 | Warm latency 3–6 s; ~55 tok/s decode [inf] | **still open** | Not measurable without a GPU. The LoRA answers in about 55–65 tokens with no reasoning [inf, CONTRACT item 10]; base reasons first |
| 23 | Post-cutoff edits ambiguous; freeze the Space (07:§1, §8.4) | **partly settled** | "You can update the writeup for any submission until the end of the competition" [V How to submit, via r2-rules Q5]. The endpoint stays a Space variable, so a backend fix needs no commit |
| 24 | Writeup needs Team lead + Platforms used | **confirmed** | submission.yaml:153-157 [V via r2-rules]; both are built into `index.html` |
| 25 | HF as a partner prize | **corrected** | Not a `partner_tracks` value (submission.yaml:28-31 [V via r2-rules]); only Modal and Lovable apply (section H) |
| 26 | Budget: $100 cap, 30 sessions ≈ $32 | **corrected / re-derived** | Section D: daily GPU-hour cap enforced in code, $90 worst case over 7 judging days on H100 |
| 27 | `modal.Dict` for warm state | **confirmed** | [V] Modal 1.7.0 `dict.py`: `from_name`, `get`, `put`, `__setitem__` |
| 28 | ECG-Image-Database licence unverified (07:§8.6) | **settled by team doc** | EVAL-PLAN.md §0.3: CC BY-ND 4.0, evaluation only [relayed]. The demo gallery does not use it |

## Conflicts for Ege

| # | Conflict | Side A | Side B | Recommendation |
|---|---|---|---|---|
| C1 | Answer format of the demo | Round 1: three questions, `Answer: X` (`research/07-demo/contract/schema.md:31-45`, `07-demo/modal_backend/serve_ecg_reader.py:46-52`) | Team: nine yes/no lines + heart rate + `\boxed{}` (`inek3/ecg/report.py:34-56`) | **Team format.** Done. Round-1 files kept in `r2-demo/round1-orig/` |
| C2 | (superseded, see R10: the demo now sends predict's body) Request body differs between the eval script and the contract | `predict.py:159-170`: `max_tokens` 400, `top_logprobs` 5, effort in `chat_template_kwargs` | `gs.ecg_request` (`r2-serving/glimmer_serving.py:204-241`): 1536, `logprob_token_ids`, top-level effort | Demo follows the contract. Measured on the stub, both give identical decisions and P(yes) within 0.02, but 400 truncates about 18% of base answers (CONTRACT item 10). **Ask Alp to switch predict.py to `gs.ecg_request`**, so the demo, eval and generator send one body |
| C3 | Heart-rate line on or off | Optional, needs `--heart-rates` (`build_dataset.py:116,131`); the pipeline's build commands do not pass it (`modal/ecg_pipeline.py:6-7`) | D11 makes HR MAE a primary endpoint (`DECISIONS.md:21`) | Demo refuses to start until `ECG_WITH_HEART_RATE` is set to 0 or 1. **Alp to state what the final adapter trained on** |
| C4 | (superseded, see R10: the adapter abstains and the page shows its line) "Unreadable" answer | Round 1 planned "Can't read this image" if trained (07:§5.4); `research/02-rendering/abstain_templates.py` exists | `report.py` has no abstain option; the parser has no such state | No abstain in the demo. The hard image carries a callout that the model always answers. Teaching abstention is a training decision for Alp, not a demo feature |
| C5 | Upload resize | Training: stretch (`render.py:79`) | CONTRACT v3 item 9: `fit="pad"` for off-aspect uploads [inf, untrained] | Default `pad` (switch `ECG_UPLOAD_FIT=stretch`). Decide with the phone-photo session: run both fits on the same 10 photos |
| C6 | Boxed-set order | `predict.py:185` sorts alphabetically | `report.py:55` uses training order NORM, MI, STTC, CD, HYP | Harmless for metrics (sets). The demo shows training order. Tell Alp in case anything string-compares |
| C7 | predict.py resume key ignores the model | `predict.py:144-145` key = (ecg_id, variant, condition) | Running two models into one `--out` silently skips the second (measured: 7 of 14 rows) | Bug report for Alp. My test writes one file per model |
| C8 | Gallery reproducibility | Alp's `render.py:69` seeds only `random`, so the photo variant is not reproducible (r2-generator notes 14:15) | r2-generator patch 0001 seeds random + numpy + imgaug and sorts `listdir` | Gallery rendered with the patched copy; hashes recorded in `gallery/gallery.json`. **Alp to merge patch 0001** |
| C9 | White Circle guardrail in the demo | `TRACK-ECG-PLAN.md:371` plans a medical guardrail policy in the demo | Hard rule: no paid API calls from this round; the Space cannot hold a key | Not built. If wanted: call White Circle from the Modal API with a Modal Secret (never in the Space) and show its flag next to the answers. Team call |
| C10 | Who pays for the demo | `TRACK-ECG-PLAN.md:345` "Demo (HF Space) ≤$30 (HF credit)" | A Modal backend bills Modal. Workspace `alpozaydin` also trains (`DECISIONS.md:13`, D3) | **Run the demo in a separate Modal workspace** (e.g. Ege's own $200 credit) with its own budget, so judging-week traffic can never stop training or eval runs |
| C11 | GPU snapshots vs dev mode | CONTRACT item 2: `VLLM_SERVER_DEV_MODE=0` | Snapshots need `=1` + `--enable-sleep-mode` (CONTRACT item 14, Modal vllm_snapshot example) | Opt-in `ECG_GPU_SNAPSHOT=1`, default off. Safe because the Reader exposes **no port**: the public API calls `Reader.read(jpeg)`, never vLLM |
| C12 | Writeup host | Round 1: writeup + demo on one static Space (07:§1 rec. 1) | `TRACK-ECG-PLAN.md:372`: Lovable as the writeup site option (Ahmet) | `writeup` holds one address. Recommend the static Space (free, no sign-in, demo on the same page). A Lovable page can link to it for the Lovable prize (section H) |

## Decisions / recommendations

1. **One static HF Space hosts both the demo and the writeup.** It is free [V], opens without sign-in, and the backend address is a Space variable.
2. **One Modal app with two parts.**
   - The GPU class `Reader`, at most one container: vLLM serving `glimmer-base` and `ecg-lora` with `gs.serve_argv` verbatim.
   - A CPU FastAPI app as the only public surface.
   - No vLLM port is ever exposed.
3. **The demo sends exactly the contract body.** No retyped prompt and no system message. `contract_sha` shows on the page and in `/v1/health`, so the writeup can say "same request as the eval".
4. **Gallery answers are stored once from the deployed Reader** (`store_gallery`). Gallery clicks never touch the GPU, page views never wake it, and the GPU starts only when a visitor chooses a file.
5. **The cost guard is enforced in code.**
   - `max_containers=1`.
   - 3 GPU-hours/day, boots included. The cap can overshoot by at most one boot (≤ 21 min), so ≤ $14.4/day on H100.
   - 24 wakes/day, 400 reads/day, 4 reads/min per IP.
   - Plus a Modal workspace budget of **$120** on a demo-only workspace (C10).
   - Worst case over 7 judging days: **≈ $101 on H100**.
6. **Use an H100 80 GB.** About 59.6 GB of weights fits at 0.92 utilisation with about 10 GB of KV; an ECG request needs about 0.14 GB (CONTRACT item 14) [inf]. Switch to H200 (`ECG_DEMO_GPU=H200`, +$0.70/h) only if the first boot runs out of memory.
7. **Measure the cold start before anything else.** Runbook step 5 (no published number exists for a 30B). Turn on GPU snapshots only if the cold start exceeds about 4 min, and then measure again.
8. **The gallery stays honest.**
   - Seeded draw from fold 10, ids shown.
   - A degraded photo and the blank page, both with callouts.
   - Every invented answer stamped.
   - Probability bars labelled as token probabilities, "not calibrated risks".
9. **Get the "real applications" session done early.** Print 10–20 fold-10 sheets, photograph them, and send them through this backend so they get the same request as the eval. It fills the writeup section skeleton and also settles C5 (pad vs stretch).
10. **Partner prizes.** Enter `modal` (training + eval + this backend, each with numbers in Platforms used). Enter `lovable` only if someone builds a real Lovable page, e.g. a results dashboard that links the Space (section H).
11. **Ask Alp** to settle C2, C3, C7 and C8. C3 blocks deploy.
12. **Move the demo code into the public fork before deploying** (runbook step 0). "Platforms used" must link the calling code, and `research/deep/` is not public. Copy `backend/` plus `glimmer_serving.py` to e.g. `inek3/demo/`. `INEK3_ROOT` and `GLIMMER_SERVING_DIR` already point the Modal app at other locations.

---

## A. Gallery (real renders)

- **Pool and draw.**
  - The pool is the 66 fold-10 records already on disk (downloaded by other agents; convenience subset, must be said if shown in the writeup).
  - One record per stratum, `random.Random(20261208).choice` over the candidates sorted by `ecg_id` (`tools/build_gallery.py:STRATA`).
  - Heart rate: PTB-XL+ 12SL `HR_Ventr_Global` (EVAL-PLAN D11 reference).

| Item | ecg_id | Variant | Reference rhythm / classes / HR | Candidates in stratum |
|---|---|---|---|---|
| Normal ECG, sinus rhythm | 14170 | clean | SR / NORM / 76 | see gallery.json |
| Atrial fibrillation | 318 | clean | AFIB / STTC / 93 | |
| Several diagnostic classes | 14937 | clean | (none) / CD, MI / 81 | |
| Sinus tachycardia | 892 | photo | STACH / NORM / 106 | |
| Sinus bradycardia | 5915 | photo | SBRAD / NORM / 54 | |
| Myocardial infarction | 5826 | photo | SR / CD, MI / 56 | |
| Blurred, dim, cropped photo | 5826 | hard | as above | degraded copy |
| Blank page | – | blank | none | eval control (predict.py:52-55) |

- **Rendering.**
  - Alp's `inek3/ecg/render.py` imported from r2-generator's patched copy (`scratchpad/r2gen/checkout`, = team commit 9b65276f + `research/deep/r2-generator/patches/0001-render-seed-every-rng.patch`).
  - Size `full` 2016×1568, JPEG q92, seed `0*1_000_000+ecg_id` as `build_dataset.py:68`.
  - The hard image is the 5826 photo render cropped (top-left 18%×12%), blurred (radius 5–7), darkened (0.42–0.50) and contrast 0.7, seeded; parameters are stored in `gallery.json`.
- **Reproducibility (measured):** re-ran the whole build with `--workers 1` into a scratch folder; 8/8 sha256 identical to the `--workers 3` build (macOS arm64; Linux untested, see r2-generator's Docker note).
- **Rows:** `gallery/rows.jsonl` uses Alp's `build_row` (with heart rate), so `predict.py --rows` reads it unchanged.
- **Page images:** `gallery/display/*.jpg` (1008×784) and `gallery/thumb/*.jpg`. Model inputs (`gallery/model/`, 8.7 MB) stay out of the Space.

Command (measured, 13 s):
```
INEK3_ROOT=$S/r2gen/checkout OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $S/venv-eik/bin/python -I -B tools/build_gallery.py --ptbxl $S/r2gen/ptbxl \
  --kit $S/dl-ecg-image-kit/ecg-image-kit --hr-csv $S/dl-ptbxlplus/12sl_features.csv --out gallery
```
(`$S` = `/private/tmp/claude-501/s/393081859589/scratchpad`.)

**Three kinds of answers, never mixed:**
- `contract/mock_outputs.json`: invented, scripted to exercise every state, stamped. Raw texts go through the real parsers.
- `contract/stub_outputs.json`: the real request path, with r2-serving's stub answering.
- `contract/stored_outputs.json`: real model output, written by `store_gallery` after deploy. The page prefers it automatically.
- **Stub numbers are not real** (supervisor review 06, S4). r2-serving's stub sizes prompts as `len(json)/4`, which overcounts base64 images, and its timings are local CPU. So the `usage` fields in `stub_outputs.json` and the "Time to answer" in `screenshots/*-06-live-result.jpg` are not measurements. Nothing in this report cites them. Mock latencies in `mock_outputs.json` are invented. The demo never calls `tool_request()`.

## B. Request contract (superseded, see R10)

Full text: `research/deep/r2-demo/contract/schema.md` (ecg-read/v1).

- **Body.** `request_body(key, jpeg, cfg) == gs.ecg_request(MODELS[key], jpeg, report.build_question(cfg.with_heart_rate))`. That is a single user turn, image then question; temperature 0, `reasoning_effort: "low"`, `max_tokens: 1536`, `logprobs: true` and `logprob_token_ids` for the 8 yes/no spellings.
- **No system message** (CONTRACT v3 item 15): training rows have none, so the template's default block is part of the trained prompt.
- **Image.**
  - Gallery files are sent byte for byte (`gs.prepare_image` passes 2016×1568 JPEGs through, as `predict.py:57` sends file bytes).
  - Uploads are EXIF-rotated, padded on white to 2016:1568 (`fit="pad"`) and resized LANCZOS, JPEG q92.
  - The test checks that a portrait photo with EXIF orientation 6 comes out 2016×1568 with the rotated content (measured).
- **Parsing:** `report.parse_answer` (the function `predict.py:175` calls) for decisions, heart rate and boxed set; `gs.statement_probs` for P(yes); `gs.parse_reply` for the content/reasoning split.
- **Cross-check (measured):** Alp's unmodified `predict.py` (subprocess, `PYTHONPATH` = team repo, `-B`) and the demo, run against the same stub on the 7 gallery rows × 2 models, give identical statements, heart rate and boxed set (14/14). P(yes) agrees within 0.02 (top-5 vs exact ids).

## C. Modal backend (`backend/modal_app.py`, `backend/ecg_demo_core.py`)

**Layout.**
- `ecg_demo_core.py` has no Modal import: request, parsing, image guard, cost ledger, FastAPI app.
- `modal_app.py` is the thin wrapper.
- `local_server.py` runs the same FastAPI app against the stub for tests and screenshots.

**Checked against Modal 1.7.0** (PyPI, fresh venv `scratchpad/venv-r2-demo-modal`, 118 MB with tokenizers/uvicorn for tests):

| Item | Used as | Source |
|---|---|---|
| `@app.cls(gpu=, volumes=, max_containers=1, min_containers=0, scaledown_window=600, startup_timeout=1200, timeout=600, enable_memory_snapshot=, experimental_options=)` | Reader | `modal/app.py` `cls()` signature [V]; `startup_timeout` "higher precedence than `timeout`" (app.py:963) [V] |
| `@modal.concurrent(max_inputs=8)` on the class | Reader | `_partial_function.py:663` docstring: apply at class level [V] |
| `@modal.enter(snap=...)` / `@modal.exit()` | vLLM start / ledger stop | `_partial_function.py:565` [V]; guide/memory-snapshot [V] |
| `@modal.asgi_app()` + `@app.function(max_containers=2)` | public API | `_partial_function.py:404` [V] |
| `modal.Dict.from_name`, `.get`, `__setitem__` | shared state + ledger | `modal/dict.py:377,494,576` [V] |
| `modal.Volume.from_name(..., version=2)` | HF + vLLM cache | `modal/volume.py` [V]; guide/volumes: "Use v2 for all new Volumes" [V] |
| `Image.from_registry(...).entrypoint([]).run_commands("pip install modal==…")` | serving image | human-docs/modal.md:327-343 [V] |
| `request.client.host` | per-IP limit | guide/webhooks "Client IP address" [V] |
| Web request limit 150 s, then 303 | why `/v1/read` answers 503 while booting | guide/webhook-timeouts [V] |
| `requires_proxy_auth` (Modal-Key/Secret headers) | **not used**: the static page would have to publish the key | `_partial_function.py:408` [V]; spaces-overview (secrets visible) [V] |

**vLLM side:**
- argv = `gs.serve_argv("/root/halo", lora_path=<snapshot_download(adapter, revision)>)`. That gives the CONTRACT v3 line: content format openai, `--max-num-seqs 64`, `--max-logprobs 20`, LoRA rank 64.
- `VLLM_SERVER_DEV_MODE=0` unless snapshots are on.
- No request logging (default off in 0.32, `arg_utils.py:3193`).
- The adapter is pinned by `ECG_ADAPTER_REVISION`, and the base by `--revision 1297fd7…`.

**Static check (measured):**
```
env -i HOME=$S/r2demo/fakehome PATH=/usr/bin:/bin MODAL_CONFIG_PATH=$S/r2demo/fakehome/none.toml \
  ECG_WITH_HEART_RATE=1 ECG_ADAPTER_ID=example/adapter ECG_ADAPTER_REVISION=0000000 [ECG_GPU_SNAPSHOT=0|1] \
  $S/venv-r2-demo-modal/bin/python -B -c "import modal_app as m; print(sorted(m.app.registered_functions))"
→ ['Reader.*', 'api', 'prefetch']   (both snapshot settings)
```
- No `modal run`, `deploy` or `serve` was executed; no Modal token was reachable.
- Note: `App.registered_functions` is deprecated in 1.7.0 and goes away in 1.8.0 (warning seen). It is only used in this check.

**Not verifiable without a GPU** [T]:
- the whole `vllm serve` line;
- `pip install modal` inside the Halo vLLM image (Halo documents it for 1.7.0, modal.md:340);
- `huggingface_hub`, `requests` and `PIL` present in the vLLM image [inf: vLLM depends on them];
- the snapshot path (`/sleep`, `/wake_up`, copied from Modal's vllm_snapshot example).

## D. Cost guard, with numbers

**Prices** (modal.com/pricing [V]): H100 $0.001192/s = **$4.29/h**; H200 $4.99/h; CPU $0.0000131/core/s; memory $0.00000222/GiB/s.

| Layer | Setting | Effect |
|---|---|---|
| Containers | `max_containers=1` on Reader | At most one GPU, whatever the traffic. Absolute ceiling $103/day on H100 |
| Daily GPU cap | `Limits.gpu_hours_per_day=3` (env `ECG_GPU_HOURS_PER_DAY`). The ledger in `modal.Dict` starts the clock **before** vLLM loads, so boots and failed boots count. A container that dies without its exit hook is billed only up to `max(warm_until, booting_until, start + 20 min) + 60 s`, so it can never lock the demo out; the next boot folds that time in | Past 3 h the API answers `resting` and stops waking or reading, so the container idles out. Overshoot is at most one boot (≤ 21 min): **≤ $14.4/day** H100. Tested with a patched clock (6 ledger checks) |
| Wakes | 24/day; one wake per boot (polls during boot do not spend more: test "one wake for eight polls") | Bounds cold starts |
| Reads | 400/day; 4/min per IP, counted only when the GPU is actually used (bug fixed: polls during boot used to count) | Bounds abuse of a warm GPU |
| Never wake on view | `/v1/health` reads the Dict only; gallery uses stored answers | Page views and the X post cost CPU only (≈ $0.005 per idle API container lifetime of 5 min at 1 core/1 GiB) |
| Workspace budget | Set in Modal Settings → Usage & Billing (Notion Modal page "Gotchas" [V]) | Hard backstop if the ledger fails (it is not atomic across API containers) |

**Scenarios on H100** (boot time unknown; I assume 3–6 min for illustration only):

| Scenario | GPU time | Cost |
|---|---|---|
| One upload session (boot + use + 10 min scaledown) | 13–16 min | $0.93–1.14 |
| `store_gallery` (one boot, 8 images × 2 models) | ≈ 15–20 min | ≈ $1.1–1.4 |
| `prefetch` (CPU, 4 cores, about 60 GB from the Hub) | 0 GPU | under $0.50 [estimate] |
| Judging week 14–20 Dec at the cap every day, plus one boot of overshoot per day | ≤ 23.5 h | **≤ $101** |
| Cap never reached, 30 sessions over the week | ≈ 7–8 h | ≈ $32 |

**Recommended workspace budget: $120.** It covers the worst case plus build and test (C10).

**Unknown:** what Modal does with the pending `ping` input when `@modal.enter` raises: retry the container, or fail the input. Either way each boot is billed against the cap. If Modal retried endlessly, the wake cap would not stop it, but the GPU-hour cap would. Watch the first failed boot in `modal app logs`.

## E. HF static Space: limits, CORS, protecting the endpoint

- **Free, no compute:** "served directly without running on compute" [V spaces-sdks-static]. Build step optional (`app_build_command`); we need none.
- **Config:** `README.md` front matter `sdk: static`, `app_file: index.html` (`r2-demo/space/README.md`).
- **Size:** the packaged Space is **1.7 MB** (measured: page, 16 small JPEGs, one JSON). The repo-size limits did not matter at this size, so I did not look them up.
- **Variables:**
  - Static Spaces see variables **and secrets** in `window.huggingface.variables` [V spaces-overview, "Managing secrets"]. So nothing secret can live in the Space.
  - Static Spaces do not get the `HF_SPACE_*` runtime variables [V same page].
  - `app.js` reads `ECG_ENDPOINT` from there, or from `?endpoint=` for testing.
- **Calling an external API:**
  - The page `fetch`es the Modal URL directly.
  - The Modal API allows CORS from `https://*.hf.space` and `https://*.huggingface.co`, which covers the embed origin `<space-subdomain>.hf.space` [V spaces-overview, "Protected" row] and localhost.
  - CORS is a browser courtesy, not security. The test checks that other origins get no `Access-Control-Allow-Origin`. The production regex `modal_app.ALLOW_ORIGINS` was checked with `re.fullmatch`: it accepts `https://user-name-ecg.static.hf.space`, `https://user-ecg.hf.space`, `https://huggingface.co` and localhost, and rejects `https://evil.example` and `https://hf.space.evil.com` (measured).
- **Protecting an endpoint whose address is public:** a key cannot be hidden, so the endpoint is made **not worth abusing and bounded in cost**.
  1. It does one fixed thing: an ECG read with the fixed question, both models. It is not an LLM proxy, no free text is accepted, and vLLM is unreachable.
  2. Image guard: 8 MB, 40 MP, must decode as an image.
  3. The section D caps, enforced server-side.
  4. The workspace budget as backstop.
- **Options rejected:**
  - Modal proxy auth: the key would be public.
  - HF OAuth sign-in before uploads: judges would need an account, and the writeup must open without sign-in (the demo could still gate uploads, but friction costs more than it saves).
  - Cloudflare Turnstile: an outside service sign-up, not allowed this round. It would be the next step if abuse shows up.
- **Privacy:** uploads are never written; vLLM logs no requests by default; the API logs no bodies; the page says so at the point of upload.

## F. Deploy runbook for Ege (he runs every step himself; nothing here was run)

0. **Before anything:**
   - Team go-ahead.
   - Copy `research/deep/r2-demo/{backend,contract,gallery,space,tools,index.html,app.js,style.css}` and `research/deep/r2-serving/glimmer_serving.py` into the public fork (e.g. `inek3/demo/`). Set `INEK3_ROOT` and `GLIMMER_SERVING_DIR` if the layout differs (recommendation 12).
   - Answers to C3 (heart-rate line) and C10 (workspace).
   - In the Modal dashboard of the chosen workspace: Settings → Usage & Billing → set a **budget of $120**.
1. **Client.** `python3.13 -m venv ~/.venvs/modal && ~/.venvs/modal/bin/pip install modal==1.7.0`, then `modal setup` (opens his browser), then `modal profile activate <workspace>`.
2. **Adapter.** The final LoRA must be public on the Hub. Note its commit sha.
3. **Environment** (same shell for every later step):
   ```
   cd /Users/egemert/Developer/halo-competition/research/deep/r2-demo/backend
   export ECG_WITH_HEART_RATE=1            # or 0: what the adapter trained on (C3)
   export ECG_ADAPTER_ID=<hf-user>/<adapter>  ECG_ADAPTER_REVISION=<sha>
   export ECG_DEMO_GPU=H100                # H200 if step 5 runs out of memory
   ```
4. **Weights into the Volume, CPU only:** `modal run modal_app.py::prefetch`. It downloads about 60 GB plus the adapter, and no GPU is billed.
5. **Deploy and measure the cold start (about 5 minutes):**
   ```
   modal deploy modal_app.py                       # prints https://<workspace>--ecg-reader-api.modal.run
   URL=https://<workspace>--ecg-reader-api.modal.run
   curl -s $URL/v1/health ; curl -s -X POST $URL/v1/wake
   modal app logs ecg-reader                       # wait for "vLLM ready after N s"
   ```
   - Record N in the writeup.
   - If vLLM exits, the log shows why (LoRA rank, memory, template path).
6. **One live read:**
   ```
   python3 -c "import base64,json;print(json.dumps({'image_b64':base64.b64encode(open('../gallery/model/clean/14170.jpg','rb').read()).decode()}))" > /tmp/b.json
   curl -s -X POST -H 'content-type: application/json' --data @/tmp/b.json $URL/v1/read | head -c 600
   ```
   Expect `"schema": "ecg-read/v1"` and nine statements per model. Compare `request.contract_sha` with the eval run's settings.
7. **Real gallery answers:** `modal run modal_app.py::store_gallery --model-dir <gallery model inputs>` (R10). It writes `../contract/stored_outputs.json`. Then rerun the tests: `python -I -B tests/test_demo_backend.py`.
8. **Create the Space.** huggingface.co → New Space → name, licence apache-2.0, SDK **Static**, visibility **Public** → Create.
9. **Fill it.** This needs step 7's `stored_outputs.json`: `package_space.sh` refuses to package the invented mock answers unless `--allow-mock` is passed (private preview only).
   ```
   git clone https://huggingface.co/spaces/<user>/<space> ~/space-ecg
   /Users/egemert/Developer/halo-competition/research/deep/r2-demo/tools/package_space.sh ~/space-ecg
   cd ~/space-ecg && git add -A && git commit -m "ECG reader demo and writeup" && git push
   ```
10. **Wire the backend:** Space → Settings → Variables and secrets → New **variable** `ECG_ENDPOINT` = the URL from step 5 (a variable, since everything is public anyway).
11. **Check like a judge:** open the Space in a private window (no sign-in), click every example, upload a phone photo, then do the same on a phone.
12. **Optional snapshots,** only if N > about 240 s:
    - `export ECG_GPU_SNAPSHOT=1 && modal deploy modal_app.py`.
    - Trigger two or three boots: after each first answer, stop the container in the dashboard. Snapshots form only on deployed apps after a few boots (guide/memory-snapshot, vllm_snapshot example [V]).
    - Measure again.
13. **After results:** `modal app stop ecg-reader`. Keep the Space (it is the writeup).

## G. Cold start: what is known

| Part | Number | Source |
|---|---|---|
| Weights | 59.55 GB bf16 | CONTRACT item 14 [relayed r2-serving] |
| Volume read | "up to 2.5 GB/s", not guaranteed → **≥ 24 s** for weights alone | modal.com/docs/guide/volumes [V] |
| vLLM compile | "tens of seconds to a few minutes, reduced to about ten seconds when loaded from the cache" (cache on our Volume at `/cache/vllm`) | modal vllm_inference example [V] |
| Example totals, other models | Ministral 3 3B on Modal: median ~118 s without, ~12 s with GPU snapshot | modal.com/blog/mistral-3 [V] |
| Example totals, other setups | Llama 3.1 8B on an Azure A100: vLLM startup 176 s + image pull 141 s = 317 s TTFT | Microsoft Tech Community, "Dissecting LLM container cold start" [V] |
| GPU snapshots | alpha; need `enable_memory_snapshot=True` + `experimental_options={"enable_gpu_snapshot": True}`; deployed apps only; 2–3 snapshots per GPU type; "doesn't speed up loading weights from storage" | modal.com/docs/guide/memory-snapshot [V] |

**Our number is unknown.** A 30B load reading 60 GB plausibly lands at 2–5 min without snapshots (estimate built from the rows above). The page is designed for minutes: a counter, the "GPU sleeps" explanation and a working gallery. Runbook step 5 measures it.

## H. Partner prizes that touch the demo (Modal, Lovable)

- **What judges read** [V Notion Best-use, `dl-r2-notion/bestuse.txt`]:
  - "Disclose every platform in your writeup's 'Platforms used' section (required). Say exactly how you used each one: what ran where, how much, and why … a platform you don't disclose can't count."
  - "Judging is subjective. White Circle and each partner pick the winners."
  - "Halo is required."
- **Modal** — "Serverless GPUs and sandboxes for your Halo runs" [V].
  - The demo backend adds a serving use next to training and eval: vLLM base + LoRA, scale to zero, cost guard, optional GPU snapshots.
  - Put it in Platforms used with GPU-hours and $ and link `modal_app.py`.
  - The strongest Modal story is still training and eval; the demo is a supporting line [inf].
- **Lovable** — "Showcasing your results, or building useful tools for Halo users" [V].
  - Showcase ideas: "A demo app for your trained model, where people try it next to the base model" and "A results dashboard: training curves, ablations, and before/after examples" [V].
  - Mechanics: "To demo a model, call it from a HuggingFace Space or an inference endpoint (Modal, Baseten …)"; publish at `your-app.lovable.app`; connect GitHub and link the repo [V `lovable.txt`].
  - Recommendation: if the team wants this track, build a **results dashboard** in Lovable that links to the Space, rather than a second copy of the demo. It must call the same `/v1/read`, and CORS would need `*.lovable.app` added to `ALLOW_ORIGINS` [inf].
- HF is not a `partner_tracks` value (submission.yaml:28-31 [via r2-rules]). The Space still counts toward "a demo people can try" [V PT].

## I. How other ECG / medical demos fail, and what this one does differently

**Measured 8 Dec via the public HF API** (`/api/spaces?search=ecg&limit=100`, then `/runtime` per Space) on the first 100 Spaces matching "ecg":
- 43 RUNTIME_ERROR and 9 BUILD_ERROR (**52 broken**);
- 39 SLEEPING;
- 7 RUNNING;
- 1 PAUSED.

Both PULSE-7B Spaces (the best-known ECG-image MLLM) are broken. `MHkhan50/ecg-superclass-check` (static, in-browser ONNX) runs.

| Failure seen | Here |
|---|---|
| Dead GPU Space (dependency rot, quota, sleep, build errors) | Static page with stored real answers works with no backend at all; "Model offline. The examples still work." is a tested state (`screenshots/*-07-down-example.jpg`, `*-07b-down-upload.jpg`) |
| Long silent wait on wake | 503 + retry, a seconds counter, an explanation, the gallery stays usable (`*-05-waking.jpg`) |
| Logging user uploads (PULSE `app.py` pushed logs to a dataset repo, 07:§5) | Nothing written; vLLM request logging off by default; stated at the upload button |
| Confident answer on non-ECGs | Blank-page example with a callout; the eval runs the same control (EVAL-PLAN §4) |
| Cherry-picked examples | Seeded draw, ids shown, a degraded photo included |
| Invented confidence | Only token P(yes), labelled "not calibrated risks"; no heat maps, no lead highlights |
| Clinical over-claim | Banner "Research demo. Not a medical device."; EVAL-PLAN §8 intended-use and bias text in the writeup |

## J. Design, screenshots, accessibility

- **Look:**
  - Grid-paper sheet as the one signature element.
  - Base answers in graphite, fine-tuned in blue, plum wavy underline when an answer differs from the reference.
  - System fonts only, so the page loads nothing from third parties.
  - Statements grouped Rhythm / Diagnostic class / Summary lines.
  - A tally line ("base 6 of 9, fine-tuned 8 of 9").
  - Raw answers, base reasoning and "How this was asked" (request summary + question text + contract sha) folded below.
- **Screenshots** (`research/deep/r2-demo/screenshots/`, JPEG):
  - `desktop-*` at 1440 px and `phone390-*` at a true 390 px (CDP `Emulation.setDeviceMetricsOverride`, mobile, DPR 2).
  - States: 01 empty, 02 base-vs-ours compare, 03 hard to read, 04 blank page, 05 waking (live), 06 live result (stub, stamped), 07 backend down with an example still working, 07b backend down after Read on an upload (offline message), 08 resting (daily cap).
  - Made by `tools/shoot.mjs` driving the real paths against `backend/local_server.py`.
  - Headless Chrome with a fresh profile in `scratchpad/r2demo/chrome-profile`, never Ege's own Chrome.
- **Accessibility (measured):**
  - Contrast of every text colour pair 5.6:1 to 15.7:1.
  - Tab order: skip link, team-lead link, header links, upload, eight examples. Enter on an example renders the reading.
  - Every `img` has `alt`; the preview gets a descriptive alt.
  - Status pill `aria-live`; misses carry hidden text "(differs from reference)"; bars carry `aria-label`.
  - Reduced-motion respected.
  - **Not done:** a VoiceOver pass.
- **Copy:** no ", and" / ", but"; EVAL-PLAN §8 terms ("reference standard", "Not a medical device", 1989–1996, one institution).

## K. Writeup integration

The Space index is the writeup.
- The masthead carries `Team lead: @alpozaydin`, the track line and links (model, dataset, code, X post as slots).
- The demo comes first, then sections Why / Data / Method / Results / **Real applications we tried** / Limits / Reproduce / Third-party / **Platforms used** / Team.
- Every section is a visible amber "To write" slot with its required contents, so the authors write it themselves ("Text generated in one go costs points" [V DFAQ via r2-rules]).
- The Real-applications skeleton lists setup, protocol (same backend request), a per-condition table, seeded failure examples and a scope sentence.
- Third-party slots include the external sets from RULES v3 (G12EC, CODE-test, ECG-Image-Database eval-only, PULSE-7B).

## L. Files

| Path | What |
|---|---|
| `research/deep/r2-demo/index.html`, `app.js`, `style.css` | Page (demo + writeup skeleton) |
| `research/deep/r2-demo/contract/schema.md` | ecg-read/v1 contract (v0 kept as `schema-v0-round1.md`) |
| `research/deep/r2-demo/contract/{mock,stub}_outputs.json` | Stamped mock answers; stub-path answers |
| `research/deep/r2-demo/gallery/` | `gallery.json` (selection, seeds, sha256, references), `rows.jsonl`, `model/` (inputs), `display/`, `thumb/` |
| `research/deep/r2-demo/backend/ecg_demo_core.py` | Request, parsing, image guard, ledger, FastAPI app |
| `research/deep/r2-demo/backend/modal_app.py` | Modal Reader + API + prefetch + store_gallery |
| `research/deep/r2-demo/backend/local_server.py` | Same API against the stub |
| `research/deep/r2-demo/backend/tests/test_demo_backend.py` | 37 checks incl. predict.py cross-check and patched-clock ledger |
| `research/deep/r2-demo/tools/` | `build_gallery.py`, `make_mock_outputs.py`, `make_stub_outputs.py`, `package_space.sh`, `shoot.mjs` |
| `research/deep/r2-demo/space/README.md` | Space front matter |
| `research/deep/r2-demo/screenshots/` | 18 state screenshots |
| `research/deep/r2-demo/round1-orig/` | Round-1 page, Gradio fallback, Modal sketch (superseded, unmodified copies) |

## M. Commands run (all local, no GPU, no deploy)

- Gallery: section A command (twice, workers 3 and 1).
- Tests: `$S/venv-r2-demo-modal/bin/python -I -B backend/tests/test_demo_backend.py --tokenizer $S/dl-r2-glimmer-tok/tokenizer.json` → 37/37.
- Mock / stub: `python -I -B tools/make_mock_outputs.py --with-heart-rate 1`; `python -I -B tools/make_stub_outputs.py --with-heart-rate 1 --tokenizer …`.
- Local API: `python -I -B backend/local_server.py --port 8770 --boot-seconds 12 --scaledown-seconds 45 --with-heart-rate 1 --tokenizer …`; page `python3 -m http.server 8781`.
- Screenshots: Chrome `--headless=new --user-data-dir=$S/r2demo/chrome-profile --remote-debugging-port=9333`, then `node tools/shoot.mjs 9333 http://127.0.0.1:8781 screenshots gallery/display/892-photo.jpg http://127.0.0.1:8770 http://127.0.0.1:8799`.
- Modal static check: section C (plus the CORS regex check in section E).
- Page copy: `grep -n ", and\|, but" index.html app.js` → 0 after two fixes.
- Cleanup: all local servers and headless Chrome stopped; scratch profiles and packages deleted.
- HF API status scan: section I.
- **Downloads: modal 1.7.0 + fastapi + pillow + tokenizers + uvicorn into a fresh venv (118 MB total). No data downloads.**

## N. Sources

- Modal: [pricing](https://modal.com/pricing), [cold start](https://modal.com/docs/guide/cold-start), [web endpoint timeouts](https://modal.com/docs/guide/webhook-timeouts), [web functions / client IP](https://modal.com/docs/guide/webhooks), [memory snapshots](https://modal.com/docs/guide/memory-snapshot), [volumes](https://modal.com/docs/guide/volumes), [vLLM example](https://modal.com/docs/examples/vllm_inference), [vLLM snapshot example](https://modal.com/docs/examples/vllm_snapshot), [Mistral 3 blog (118 s → 12 s)](https://modal.com/blog/mistral-3); Modal 1.7.0 source from PyPI.
- Hugging Face: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview), [Static HTML Spaces](https://huggingface.co/docs/hub/spaces-sdks-static); HF public API `/api/spaces`.
- [Microsoft Tech Community: Dissecting LLM container cold start](https://techcommunity.microsoft.com/blog/linuxandopensourceblog/dissecting-llm-container-cold-start-where-the-time-actually-goes/4508831).
- vLLM 0.32.0 sdist (`scratchpad/dl-r2-vllm032`): `vllm/engine/arg_utils.py:3193,3208`.
- Halo (team repo, read-only): `Dockerfile.vllm:1-153`, `human-docs/modal.md:310-370`, `human-docs/checkpoints.md:147-177`, `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`.
- Team code: `inek3/ecg/{render,build_dataset,labels,report,predict}.py`, `inek3/modal/{ecg_pipeline,glimmer_smoke}.py`, `configs/pilot-lora.yaml`; `inek3-halo/{DECISIONS,EVAL-PLAN,TRACK-ECG-PLAN}.md`.
- Competition pages (r2-rules' read-only copies, `scratchpad/dl-r2-notion/{bestuse,lovable,modal}.txt`); RULES v3 and CONTRACT v3 blocks.
