# 07 · Demo: requirements, serving and a first design

Written 8 Dec 2026 for Ege, who owns the demo. Prototype: `research/07-demo/` (§7 says how to run it).
Facts carry a source. **[inf]** marks my inference. **Measured** means I ran it; **estimate** means I did not.

---

## Decisions / recommendations

1. **Put the writeup and the demo on one static HF Space, and put that address in `writeup`.**
   - Static Spaces are free for every account. Gradio and Docker Spaces "require a paid plan to create (PRO for personal accounts)" ([HF Spaces overview](https://huggingface.co/docs/hub/spaces-overview)).
   - The prototype is already a static page, so it can ship almost as it is.
   - A Lovable page (Ahmet, for the Lovable best-use prize) can link to the Space or embed it. `writeup` holds one address, so that is a team call. The Space is the safer one.
2. **Serve the model from Modal.** Use one H100 container running vLLM that serves base Glimmer and our LoRA from the same weights (`--enable-lora`, two model names).
   - Scale to zero, with `max_containers=1` and a 10-minute scaledown window.
   - A small CPU endpoint in front accepts only our fixed prompts. It is not an open LLM proxy.
   - The serving stack then matches the judged eval: the same image family, vLLM and chat template.
   - It also counts toward the Modal best-use prize.
   - Sketch: `07-demo/modal_backend/serve_ecg_reader.py`, never deployed.
3. **The gallery must work with no GPU.**
   - Run the final adapter once over the gallery images, and store the outputs with their date and adapter sha in the same JSON the page reads.
   - Live GPU calls are then needed only for uploads.
   - Both PULSE demo Spaces are dead today (measured, §5), and judging runs 14–20 Dec. A dead demo is the most likely failure.
4. **No 24/7 keep-warm.** One judging week warm costs $450–840 (§4).
   - **Wake on intent, never on a page view.** The writeup lives on the same page, and the X post links to it. A wake on every page view (~13 min of H100) would cost about $100 a day under steady traffic.
   - `/v1/health` only reads a state record and never wakes the GPU.
   - The GPU starts when a visitor *chooses a file* (`/v1/wake`), so it boots while they look at the preview. While it boots, `/v1/read` answers 503 "starting" and the page retries every 10 s.
   - Gallery clicks never touch the backend.
   - Optionally keep the container warm for 12 h on 14 Dec (~$51 on H100).
   - Set a hard budget of **$100** in the workspace that pays. Which workspace pays is a team decision, since Modal credits are per workspace.
5. **ZeroGPU and 4-bit are fallbacks only.**
   - ZeroGPU is now an RTX PRO 6000. Our ~60 GB bf16 model needs the 96 GB `xlarge` size, which counts double. Anonymous visitors get 2 min/day.
   - A 4-bit or FP8 base with our LoRA is not the model we submit and evaluate, so any number shown on it would be misleading.
6. **The "before" side is the same vLLM server with `model="base"`.**
   - Use OpenRouter (DeepInfra) only if LoRA serving fails, and label it as a different provider and template.
7. **Responsible-use rules, all built into the prototype:**
   - a "Research demo, not for clinical use" banner;
   - uploads never stored or logged (the PULSE Space uploads its logs to a dataset repo; we will not);
   - every mock value stamped;
   - the gallery includes examples our model gets wrong;
   - no invented confidence, heat map or lead highlight;
   - option probabilities shown only from answer-token log-probs, and only if every option is a single token at the answer position (true for MCQ letters, probably false for words such as `STACH`); ask Alp which answer format the eval uses;
   - "Can't read this image" shown only if training teaches it.
8. **"Real applications you tried":** print 10–20 fold-10 sheets, photograph them with our own phones under different light, and run base vs ours.
   - Our own photos of CC BY renders carry no licence problem, and they make the strongest writeup paragraph.
   - ECG-Image-Database (real scans and phone photos) has an unverified licence and possible fold overlap. Use it only after both are checked.
9. **Freeze the Space before the cutoff.**
   - The manifest says "Push nothing after the cutoff, to GitHub or to HuggingFace" (`competition/submission.yaml`), and a Space is an HF repo.
   - The endpoint URL is a Space *variable* (`ECG_ENDPOINT`) and the Modal app keeps a stable URL, so restarting the backend after the cutoff needs no commit.
10. **Ege's actions today:**
    - check his HF account's age and plan;
    - ask Umut for the measured load time of Glimmer and the LoRA on vLLM from the eval runs;
    - confirm that the eval's vLLM serves the LoRA by hub id;
    - get the final prompts from Alp's eval code, so the demo asks exactly what the eval asks.

---

## 1. What the competition requires

**Writeup host.**
- "Publish your writeup on your HuggingFace Space or on Lovable. It must be open to anyone without signing in. Put its address in `writeup`." (Notion, How to submit)
- "A markdown file in your fork is not enough." (Discord FAQ, `sources/discord.md`)

**The X post.**
- Required on ft tracks, and it must link the writeup. Its address goes in `finetune.post`. (How to submit; `submission.yaml` §5)

**What the writeup covers** (How to submit, "What goes in your writeup"; AGENTS.md §The writeup):
1. what we did and why: base model, task, why it matters;
2. method: Halo method, reward design, key settings;
3. results: before and after, "the benchmarks you chose and why, and any real applications you've already tried";
4. how to reproduce;
5. every third-party model and dataset, with versions;
6. `Team lead: @handle` (the ECG plan says @alpozaydin);
7. a "Platforms used" section: what ran where, how much and why, e.g. "Trained on Modal, 8×H100, about 6 hours". A platform not disclosed there cannot count for its best-use prize. (Best-use page; `submission.yaml` §6)

**Tone.**
- "A clean writeup with no ai slop … Please actually spend time on it and do not send us random vibe coded articles." (Notion, Post-training, How we score)
- The writeup is worth 25 of 100 points (Post-training table).

**Demo.**
- "A demo people can try makes it much stronger." HF Space means "a Gradio app running your model"; Lovable is for hosting the writeup. (Post-training, Showcasing your work)
- Best-use showcase ideas: "A demo app for your trained model, where people try it next to the base model", and "a results dashboard: training curves, ablations, and before/after examples". (Best-use page)
- `partner.url`: "where to look at what you built, for example a demo". (`submission.yaml` §6)

**Model and dataset cards.**
- They must say the artefacts are for the White Circle Halo Competition and that the model was trained with Halo. (How to submit, step 5a)

**Other rules that bind the demo.**
- HF credits ($150) cover "Jobs, Inference Endpoints, Inference Providers, GPU Spaces, extra ZeroGPU quota". (Notion, HuggingFace)
- "GPU Spaces run until you stop them. Set a sleep time." (HuggingFace, Gotchas)
- "brand-new accounts can't host free ZeroGPU Spaces. If you're blocked, ask in #support-huggingface, or use Lovable." (HuggingFace, Gotchas)
- Lovable: "To demo a model, call it from a HuggingFace Space or an inference endpoint (Modal, Baseten, and so on)." Publishing gives `your-app.lovable.app`. (Notion, Lovable)
- The repo README agrees: "Publish your writeup, your public article about the project, on your HuggingFace Space or on Lovable, open without signing in, and put its address in `writeup`." (README.md:268; also the Dec 1 changelog, README.md:42)
- After the cutoff: "Push nothing after the cutoff, to GitHub or to HuggingFace" (`submission.yaml` §7). Yet How to submit also says "You can update the writeup for any submission until the end of the competition."
  - **[inf]** Read the two together as "finish before the cutoff". Change only Space settings afterwards, and ask on Discord if a post-cutoff fix is ever needed.

Sources for the Notion pages: public `loadPageChunk` API, guide pages 426c3dbe-…-81f7 (How to submit), -812f (Post-training), -81c8 (Best-use), -81f3 (HuggingFace), -8160 (Lovable), fetched 8 Dec 2026.

## 2. What judges value, and what it means for the demo

| Judging phrase | Demo or writeup consequence |
|---|---|
| "real applications you've already tried" | Our own phone photos of printed fold-10 sheets, run base vs ours, with the misses shown. A section "We tried it on paper" with a photo of the setup. |
| "no ai slop", "do not send … vibe coded articles" | Short, specific copy. Numbers with n and CI. No hype words, no "revolutionising cardiology". The demo page says what the model is and is not in two paragraphs. |
| Usefulness (20) | The "photo of a paper ECG" story, with the model running locally (Glimmer's local-first identity, ECG plan §2). The demo shows the photo path working, including a "retake the photo" answer if it is trained. |
| Data and evals drive the result (20) | Gallery items come from the test fold only and carry their PTB-XL `ecg_id`. The writeup links the generator and the eval command. |
| Objective result on fresh items (35) | The demo is not scored, but a gallery of fresh-generator renders shows the same thing the jury checks [inf]. |

## 3. Serving Glimmer 30B + LoRA: options compared

Model facts:
- 29.78B parameters (`muse-glimmer.md`).
- HF safetensors total is 29,776,626,688 parameters (measured via the HF API). In bf16 that is about 59.6 GB of weights [inf, ×2 bytes].
- Halo's recipes pin revision `1297fd7…`.
- vLLM registers `MuseGlimmerForConditionalGeneration` (`muse-glimmer.md`, Rollout engines).
- Quantized variants exist on the Hub (measured, HF API, 8 Dec):
  - `RedHatAI/Muse-Glimmer-30B-FP8-block`;
  - many GGUFs (`unsloth/…-GGUF`, `meta-models/Muse-Glimmer-30B-GGUF`);
  - `mlx-community/Muse-Glimmer-30B-4bit`.
  - The ECG plan says the 4-bit build is ~17 GB.

| Option | Fits bf16 + LoRA? | Price | Cold start | Judging week, 24/7 warm | Verdict |
|---|---|---|---|---|---|
| **Modal, H100 80 GB** | yes (~60 GB weights, ~15 GB for KV) [inf] | $4.29/h | weights from a Volume plus vLLM init, **~1.5–3 min (estimate)**; vLLM compile "about ten seconds when loaded from the cache" | $721 | **Recommended**, scale to zero |
| Modal, A100 80 GB | yes | $2.69/h | similar, slower decode [inf] | $452 | Cheaper fallback |
| Modal, H200 / B200 | yes | $4.99 / $7.49 per h | similar | $838 / $1,258 | Not needed for inference |
| HF Inference Endpoints, A100 80 GB (AWS) | yes, if its vLLM has Glimmer [unverified] | $2.50/h; H200 $5/h | scale-to-zero exists; cold start not documented on the pricing page | $420 | Fallback that spends HF credits instead of Modal ones |
| HF dedicated Space GPU (A100 80 GB, RTX PRO 6000 96 GB) | yes | $2.50 / $2.75 per h | wake from sleep re-pulls ~60 GB without persistent storage [inf] | $420–462 | No: slow wake, and the Space itself needs a paid plan |
| **HF ZeroGPU** | bf16 only on `xlarge` (full RTX PRO 6000, 96 GB) | free; quota $1 per 10 min beyond it | per-call GPU attach; 60 GB load at Space start [unverified on ZeroGPU disk limits] | n/a | Fallback only: anonymous visitors get **2 min/day**, and `xlarge` costs 2× quota |
| OpenRouter → DeepInfra base Glimmer | base only, no LoRA | $0.30 / $1.20 per M tokens | none | none | Base-side fallback only |
| 4-bit GGUF / FP8 + LoRA | fits a 24–48 GB card | cheap | fast | — | Not the judged model. At most a "runs locally" note, and only if we test it |

**Sources:**
- Modal per-second prices: [modal.com/pricing](https://modal.com/pricing). H100 $0.001192/s, A100 80 GB $0.000747/s, H200 $0.001386/s, B200 $0.002081/s.
- Modal vLLM example, scaledown and compile cache: [modal vllm_inference](https://modal.com/docs/examples/vllm_inference).
- `scaledown_window` can be set "between two seconds and sixty minutes": [cold-start guide](https://modal.com/docs/guide/cold-start).
- `min_containers` can change on a schedule without a redeploy: [scale guide](https://modal.com/docs/guide/scale).
- HF IE: [pricing](https://huggingface.co/docs/inference-endpoints/pricing).
- Space GPUs: [spaces-gpus](https://huggingface.co/docs/hub/spaces-gpus).
- ZeroGPU sizes, quotas and hosting limits: [spaces-zerogpu](https://huggingface.co/docs/hub/spaces-zerogpu).
- OpenRouter price: openrouter.ai/meta/muse-glimmer-30b via search. The listings disagree slightly, and $0.30/$1.20 matches the ECG plan §2.

**ZeroGPU details that rule it out for the main demo:**
- `large` is half an RTX PRO 6000 (48 GB) and `xlarge` the full card (96 GB) at 2× quota.
- Daily quota: unauthenticated 2 min, free account 5 min, PRO 40 min.
- Only the Gradio SDK is supported. "ZeroGPU does not support torch.compile."
- Hosting: free accounts in good standing (verified, older than 30 days) get 2 ZeroGPU Spaces.
- One base+ours request on `xlarge` would take about 10–20 s of GPU time [estimate], which bills as 20–40 s of quota. An anonymous judge therefore gets roughly 3–6 requests a day [inf].

**Is one vLLM server with base + LoRA possible?**
- Discord says "loading the lora by hub id works" for the eval (apsys, 7 Dec, `sources/discord.md` §2). That suggests yes.
- However, `muse-glimmer.md` says `rollout_adapter_sync` is refused on vLLM, and no row has served Glimmer adapters on SGLang. That is about weight sync during RL, not static `--lora-modules` [inf]. Still, nothing in the Halo clone shows `--enable-lora` serving Glimmer (grep, measured).
- **Verify it with Umut's first eval run.**
- If it fails, export a merged checkpoint and serve base and merged as two models. On one 80 GB card that means swapping models or using 2 GPUs. Alternatively, take the base side from OpenRouter, labelled as such.

## 4. Recommended architecture, keep-warm and budget

```
 visitor ──► HF static Space (index.html, app.js, gallery/, stored_outputs.json)
               │  gallery click → stored real outputs (no GPU)
               │  page load     → GET  /v1/health  (reads state only, never wakes)
               │  file chosen   → POST /v1/wake    (starts the GPU)
               │  Read pressed  → POST /v1/read  {image_b64}  (503 "starting" + retry every 10 s while booting)
               ▼
 Modal app "ecg-reader"
   api()   CPU, asgi: CORS for *.hf.space, ≤4 MB, 6 req/min/IP, fixed prompts, no image logging
     │  .remote()
     ▼
   (health reads modal.Dict "warm_until", which Reader writes on start, on each request and on exit)
   Reader  H100 ×1 max (`max_containers`, name not re-checked), scale to zero, scaledown 10 min, @modal.enter starts vLLM:
           vllm serve Muse-Glimmer-30B@1297fd7 --served-model-name base
                      --enable-lora --lora-modules ecg=<adapter>@<sha>
                      --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --chat-template <recipe template>
                      (muse-glimmer.md: without the reasoning parser the to=self header lands in the content,
                       which would break the "Answer:" parse; copy the eval's exact flags)
           3 questions × {base, ecg} in parallel → parse "Answer: X" → ecg-read/v0 JSON
   Volumes: HF cache (weights downloaded once), vLLM compile cache
```

**Per-request latency when warm: 3–6 s, estimate.**
- Six calls run in parallel, each with 1.2–4k image tokens of prefill and ~100–200 output tokens.
- At an assumed ~3.35 TB/s of H100 memory bandwidth (not checked against a source here), ~60 GB of weights caps decoding at about 55 tok/s per stream [inf].
- The page shows each model's time, as the brief asks.

**Costs on H100 (estimates):**

| Scenario | Cost |
|---|---:|
| One upload session: ~3 min cold start + use + 10 min scaledown ≈ 15 min (page views and gallery clicks cost nothing) | ~$1.07 |
| 30 upload sessions over the judging week | ~$32 |
| Keep warm 12 h on 14 Dec (`min_containers=1` from a scheduled function, then back to 0) | ~$51 |
| Build and test before the deadline: ~3 h of GPU | ~$13 |
| **Proposed cap (workspace budget)** | **$100** |
| 24/7 warm, 14–20 Dec (for comparison, rejected) | $721 |

- On A100 80 GB every line is about 37% cheaper.
- The plan's demo line says "≤$30 (HF credit)" (ECG plan §8 budget). That only works if the GPU sits on HF. With Modal it is a Modal line, so tell Alp.
- Stored outputs for the gallery cost one batch run, which can come out of the final eval run [inf].

**Keep-warm practice.** No container runs warm unless someone asks for it.
- The status pill tells the visitor the model is starting. The gallery works meanwhile.
- If the HF credit should pay instead, the same front end can point at an HF Inference Endpoint (A100, scale-to-zero), because only `ECG_ENDPOINT` changes.

## 5. Demo UX research

**Existing ECG demos (measured on 8 Dec via the HF API):**
- **PULSE-7B** Spaces `paralym/PULSE-7B` (RUNTIME_ERROR) and `aidhlab/PULSE-7B` (CONFIG_ERROR, `zero-a10g`). Both last changed Dec 2024. The best-known ECG-image MLLM has no working demo.
  - Its `app.py` logs conversations and votes and uploads them to a dataset repo (`LOG_REPO`). That is a privacy anti-pattern for medical images.
- `Agusbs98/automatic-ecg-diagnosis` and `yasserrmd/ECGAssistant`: RUNTIME_ERROR.
- `fmenegui/image-based-emergency-ecg-prediction`: a fetched page summary (not opened in a browser) says each request needs an HF token. Unconfirmed.
- `MHkhan50/ecg-superclass-check` (RUNNING, static, created 1 Dec 2026) is a good pattern:
  - "Research demo"; "sets a record aside when the model's confidence is below 0.8";
  - "runs in your browser with ONNX Runtime Web; the ECG you load is not sent anywhere";
  - "Example records are checked against the PyTorch model's output";
  - "**Not a medical device.** Outputs are model scores against dataset labels, not diagnoses."
  - It is a signal model on CSVs, not images, so it is not a competitor for our task.

**Not covered.** I did not review well-made VLM demo Spaces in general, nor PhysioNet Challenge 2024 entries for demos. The principles below come from the ECG Spaces above, the competition pages and common practice [inf].

**Principles the prototype follows:**
1. **The tool is the hero.** The first screen is the ECG sheet and the examples, not marketing.
2. **Side by side, same image, same question.**
   - The rows are questions; the columns are base, ours and the reference.
   - The base model writes in graphite and ours in "ballpoint blue", like a reader annotating a tracing.
   - A miss gets a wavy plum underline and a verdict ("Off by 16 bpm", "Differs from reference"). Rate uses the eval's ±10 bpm tolerance.
3. **Honest gallery.**
   - Fold 10 only, a fixed seeded sample, each item labelled with its `ecg_id`.
   - It includes at least one miss by our model (the mock includes one: AFIB read as STACH on a phone photo) and one unreadable photo.
4. **Uncertainty only from the model.**
   - Top-3 option probabilities come from the answer token's log-probs and are labelled as such. They appear only when the backend can read them, which needs single-token options (`option_probs()` in the sketch returns `None` otherwise).
   - Nothing appears when they are absent.
   - "Can't read this image" comes with retake tips (flat, even light, whole sheet), and only if the training data teaches the answer.
5. **The rationale is folded under "Why"**, so the answer stays primary. Our rationales are template-built from labels and measured numbers (ECG plan §3), so they can be shown as they are.
6. **Status and failure states are explicit:**
   - "Mock data: no model connected";
   - "Model ready";
   - "Model starting on a GPU. The first answer takes a few minutes";
   - "Model offline. Stored example outputs still work."
   - Each request shows a seconds counter.
7. **Privacy at the point of upload.**
   - "Your image goes to a GPU server for this one request and is not stored or logged. Crop out names, dates of birth and record numbers before you upload."
   - This also admits that the hosted demo is not local-first, though the model is.
8. **Phone first.**
   - A "Take a photo" button shows on touch devices only (`capture="environment"`).
   - Drag, drop and paste work, and large photos are downscaled to 2,048 px client-side.
   - On phones the table becomes one card per question.
9. **No lead or strip highlight.** Nothing in the model outputs a location, so drawing one would be fabricated.

## 6. Writeup page structure (proposal; the text is Ahmet's and Alp's)

1. **Title and one-paragraph summary.**
   - What the model does.
   - The headline before/after on the single-label test (with n and CI).
   - Links: demo, model, dataset, code, X post.
   - `Team lead: @alpozaydin`.
2. **Try it.** The demo panel, embedded at the top. Same page.
3. **Why this task.** Paper and phone-photo ECGs in practice. Signal models cannot read photos, and general VLMs answer confidently while near chance. The measured base table: rhythm 28–37%, diagnosis 21–28%.
4. **Data.**
   - PTB-XL → ecg-image-kit renders: clean and photo styles, the patient-wise fold split, no label text on the images.
   - The rhythm-label cleaning and the PTB-XL+ HR cross-check.
   - Figure: a strip of 6 sample renders.
5. **Method.**
   - Halo SFT LoRA on Glimmer: config, rank, LR, rows, steps, seed.
   - Optional offline GRPO with the White Circle wording policies.
   - Modal B200 hours.
6. **Results.**
   - Before/after table: rhythm acc and macro-F1, superclass acc and macro-F1, multi-label F1/AUC, HR MAE and % within ±10 bpm. Base vs ours, 3 seeds.
   - Fresh-generator items as a second column.
   - Per-class confusion matrices, base vs ours side by side.
   - **Robustness ladder:** clean → mild photo → harsh photo → our own phone photos, one line per model.
   - **Ablations:** resolution (1,240 vs 4,032 tokens), all-linear vs language-only LoRA, general-data share, text-masked images.
   - **General-ability table**: IFEval, MMLU-Pro subset, GSM8K/MATH-500, BFCL subset, MMMU subset, base vs ours with deltas and CI (Ege's harness).
   - **PULSE-7B reference** on the same test set, clearly marked as reference only.
7. **Real use: we printed it and took photos.** n photos, phones, lighting, results and failure examples. This answers "real applications you tried".
8. **Limits and safety.** Not for clinical use. One hospital, 1990s devices. Known label noise. The image goes to a server in the hosted demo. What the White Circle policies do and do not cover.
9. **Reproduce.** The eval command, the training command and the generator command, with the expected minutes and GPU.
10. **Third-party materials with versions.** Muse Glimmer 30B @1297fd7, PTB-XL 1.0.3, PTB-XL+ 1.0.1, ecg-image-kit @commit, PULSE-7B (reference), Halo @base_commit.
11. **Platforms used.**
    - Modal: training hours on B200, eval runs, render containers, the demo backend (GPU type, hours, $).
    - HF: models, datasets, Space.
    - OpenRouter: base baseline, $2.20 measured.
    - White Circle: reward, if used.
    - Nebius and Lovable: if used.
12. **Team.** Names and roles.

The figures are plain charts in one consistent palette. Base is graphite and ours is blue, matching the demo.

## 7. The prototype (built 8 Dec)

**Where:** `research/07-demo/`. Working copy also in the scratchpad (`07-demo-work/`), see the iCloud note below.

**Run it:**
```
cd research/07-demo && python3 -m http.server 8765
# http://127.0.0.1:8765/                  mock mode
# ?endpoint=https://...                   live mode (on a static Space: variable ECG_ENDPOINT)
# ?state=empty|waking|result|unreadable|down&example=<id>   force a state, for screenshots only
```
Gradio variant (mock): `pip install "gradio>=5,<7" requests pillow && python space_gradio/app.py`.

**Static page** (`index.html`, `style.css`, `app.js`, no build step):
- Upload (a real button, keyboard reachable), camera on touch devices, drag, drop and paste.
- A gallery of six synthetic placeholder sheets: three clean, two phone-photo-style, one with glare and cropping.
- **A gallery click shows that example's stored answers at once, with no backend call.** Only uploads use the model.
- The comparison table with verdicts, top-3 option probabilities and "Why" rationales.
- The unreadable state, status pill (mock / asleep / starting / ready / offline), the waking counter, the mock stamp, the disclaimer, the privacy line and an about section.
- It loads `contract/stored_outputs.json` (real outputs, once they exist) and falls back to `contract/mock_responses.json`.

**Shared contract.** `contract/schema.md`, including the health / wake / read endpoints and the 503 retry, plus `contract/mock_responses.json`. Every value is marked `mock: true`, and the page stamps "Mock data, not model output".

**Tested through the real interaction paths** (measured: headless Chrome driven over CDP, `scratchpad/scripts-demo/cdp_flows.mjs`):
- **Mock mode.** An example click shows its stored answers with the stamp. Upload, then Read, gives the wait state and then the canned answer with "Mock mode shows the same canned answer for any upload."
- **Live mode against a local stub** (`scripts-demo/stub_backend.py`, serves only mock data, 12 s simulated boot):
  - On page load the status reads "asleep" and the stub gets no wake call.
  - Choosing a file sends `/v1/wake` and the status becomes "starting".
  - Read gets two 503s, retries, then gets 200. The status becomes "ready" and the table renders.
  - The stub log shows exactly 1 wake, 2 × 503 and 1 × 200.
- **Backend unreachable.** The status reads "Model offline. The examples still show their stored answers." Example clicks still render. An upload read shows the offline message.
- **Keyboard.** The upload button takes focus.
- The Gradio app runs in mock mode on gradio 6.33.0 (measured). All six gallery handlers return a stamped table. A scripted example click and Read produce `screenshots/gradio-result.png`. On a 503 it retries until `ECG_TIMEOUT_S`.

**Modal backend sketch.** `modal_backend/serve_ecg_reader.py`. **Never deployed, never run.** It lists five open checks at the top: LoRA serving, the eval's serving flags (reasoning parser), the eval prompts, preprocessing, and Modal parameter names.

**Placeholder images.** `tools/make_placeholder_ecgs.py` draws Gaussian beats on a 25 mm/s grid, with no rate or diagnosis text.
- They are not PTB-XL and not ecg-image-kit renders.
- Mock answers come from `tools/make_mock_responses.py`.

**Screenshots** (`screenshots/`):
- `v3-desktop-*`: forced states (empty, result, unreadable, waking).
- `v3-phone390-*`: the same at a true 390 px width, inside an iframe. Headless Chrome will not go below 500 px (measured).
- `v3-flow-*`: the real click paths above (mock example, mock upload, live cold / starting / result, dead example / upload).
- `gradio-empty.png`, `gradio-result.png`.
- The earlier `v1-*` and `v2-*` shots were evicted by iCloud (see below). They may not open. The `v3-*` shots supersede them.

**Critique and what changed, v1 → v3:**
- "Reading… 0 s" showed in every state, because `display:flex` overrode `hidden`. Fixed with a global `[hidden]` rule.
- Five probability rows outweighed the answer. Now the top 3 show, with thin bars and a source line.
- Intervals were set larger than the main answers. They are now smaller.
- "Mock data" became "Mock data, not model output".
- The mobile layout overflowed: a `1fr` column took the scroll row's min-content. Fixed with `minmax(0,1fr)`.
- "Drop a photo" made no sense on phones. It now reads "Add a photo of a 12-lead ECG".
- Gradio dark mode made the disclaimer and the reference column unreadable. Fixed with explicit light colours in the reading panel.
- After review:
  - page views no longer wake the GPU;
  - examples no longer need Read or a backend;
  - "offline" is now true for examples;
  - the upload control is a focusable button;
  - ", and" was removed from the page copy;
  - the probability helper no longer guesses.

**Visual direction.** The ECG grid paper is the one signature element: the drop zone *is* a sheet.
- Text and traces are blue-black ink. The base model's answers are graphite and ours are ballpoint blue. Plum marks "differs" and the mock stamp.
- Type is Atkinson Hyperlegible Next (designed for legibility), with its Mono cut for measured numbers only.
- There are no cards, gradients or uppercase eyebrows.

**Still to do, after the gate:**
- Swap in the real fold-10 renders and their `ecg_id`s.
- Write `contract/stored_outputs.json` from the final adapter.
- Import the eval prompts.
- Add the writeup sections below the demo on the same page.
- Run a screen-reader pass.

**iCloud note (8 Dec, about 02:10).**
- `~/Desktop` is iCloud-synced and the disk was 97% full (16 GiB free, measured).
- macOS evicted most files under `halo-competition/` to "dataless" placeholders, other agents' outputs included. Reads failed with "Resource deadlock avoided", and `brctl download` brought back only a few.
- I rebuilt this folder from the scratchpad copy.
- Keep a non-Desktop copy of anything important, or free disk space.

## 8. Risks and open questions

1. **LoRA serving on vLLM for Glimmer is unverified** (§3). Plan B: merged weights, or OpenRouter for the base side.
2. **Cold start is an estimate.** If it exceeds about 4 min, enable Modal GPU memory snapshots (not researched here), or keep warm in the windows judges are likely to use.
3. **Whether the HF account can host the Space.** Static needs no plan; Gradio needs PRO; ZeroGPU needs an account older than 30 days.
4. **Post-cutoff edits.** The rules are ambiguous (§1). Freeze before the cutoff.
5. **The public endpoint can be abused.** Mitigations: fixed prompts, a 4 MB cap, a per-IP limit, `max_containers=1` and the workspace budget. Static Space variables are readable client-side, so do not rely on a secret there.
6. **Real photo datasets.** The ECG-Image-Database licence was not found (paper arXiv 2409.16612 does not state it), and its 977 PTB-XL records may overlap our training folds. Do not use it until both are checked.
7. **Medical framing.** No organizer rule restricts medical topics (`sources/discord.md` §7). The disclaimer and the White Circle wording policies are our own safeguards.

## 9. Sources
- Notion guide pages (How to submit, Post-training, Best-use, HuggingFace, Lovable, Meta), fetched 8 Dec 2026 via `whitecircle.notion.site/api/v3/loadPageChunk`.
- Halo clone, `competition` branch: `AGENTS.md` §Post-training tracks, §The writeup, §Before the final submission; `competition/submission.yaml` §5–7; `agent-docs/models/muse-glimmer.md`.
- Team files: `CONTEXT.md`, `ANALYSIS-2026-12-07.md`, `plans/TRACK-ECG-PLAN.md` §2, §4, §8, §9, `sources/discord.md`.
- HF docs: [spaces-zerogpu](https://huggingface.co/docs/hub/spaces-zerogpu), [spaces-gpus](https://huggingface.co/docs/hub/spaces-gpus), [spaces-overview](https://huggingface.co/docs/hub/spaces-overview), [inference-endpoints pricing](https://huggingface.co/docs/inference-endpoints/pricing).
- Modal: [pricing](https://modal.com/pricing), [vLLM example](https://modal.com/docs/examples/vllm_inference), [cold start](https://modal.com/docs/guide/cold-start), [scaling](https://modal.com/docs/guide/scale).
- OpenRouter: [meta/muse-glimmer-30b](https://openrouter.ai/meta/muse-glimmer-30b).
- HF API (measured 8 Dec): model list for "Muse-Glimmer-30B", `meta-models/Muse-Glimmer-30B` metadata, and the status of the Spaces `paralym/PULSE-7B`, `aidhlab/PULSE-7B`, `Agusbs98/automatic-ecg-diagnosis`, `yasserrmd/ECGAssistant`, `MHkhan50/ecg-superclass-check`; `paralym/PULSE-7B/app.py`.
- PULSE: [arXiv 2410.19008](https://arxiv.org/abs/2410.19008), [project page](https://aimedlab.github.io/PULSE).
- ECG-Image-Database: [arXiv 2409.16612](https://arxiv.org/abs/2409.16612).
