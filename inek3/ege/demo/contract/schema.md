# ecg-read/v1: the demo's request and response contract

Replaces round 1's `ecg-read/v0` (kept as `schema-v0-round1.md`: three questions, `Answer: X`, option probabilities).
Built on the team's answer format (`inek3/ecg/report.py`) and r2-serving's CONTRACT v3 (`supervision/agent-notes/r2-serving.md`).

## 1. What the GPU receives (the eval's request for one image)

| Part | Value | Source |
|---|---|---|
| Server | `glimmer_serving.serve_argv(halo_dir, lora_path, chat_template=<inek3/ecg/muse-glimmer-ecg-route.jinja>)` in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `VLLM_SERVER_DEV_MODE=0`. The route template is the eval's (`inek3/ecg/serve.sh`); Halo's ignores `answer_route` | CONTRACT items 1-2; D14 |
| Model names | `glimmer-base` (base) and `ecg-lora` (base + our LoRA), one server. The only body field that differs from the eval's (serve.sh names them `base`, `ecg`); it routes, it is not in the prompt | CONTRACT item 2 |
| Messages | one user turn: `predict._image_part(jpeg)`, then `report.build_question(with_heart_rate, with_measurements=True)` (format (b): measurement lines first, heart rate among them). **No system message** | build_dataset.build_row; CONTRACT item 15 |
| Decoding | `temperature 0`, `max_tokens 1536`, `seed 0` (run_eval's first seed), `chat_template_kwargs: {"reasoning_effort": "low", "answer_route": "user"}` (forced answer channel, no reasoning turn) | predict.main `ask()` under run_eval's defaults |
| Probabilities | `logprobs: true, top_logprobs: 20`; P(yes) by `predict.resolve_statement_probs` | predict.main |
| Image | `gs.prepare_image(raw, fit=...)`: a 2016x1568 JPEG passes byte for byte (gallery, as predict sends the row's file); anything else is EXIF-rotated, padded on white (`fit="pad"`, default for uploads) or stretched (`"stretch"`), LANCZOS to 2016x1568, JPEG q92 | CONTRACT item 9; render.py:74-79 |
| Switches | `with_heart_rate` and `with_measurements` (default on) must equal the adapter's training rows (`build_dataset.py --heart-rates`, `--measurement-lines`) | build_dataset.py |

The code that sends it: `backend/ecg_demo_core.request_body()`. `backend/tests/test_eval_request.py` runs run_eval and
predict on a format (b) row with the HTTP post captured and checks the two bodies are equal but `model`.
`contract_sha` (first 12 hex of sha256 over the body without image and model, with the question) is shown on the page
and in `/v1/health`.

## 2. Endpoints (Modal CPU app `api`; the vLLM port is never exposed)

- `GET /v1/health` -> `{"schema", "status": "cold"|"starting"|"warm"|"resting", "models": ["base","ecg"], "request": RequestSummary, "limits": {...}}`. Reads the shared state only; never wakes the GPU.
- `POST /v1/wake` -> `{"status": "starting"|"warm"}` (200) or `{"status": "resting"}` (429, daily cap reached). Sent when a visitor chooses a file.
- `POST /v1/read` with `{"image_b64": "<JPEG/PNG, base64 or data URL, <= 8 MB>"}` ->
  - `200 ReadResponse`;
  - `503 {"status": "starting", "retry_after_s": 10}` while the GPU boots (the page retries; no request waits through the boot, so the 150 s web limit never bites);
  - `422 {"status": "bad_image"}`, `429 {"status": "limited"|"resting"}`, `502 {"status": "error"}`.
- CORS: `https://*.hf.space`, `https://*.huggingface.co` (+ localhost for testing).
- Gallery items never call the backend: their responses are stored in the page's JSON.

## 3. ReadResponse

```jsonc
{
  "schema": "ecg-read/v1",
  "mock": false,              // true for anything not produced by the real model; the page stamps it
  "stored": null,             // gallery: {"generated_at": "2026-12-12T18:00Z", "adapter": "<hub id>@<sha>", "gpu": "H100", "source": "modal Reader"}
  "request": RequestSummary,  // reasoning_effort, answer_route, temperature, max_tokens, seed, top_logprobs, image_size, with_heart_rate, with_measurements, system_message: null, question, contract_sha, base_model, adapter
  "models": {"base": ModelRead, "ecg": ModelRead},
  "reference": null           // gallery: {"rhythms": ["SR"], "superclasses": ["CD","MI"], "heart_rate": 56,
                              //   "measurements": {"p_waves": "present", "qrs_duration_ms": 126, "qrs_axis_deg": -41},
                              //   "ecg_id": 5826, "variant": "photo", "source": "..."}; measurements are 12SL's
                              //   (PTB-XL+), rounded as report.measurement_lines rounds them
}
```

## 4. ModelRead (every field comes from the eval's parsers)

```jsonc
{
  "served_name": "ecg-lora",
  "latency_ms": 1180,
  "finish_reason": "stop", "truncated": false,
  "complete": true,             // report.ParsedRead.complete: all nine lines and a valid \boxed{}
  "abstained": false,           // parse_answer: the answer is an "Unreadable: <cause>" line
  "abstain_line": null,         // when abstained: that line as the model wrote it ("Unreadable: no 12-lead ECG is
                                // visible in this image."), found with report.py's abstention pattern; else null
  "statements": {"SR": {"answer": true, "p_yes": 0.9107}, ...},
                                // nine, in report.STATEMENTS order; answer = parse_answer (null if the line is
                                // missing); p_yes = predict.resolve_statement_probs (null if not found)
  "heart_rate": 59.0,           // parse_answer; null if absent or not asked
  "measurements": {"heart_rate_bpm": 59.0, "p_waves": "present", "qrs_duration_ms": 96.0, "qrs_axis_deg": -30.0},
                                // format (b) lines; heart rate from parse_answer, the other three from
                                // ecg_demo_core.parse_measurements (report.py has no reader for them); null if missing
  "boxed": ["CD", "MI"],        // parse_answer's set, in SUPERCLASSES order; null if missing or holding an unknown label
  "content": "SR: yes\n...",    // message.content (the to=user answer), shown under "Raw answer"
  "reasoning": null,            // message.reasoning: always null under the forced route (a reasoning turn fails the read)
  "usage": {...}
}
```

## 5. Rules the page follows
- Rows follow the answer's order: Measurements (heart rate, P waves, QRS duration, QRS axis), Rhythm, Diagnostic
  class, then the boxed set and the time. With `with_measurements` false the measurement group is not shown and the
  heart rate sits with the summary lines, as in format (a).
- Reference labels are sets. The rhythm set can be empty (PTB-XL records with no rhythm statement); superclasses hold
  one or more. A statement "matches" when the model's yes/no equals membership in the reference set.
- Heart rate is marked as a miss when it is off by more than 5 bpm or 10% of the reference, whichever is larger (the
  IEC 60601-2-27 tolerance the team's cards use). P waves are marked when they differ. QRS duration and axis show
  "off by N" only: no tolerance has been agreed for them.
- Abstention: the adapter was trained to answer one `Unreadable: <cause>` line and an empty box
  (`report.ABSTAIN_REASONS`, `build_abstain_answer`); the question never offers it, so only the adapter learned it.
  When `abstained` is true the page shows `abstain_line` verbatim above the table, a dash in that model's cells and
  "the fine-tuned model said the image is unreadable" in the tally. The page never invents an "unreadable" verdict.
- P(yes) bars are the model's own token probabilities, labelled as such. There is no other confidence number.
- Uploads are not stored or logged (vLLM logs no requests by default, `arg_utils.py:3193`; the API logs no bodies).

## 6. Uploads in the browser (`upload.js`, `app.js`)
- Any file the browser can decode is accepted (`accept="image/*"`): JPEG, PNG, WebP, AVIF, GIF or HEIC/HEIF where
  the browser decodes it (Safari). iPhones hand the page a JPEG when it asks for `image/*` [inf, not checked on a
  device]. A HEIC the browser cannot open gets a plain message (open in Safari, or save as JPEG). Not an image, or
  over 25 MB: a plain message, nothing sent.
- The photo is drawn on a canvas (longer side at most 2,400 px, transparent pixels on white) and sent as JPEG q0.92.
  The canvas drops EXIF, so the pixels must already be upright: the page checks once whether the browser turns JPEGs
  by their EXIF Orientation on decode (a 2x1 probe JPEG tagged 6 decodes 1x2); if not, `upload.js` reads the tag and
  turns the pixels itself (`orientationMatrix`, the same eight cases as PIL's `exif_transpose`). The server then pads
  on white to 2016:1568 and resizes (section 1, `fit="pad"`).
- A photo saved upright with no tag can still hold the page on its side (4 of 87 D0 phone photos in fold 9, card
  `2026-12-11-real-paper-probe`). Nothing can detect that from metadata, so the page does not guess: a portrait
  upload shows a hint and a **Turn 90°** button (quarter turns clockwise; the preview is what is sent).
- No automatic straightening or cropping: it would change what the model sees on clean images, which the eval never
  did. See the R10 report for the evidence and the option.
