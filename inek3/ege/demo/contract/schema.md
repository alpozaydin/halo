# ecg-read/v1: the demo's request and response contract

Replaces round 1's `ecg-read/v0` (kept as `schema-v0-round1.md`: three questions, `Answer: X`, option probabilities).
Built on the team's answer format (`inek3/ecg/report.py`) and r2-serving's CONTRACT v3 (`supervision/agent-notes/r2-serving.md`).

## 1. What the GPU receives (identical to the eval; nothing here is retyped)

| Part | Value | Source |
|---|---|---|
| Server | `glimmer_serving.serve_argv(halo_dir, lora_path)` in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `VLLM_SERVER_DEV_MODE=0` | CONTRACT items 1-2 |
| Model names | `glimmer-base` (base) and `ecg-lora` (base + our LoRA), one server | CONTRACT item 2 |
| Messages | one user turn: image part, then `report.build_question(with_heart_rate)`. **No system message** | report.py:34-42; CONTRACT item 15 |
| Decoding | `temperature 0`, `reasoning_effort "low"` (top level), `max_tokens 1536`, no seed (irrelevant at T=0) | `gs.ecg_request`; CONTRACT items 4, 10, 11 |
| Probabilities | `logprobs: true, logprob_token_ids: [916,1537,3318,3775,8628,15580,17313,19690]` | CONTRACT item 7 |
| Image | `gs.prepare_image(raw, fit=...)`: a 2016x1568 JPEG passes byte for byte (gallery, as predict.py:57); anything else is EXIF-rotated, padded on white (`fit="pad"`, default for uploads) or stretched (`"stretch"`), LANCZOS to 2016x1568, JPEG q92 | CONTRACT item 9; render.py:74-79 |
| Switch | `with_heart_rate` must equal the adapter's training rows (`build_dataset.py --heart-rates`) | build_dataset.py:116,131 |

The code that sends it: `backend/ecg_demo_core.request_body()` = `gs.ecg_request(name, jpeg, build_question(hr))`;
`backend/tests/test_demo_backend.py` diffs the two. `contract_sha` (first 12 hex of sha256 over the body without image
and model) is shown on the page and in `/v1/health`, so a reader can match it with the eval's settings.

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
  "request": RequestSummary,  // reasoning_effort, temperature, max_tokens, image_size, with_heart_rate, system_message: null, question, contract_sha, base_model, adapter
  "models": {"base": ModelRead, "ecg": ModelRead},
  "reference": null           // gallery: {"rhythms": ["SR"], "superclasses": ["CD","MI"], "heart_rate": 59, "ecg_id": 5826, "variant": "photo", "source": "..."}
}
```

## 4. ModelRead (every field comes from the eval's parsers)

```jsonc
{
  "served_name": "ecg-lora",
  "latency_ms": 1180,
  "finish_reason": "stop", "truncated": false,
  "complete": true,             // report.ParsedRead.complete: all nine lines and a valid \boxed{}
  "statements": {"SR": {"answer": true, "p_yes": 0.9107}, ...},
                                // nine, in report.STATEMENTS order; answer = parse_answer (null if the line is
                                // missing); p_yes = gs.statement_probs (null if not found)
  "heart_rate": 59.0,           // parse_answer; null if absent or not asked
  "boxed": ["CD", "MI"],        // parse_answer's set, in SUPERCLASSES order; null if missing or holding an unknown label
  "content": "SR: yes\n...",    // message.content (the to=user answer), shown under "Raw answer"
  "reasoning": "...",           // message.reasoning (base reasons at low; the LoRA rows train none)
  "usage": {...}
}
```

## 5. Rules the page follows
- Reference labels are sets. The rhythm set can be empty (PTB-XL records with no rhythm statement); superclasses hold
  one or more. A statement "matches" when the model's yes/no equals membership in the reference set.
- "Hard to read" and "blank page" have no special answer. `report.py` has no abstain option, so the model always
  answers. The page says so and never invents an "unreadable" verdict.
- P(yes) bars are the model's own token probabilities, labelled as such. There is no other confidence number.
- Uploads are not stored or logged (vLLM logs no requests by default, `arg_utils.py:3193`; the API logs no bodies).
