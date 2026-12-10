# ecg-read/v0: the one response contract

Shared by the static page (`../index.html` via `../app.js`), the Gradio skeleton
(`../space_gradio/app.py`) and the Modal backend sketch (`../modal_backend/serve_ecg_reader.py`).
It will change after the 9 Dec gate (label set, interval fields). Change it here first.

## Endpoints (Modal, behind one small CPU FastAPI app; never the raw vLLM API)
- `GET  {ENDPOINT}/v1/health` → `{"status": "warm" | "cold", "models": ["base", "ecg"], "revision": "<adapter sha>"}`.
  Never wakes the GPU (reads a small state record the GPU container writes).
- `POST {ENDPOINT}/v1/wake` → `{"status": "starting" | "warm"}`. Called on intent only: the visitor chose a file.
- `POST {ENDPOINT}/v1/read` with `{"image_b64": "<jpeg/png base64, <= 4 MB>", "models": ["base", "ecg"]}`
  → `200 ReadResponse` when warm, or `503 {"status": "starting", "retry_after_s": 10}` while the GPU boots
  (the page keeps its "starting" state and retries; this also stays under the web endpoint's request time limit).
- Gallery items never call the backend: their outputs are stored in the page's JSON.

## ReadResponse
```jsonc
{
  "schema": "ecg-read/v0",
  "mock": false,                       // true for anything not produced by the real model; UI stamps it
  "stored": null,                      // or {"generated_at": "2026-12-12T18:00Z", "adapter_revision": "<sha>"} for gallery outputs
  "models": {
    "base": ModelRead,                 // meta-models/Muse-Glimmer-30B, same prompt, same sampling
    "ecg":  ModelRead                  // same base + our LoRA
  },
  "reference": null                    // gallery items only: {"rhythm": "SR", "rate_bpm": 72, "superclass": "NORM", "source": "PTB-XL 1.0.3 / PTB-XL+ 1.0.1", "ecg_id": 12345}
}
```

## ModelRead
```jsonc
{
  "model_id": "meta-models/Muse-Glimmer-30B",          // or "<hf-user>/glimmer-ecg-lora@<sha>"
  "latency_ms": 3120,                                    // wall time for all questions of this model
  "readable": true,                                      // false only if the model answered UNREADABLE
  "answers": {
    "rhythm":     {"answer": "SR",   "rationale": "...", "raw": "<full text>", "option_probs": {"SR": 0.91, "AFIB": 0.04, "STACH": 0.03, "SBRAD": 0.02} | null},
    "rate_bpm":   {"answer": 72,     "rationale": "...", "raw": "...", "option_probs": null},
    "superclass": {"answer": "NORM", "rationale": "...", "raw": "...", "option_probs": {...} | null},
    "intervals":  null | {"pr_ms": 160, "qrs_ms": 92, "qt_ms": 380, "axis_deg": 45}
  }
}
```

Rules
- One question per call, the same prompts and serving flags as the eval (`Answer: X` at the end). The backend
  parses `Answer:`; if it cannot, `answer` is `null` and `raw` holds the text. The UI shows "No parseable answer".
- `option_probs` is filled only when every option is a single token at the position right after `Answer:`
  (true for MCQ letters, probably not for `STACH`/`SBRAD` as words). Read from vLLM `top_logprobs`, renormalised
  over the options. Otherwise `null` and the UI shows no bars. Ask Alp which answer format the eval uses.
- `UNREADABLE` is a valid answer only if the training data teaches it. Until then the UI never claims it.
- No confidence %, heat map or lead highlight unless the model actually outputs it.
- Uploads are not stored or logged (no image bytes in logs, no dataset push).
