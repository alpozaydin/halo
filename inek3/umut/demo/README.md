# Live ECG reader (Umut's side, Dec 13 2026)

One address on Modal that serves a page and runs the shipped adapter behind it. A visitor photographs or uploads an
ECG image; base Glimmer and our adapter both read it with the eval's own request; the page shows the adapter's
reading, the measurements it wrote first and the base model's reading next to it. Eight test ECGs with their
recorded answers open without a GPU.

| File | What it is |
|---|---|
| `web/index.html`, `web/style.css`, `web/app.js` | The page. No build step, no dependency, system fonts. |
| `modal_app.py` | The Modal app: `Reader` (GPU, vLLM with base and LoRA) and `web` (page and API). |
| `dev_server.py` | A local stand-in with a fake API, standard library only, for looking at the page. |

What is reused, unchanged, from `inek3/ege/demo/`: `backend/ecg_demo_core.py` (request body, parsers, cost ledger,
HTTP API), `upload.js`, `contract/stored_outputs.json` and the gallery images. The model server starts with the
launch line of `inek3/ecg/serve.sh`.

## Run

```bash
python3 inek3/umut/demo/dev_server.py                                  # the page with a fake API, no GPU
MODAL_PROFILE=<workspace> modal run inek3/umut/demo/modal_app.py::check   # one GPU boot: cold start, stored test ECGs
MODAL_PROFILE=<workspace> modal deploy inek3/umut/demo/modal_app.py       # https://<workspace>--ecg-reader.modal.run
```

`check` sends the eight stored test images through the live path. Every answer has to equal the one the fold-10 test
run recorded for the same file. `ECG_DEMO_GPU` picks the GPU (default A100-80GB, the cheapest the model fits on; the test run used a B200), and
`ECG_GPU_HOURS_PER_DAY` sets the daily cap (default 1, Alp's decision of Dec 13).

## Limits a visitor should know

- Research only, not a medical device. The page says so above the upload.
- Phone photos are the model's weakest input: on 93 real photos it read the heart rate too high 96% of the time.
- The model answers directly, as in the evaluation. There is no reasoning text to show. The page shows the answer
  as written, with the four measurement lines the model writes before its yes and no lines.
- Uploads are sent to the model in memory and are not stored.
