# inek3/ege: Ege's deliverables and research (owner: @egemertbalcik)

Branch `ege/research`, from `work@524a49a6`. Nothing in Alp's folders (`inek3/ecg/`, `inek3/modal/`) is changed on this branch. The only change outside `inek3/ege/` is Ege's acknowledgment line in `competition/SUBMISSION.md`. Proposed changes to Alp's code are patch files.

**Status in one line:** everything here was built and tested on CPU, against stub servers, or in Linux containers. **Nothing has run on a GPU, on Modal or on a real vLLM yet.**

**Round 3 (8 Dec evening, branch `ege/round3`):** why the pilot forgets, ECG-side fixes, jury-rerun blockers and a review of FT-PIPELINE/TASKS: [`research/round3/README.md`](research/round3/README.md). Harness and demo fixes from it are applied on that branch.

**Round 4 (9 Dec, branch `ege/round4`, on top of `ege/round3`):** after the R/M replay test and arm A: why M lost ECG accuracy, the forced answer route, rate-consistent rhythm labels, abstain rows, the full-run plan, the lead metric and literature baselines, with a five-patch chain for `work` (CPU-tested): [`research/round4/README.md`](research/round4/README.md).

## Ege's three deliverables

| Folder | What | State |
|---|---|---|
| [`fresh-items/`](fresh-items/README.md) | The one-command generator the jury runs to make new held-out ECG items: `bash inek3/ecg/fresh.sh <seed> <n> <outdir>`, delivered as `patches/0002` (new files only) plus `patches/0001` (render seeding fix for `render.py`). It imports Alp's own `build_row` / `build_question`, so rows are in the exact training format. | 39 tests pass with both patches on 524a49a6. On Linux the images are byte-identical across `python:3.11-slim` and `python:3.12-slim`, both locks and 1, 4 or all workers. Not yet run inside the Halo image or scored by a real model. |
| [`general-eval/`](general-eval/README.md) | Base vs LoRA check on the jury's four categories (instruction following, knowledge, math, tool use) plus a vision guard. Two effort legs: unset (= template default `high`) and `low`. Pre-registered decision rule in `geneval/decision.py` (frozen 8 Dec). One-command Modal runner `modal_geneval.py`. Self-replay general-mix generator. | 69 passed / 3 skipped. A full-size stub run (161k requests) caught both planted drops. First GPU step: `--tier quick --limit 20`. |
| [`demo/`](demo/README.md) | A static HF Space (demo and writeup skeleton on one page) with a Modal backend (vLLM, base + LoRA, wake on intent, cost cap). The request is byte-identical to the eval's; answers are parsed with Alp's `parse_answer`. | 37/37 tests. Never deployed. Model-size gallery images and most screenshots are left out (regenerate with `tools/build_gallery.py`). |

## Research

| File | What |
|---|---|
| [`research/summary.md`](research/summary.md) | Round-2 summary: readiness, decisions, fixes, first GPU session |
| [`research/fixes-for-alp.md`](research/fixes-for-alp.md) | Findings on `inek3/ecg` and `inek3/modal`, re-checked at 524a49a6 (A1–A14) |
| [`research/serving.md`](research/serving.md) + [`research/serving-code/`](research/serving-code/) | How Glimmer is served and queried on vLLM 0.32.0 (the Halo vLLM image): serve line, request bodies, reasoning and logprob parsing, image sizes, LoRA. `glimmer_serving.py` request builder and `stub_server.py` (37/37 tests running Alp's `predict.py` against the stub) |
| [`research/jury-rules.md`](research/jury-rules.md) | How the jury evaluates an ft submission, from primary sources (Halo `competition` branch, Notion guide, Terms, Discord), with conflicts C1–C9 |
| [`research/round1/`](research/round1/) | Round-1 reports from the morning of 8 Dec: data (01), rendering (02), question generator (03), training (04), White Circle + submission (05), general eval (06), demo (07), plus code for 01, 02, 04 and 05. **Superseded where round 2 disagrees**; see the banner in `round1/SUMMARY-round1.md` |
| [`research/agent-brief-common.md`](research/agent-brief-common.md) | The common brief the round-2 agents worked under (rules, evidence tags) |

## Licences of included material
- PTB-XL 1.0.3 and PTB-XL+ 1.0.1: CC BY 4.0 (gallery renders, data manifests).
- ecg-image-kit: BSD-3 (pinned 27b90f5; fetched at run time, not vendored).
- Benchmarks are downloaded at pinned revisions at run time, not committed.
