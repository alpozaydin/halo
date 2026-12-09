# Round 3, agent R (rerun): the general-eval harness and the jury-rerun blockers

> **Note added at push (8 Dec):** the 1,410 / 460 fold-10 split proposed below, and its id lists in `rerun/partB/fold10-split-superseded/`, are superseded. The recommendation is a patient-disjoint split at Alp's ~1,000 eval / ~870 fresh ratio (see `README.md` §3). Patch B5 keeps pilot placeholders (`max_length: 4608`, `test_size: 0.02`); do not run v2 with it verbatim. The harness fixes are applied to `inek3/ege/general-eval` and `inek3/ege/demo/backend` in this branch.

8 Dec 2026, late evening TR. Notes: `supervision/agent-notes/r3-rerun.md`. Work: `inek3/ege/research/round3/rerun/`. Nothing was pushed, posted or launched on Modal. The only network use was reading Modal's docs, one anonymous public-ECR manifest check, a PyPI wheel (Modal 1.6.4, client source only) and HF API metadata for two dataset revisions.

## The answer in 10 lines

1. **Harness fixed in a copy.** `inek3/ege/research/round3/rerun/geneval-v3/` has all five Part A items and agent F's six requests. The test suite gives 104 passed and 3 skipped (the 3 are optional 0.7–1 GB datasets). Apply it with `patches/geneval-v3.diff` (`patch -p1`). It was also applied and tested in the pushed layout, `inek3/ege/general-eval` from `origin/ege/research`: 103 passed, 4 skipped.
2. **Image tag.** `vllm-0.32.0-1.3.0` is the right tag. On 8 Dec both tags pointed at the same image (`sha256:d52223b8…`), so the probe is unaffected. `vllm-0.32.0` floats, so I kept the pin. Alp's other launch fixes are taken.
3. **Stratified `--limit`.** On real data, r2's `--limit 20` covered 4 MMLU subjects (the probe's exact 4), 1 MMLU-Pro category and 1 BFCL category. Now it covers 20, 14 and 8.
4. **Runaways.** A row that hits the length cap or times out now scores 0 for both models. This is a scorer bugfix: margins, verdicts and thresholds are unchanged and tested. Probe IFEval row 3540 is caught, and LoRA IFEval drops from 0.867 to 0.850. The decision report now lists runaways and dropped items.
5. **Cancellation.** I cannot name the cause from local evidence. The last saved state is inside the BFCL part, about 35–50 min in; the stop came then or up to about 10 min later. Three LoRA BFCL requests were still open, probably runaways. Ruled out: the 24 h function timeout, and an in-container error. A local client exit is unlikely `[inf]`. Alp must check `modal app list` and the dashboard.
6. **Part B.** Each blocker has a patch with an owner; Alp owns most of them. One finding matters most: a two-entry dataset mix drops `images` with only a warning, while one dataset with `images: [img]` on ECG rows and `[]` on replay rows keeps them. This was reproduced on CPU with Halo's own corpus code.
7. **Fold 10.** All "about 1,900" unprobed records are already the frozen eval, so no unseen records are left for fresh jury items. Proposed split, by patient: 1,410 frozen eval and 460 fresh. Split by patient because 218 patients have several records.
8. **Offline GRPO on images** refuses `reasoning_effort_field`, so every image prompt renders "Reasoning strength: high". A system message with the effort line renders byte-identical to the kwarg. That is the workaround (checked with jinja2 only).
9. **Demo backend.** It had the same launch bugs. They are fixed in `demo-v3/backend/` (4 CPU tests pass).
10. **Confidence.** High for the harness changes, which are tested on CPU. Medium for the forced-prefix path, which is untested on vLLM (needs a 3-item GPU smoke). Low for the cancellation cause, which is not knowable here.

---

## Part A: Ege's harness (`geneval-v3`)

### A1. Alp's launch fixes, checked against the CONTRACT

| Fix in `runner-launch-fixes.patch` | Verdict | Evidence |
|---|---|---|
| Image `vllm-0.32.0-1.3.0` → `vllm-0.32.0` | **Not taken.** Same bits today; the tag floats. | Anonymous public-ECR HEAD on 8 Dec gave the same digest, `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`, for both tags. `human-docs/installation.md:70-71` says the plain tag tracks the latest release. The repo also has a `vllm-0.32.0-1.2.0` tag, so the floating tag has moved once already. CONTRACT item 1 and `human-docs/modal.md:321` pin `-1.3.0`. The v3 runner keeps the pin and adds `HALO_VLLM_DIGEST`, with `image_ref()` for an optional digest pin. |
| `python` symlink when missing | Taken | `modal_geneval.py` `PYTHON_SYMLINK_CMD`. A test runs it twice in bash and shows it is idempotent. |
| `--break-system-packages` on pip | Taken | The image's system pip refuses installs under PEP 668 (Alp observed this; `modal.md:335` omits the flag). It is harmless on `--target`. |
| CPU `smoke` function | Taken, and it also imports `geneval.forced` | A test builds it with Modal 1.6.4 locally. Building contacts nothing. |
| HALO_DIR / GLIMMER_SERVING_DIR set by hand | Replaced by `geneval/_paths.py` | r2 hard-coded `parents[2]`, which breaks in any other folder. It broke even this copy: `ModuleNotFoundError: glimmer_serving`, and `test_replay`/`test_r2` would skip silently. The resolver tries the environment variable first, then the nearest ancestor. It knows both the research layout and the pushed layout (`inek3/ege/general-eval` next to `inek3/ege/research/serving-code`). The pushed copy at `origin/ege/research` 6df7d7af is identical to `r2-geneval` except the README (`diff -rq`). |

### A2. Stratified `--limit` (`geneval/data.py` `limit_items`, `LIMIT_STRATA`)

- **The bug.** `run.py:107` took `items[:limit]`. `select_subset` returns items grouped by stratum in sorted order (`data.py:59-73`), so the first N items come from the first strata.
- **The fix:**
  - Items are dealt round-robin over the strata. Strata are ordered by `sha256(limit_seed|bench|stratum)`, not alphabetically.
  - Strata: MMLU by subject, MMLU-Pro and BFCL by category, MATH-500 by subject with levels cycling inside each subject, MMMU by subject.
- **Determinism.** The choice depends only on the item list, the bench and `--limit-seed`. It never depends on the model, the sampling seed or `--seed-offset`, so base, LoRA and the noise floor score the same items. A test checks this through `run.main`. `meta.json` records `limit_seed` and the per-stratum counts.
- **"Per seed".** I read this as "the same slice for every sampling seed, plus a separate selection seed". `--limit-seed` picks another slice.
- **Real data** (cached quick subsets; `tests/test_r3.py::test_limit_on_real_quick_subsets`):

| Bench | r2 first 20 | v3 |
|---|---|---|
| MMLU | 4 subjects: abstract_algebra, anatomy, astronomy, business_ethics (the probe's) | 20 subjects |
| MMLU-Pro | 1 category (biology, as in the probe) | 14 categories |
| BFCL | 1 category (`simple`, as in the probe) | all 8, 2 or 3 each |
| MATH-500 | 7 subjects (unstratified hash order) | 7 subjects, 5 levels inside each at limit 35 |

### A3. Runaway detection and scoring (scorer bugfix, rule frozen)

- **Scoring rule.**
  - `finish_reason` `length` or `timeout` scores 0 on every bench, for both models. `score_raw` keeps the scorer's value. Code: `geneval/scorers/__init__.py`, with a dated comment.
  - A finished answer over 32,768 tokens is only flagged (`runaway: true`). Base legitimately used up to 15,765 tokens on MATH-500.
- **Old rows.** Rows written by r2 are re-scored the same way on read (`compare.load_tag` → `apply_runaway_rule`, idempotent).
- **Timeouts.** A read timeout (the server took the request and never finished it) is now its own outcome. Connect and pool timeouts are still retried, because those requests never ran:
  - It is not retried. The retry resent the same seed, so it would loop again.
  - It is not an `error` row. `split_errors` drops error rows from both sides, which would have hidden the runaway.
  - It records `finish_reason: timeout` and scores 0.
  - The client timeout went from 3,600 s to 7,200 s. A 65k-token loop took 1,141 s alone, and runs slower under load.
- **The decision sees them.** These are reporting additions only.
  - A flag "`<bench>`: runaway rows base n, LoRA m" appears, followed by a list of each row.
  - A flag "`<bench>`: k item(s) dropped from the pairing" appears when a seed is missing on either side.
- **Rule discipline (review 12 S1.3).** The margins (3 / 2 pt), `verdict()` and the flag thresholds are unchanged, and a test asserts them. Zeroing a cut-off row is a scorer bugfix, applied to base and LoRA alike. It is not a rule change.
- **On the real probe rows:**
  - LoRA IFEval row 3540, seed 1 (65,413 tokens) goes from 1.0 to 0, so LoRA IFEval moves from 0.867 to 0.850.
  - The flags read "ifeval: runaway rows base 0, LoRA 1" and "bfcl: 2 item(s) dropped".
- **Unchanged r2 behaviour worth knowing.** At `--limit 20`, every category of the decision is NO DATA, because `summarize_category` needs at least 100 items per bench (`stats.py:146-153`). A `--limit` probe can never pass the rule. Alp's category CIs in the probe card were computed outside `decision.py`.
- **Optional caps:**
  - `--runaway-cap N` sends `max_tokens` only where the leg would send none (the jury-default leg). It is off by default for fidelity. If used, take 32,768: under the bugfix a cap at 16,384 can zero legitimate long base answers.
  - `--raw-on-runaway` asks vLLM for `return_token_ids` (`chat_completion/protocol.py:423`, vLLM 0.32). It keeps the first and last 2,000 ids of runaway rows, so F can decode where row 3540's 65k tokens went (the content was only 232 characters).

### A4. Why the run was cancelled at 14:56 UTC

**Measured from the 717 probe rows:**
- **Where it stopped.** Base finished all six text benches. LoRA finished five of them plus 57 of 60 BFCL rows. The missing rows are `simple_53` seeds 0 and 1, and `simple_54` seed 1. Base answered these in about 3 s; the other LoRA BFCL rows took about 1 s and at most 556 tokens. Stages run one after another (`modal_geneval.py:204`), so the last saved state is inside stage 1, the BFCL part of `run base,lora default`.
- **The rows are the last commit, not the moment of the stop.** The Volume is committed every 600 s and at stage ends (`modal_geneval.py:336-343,373`); whether the final `finally` commit ran is unknown. So the stop came at that point or up to about 10 min later, and the job may have moved past BFCL (to ChartQA loading) by then.
- **What it left behind.** The tarball has no `meta.json`, no `runner.json` and no `error` rows. That means a hard stop from outside, not an in-container failure. An in-container failure would have raised and written `runner.json` (`modal_geneval.py:221-225`).
- **How long it ran.** The longest request per bench sums to 1,513 s (IFEval's runaway alone was 1,141 s). Adding loading and startup gives about 35–50 minutes. That agrees with Alp's $5 at $7.49/h (about 40 min).
- **What it was doing.** The default leg sends no `max_tokens`, so a LoRA loop runs to 65,536 tokens minus the prompt. `[hypothesis]` The three open BFCL requests were such loops, and the GPU sat on three streams for up to about 19 min before the stop.

**Ruled out:**
- The function timeout. It is 24 h (`modal_geneval.py:343`), against about 40 min of running.
- An exception in the container. There is no `runner.json`; see above.

**Unlikely `[inf]`:** a local client exit. Modal 1.6.4's client, on Ctrl-C or a lost connection in `--detach` mode, only sends `AppClientDisconnect` and prints "The detached App will keep running" (`modal/runner.py:502-529`). It never cancels the function call itself; `FunctionCall.cancel` is a separate API (`_functions.py:2523`). How the server treats each disconnect reason is not in the wheel, so this stays an inference.

**Not ruled out:**
- Someone stopped the app, from the dashboard or with `modal app stop`.
- A workspace spend limit. The team lead caps spend at $45–60 per day (`neon-plan-review/BRIEF.md:44`); whether that is a Modal setting is unknown.
- A platform event that was not retried.

**What Alp runs (free, no GPU):** `modal app list` (state and stop time of `inek3-geneval`), `modal app logs <app-id> | tail -50` (the last stage line), and the dashboard's app page, which says who or what stopped it.

**What v3 changes so the next stop explains itself:**
- Every row carries `t_done`.
- Each 10-minute Volume commit writes `heartbeat.json` (`progress_snapshot`: the stage, the rows per file and the newest row's time).
- Runaways get recorded rather than waited out (A3).

### A5. Agent F's requests (`supervision/agent-notes/r3-forgetting.md`, "Request to agent R")

| F's request | Done in v3 | Note |
|---|---|---|
| 1. Forced channel prefix | `geneval.run --force-prefix {self,user,user_direct}`, in `geneval/forced.py` | Prompt ids come from the same server's `/tokenize` (chat messages, tools and `chat_template_kwargs.reasoning_effort`; vLLM `serve/tokenize/protocol.py`). There is no offline renderer, so the template cannot drift from what the server runs. `max_tokens` is always sent, because vLLM's completions default is **16** (`completion/protocol.py:63`); the default leg sends `max_model_len - prompt`. F's header ids were re-checked against the offline tokenizer. Image items are refused. |
| 2. Routing probe | Text: `--force-prefix route` gives `p_self/p_user/p_tool/p_other` and the raw `top5` per row. ECG images: `forced.chat_route_body/chat_route_probs`. | Fixed after review 17 B1, matching F's review 14 B2 fix. Pieces are read DECODED: `=self` goes to p_self, `=user` to p_user, and any other piece starting with `=` to p_tool. Tool names BPE-merge with `=` (`=get` 61320, `=find` 112202, `=list` 104084, `=default` 183168); the first version read token ids and dropped these into p_other. Route requests are greedy and unfiltered (T 0, top_p 1, top_k -1). The chat variant refuses a row whose first token is not " to". |
| 3. Several adapters | `main --scales 0.5,0.25`: scaled copies are made in-container (`scale_adapter`) and served as `ecg-lora-s050/-s025` with `--max-loras 3`. They run in the same `geneval.run` call, each with its own compare stage. | The decision still judges `lora` only (frozen rule). |
| 4. Runaway cap and raw text | `--runaway-cap`, `--raw-on-runaway`, `reasoning_tail`/`raw_head`/`raw_tail` on runaway rows | See the 32,768 advice in A3. |
| 5. Stratified limit | A2 | |
| 6. Replay changes | `mcq_arc` and `mcq_obqa` sources, in exactly the eval's MCQ format (a test checks this against `mmlu_item`); an exact normalised-stem guard against MMLU and MMLU-Pro; `--keep-nocall-share` | **Licences need a team call.** ARC is CC-BY-SA-4.0; OpenBookQA's card names none. SciQ (CC-BY-NC) is left out. The default mix is unchanged. |

Forced runs write to their own tags (`<model>_<effort>_f<mode>`). They get compare stages and no decision.

Two notes for F:
- To pair forced rows with the 8 Dec chat rows, use `--ids-from /mnt/halo/geneval/pilot123-quick/base_default`. This keeps the same items and the same request seeds.
- A `--limit 60` screen gets NO DATA from `geneval.decision` in every category (the 100-item floor). Use compare's per-bench deltas for screening.

**Other v3 changes:**
- `--reuse-base-from` now refuses a folder whose tier, limit, limit_seed, ids_from, runaway_cap or force_prefix differ. An r2 folder counts as different. This means the 8 Dec base rows can never be paired with a stratified v3 LoRA run by mistake.
- The parquet loaders work offline from the HF cache.

### Tests (all CPU)

| Suite | Result |
|---|---|
| `geneval-v3`, full (`HF_HOME`=cached datasets, `GENEVAL_NET=1`, offline) | **104 passed, 3 skipped** (the skips need `GENEVAL_NET_SLOW`: 0.7–1 GB optional sets) |
| `geneval-v3`, no cache | 81 passed, 26 skipped |
| Pushed layout: `git archive origin/ege/research` (`inek3`, `jinja-templates`, `halo`), then `patch -p1` into `inek3/ege/general-eval` | 103 passed, 4 skipped (the extra skip is the probe-row test; those rows live only in this project). The demo patch there: 4 passed. |
| Original `r2-geneval`, same venv, before any change | 46 passed, 1 failed (jinja2 missing), 25 skipped |
| `tests/test_r3.py` (new) | 35 passed (4 of them real-data cases that need the cache): paths, limit, runaway, client (read timeout vs connect timeout), forced (incl. a BFCL call scored through `score_bfcl`, and BPE-merged tool route pieces), runner, replay, reuse guard, `--ids-from` |
| `demo-v3/backend/tests/test_modal_app_r3.py` (new) | 4 passed. The r2 demo test is still 37/37 (core unchanged). |

Run command:

```
cd inek3/ege/research/round3/rerun/geneval-v3
HF_HOME=<scratchpad>/dl-r2-geneval-hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 GENEVAL_NET=1 NLTK_DATA=<scratchpad>/dl-nltk \
  <scratchpad>/venv-gv3/bin/python -I -m pytest -q -p no:cacheprovider
```

### Review 12 S1.1: the demo backend had the same bugs

`r2-demo/backend/modal_app.py` is identical to the pushed `inek3/ege/demo/backend/modal_app.py`. It had three of the bugs:
- no `python` symlink;
- `pip install modal` without `--break-system-packages` (`:89`);
- source roots `HERE.parents[1]/r2-serving` and `HERE.parents[3]/team-repos/halo-private`, which point at folders that do not exist in the pushed layout. The test shows this.

Its image tag was already the right pin. All three are fixed in `inek3/ege/research/round3/rerun/demo-v3/backend/modal_app.py` (`patches/demo-v3-backend.diff`).

---

## Part B: jury-rerun blockers on Alp's `work` branch (snapshot 524a49a6)

Patches are in `inek3/ege/research/round3/rerun/partB/patches/`. A forked helper did the reading; I re-ran its two test claims myself. With B1–B5 applied by `git apply` to a copy of the snapshot's `inek3/`, `pytest inek3/ecg/tests` gives 35 passed (Alp's 28 plus 7 new; venv-geneval, Python 3.10). Ege's patch 0001 (`r2-generator/patches/0001-render-seed-every-rng.patch`) passes `git apply --check` on the snapshot, and B1–B5 still apply on top of it. Scripts and their outputs are in `partB/`. File:line refers to the snapshot.

| # | Blocker | Fix | Owner | Patch |
|---|---|---|---|---|
| B-1 | `/mnt/halo` paths: `build_dataset.py:57-59,73,87` puts absolute image paths in the conversation, `pilot-lora.yaml:13,42`, and `predict.py:93,96`. The jury reruns from a clean checkout with public data only (`competition/submission.yaml:47-52`). | Export ONE HF dataset with `images: Sequence(Image)`, holding `[jpeg]` on ECG rows and `[]` on replay rows. The image part becomes `{"type": "image"}`. `reasoning_effort` is a non-null string. `tools` is a JSON string or null. Recipe keys: `conversation_field: prompt`, `images_field: images`, `reasoning_effort_field: reasoning_effort`, `tools_field: tools`, and a relative `output_dir`. A Hub dataset cannot be pinned to a commit in Halo's spec (`halo/data/sources/paths.py:80-84`, `loading.py:81`), so publish each version under a new name. | Alp (ECG export); Ege (replay rows already match, `replay.py:359,361`) | B4 `export_hf.py` plus a test; B5 `configs/v2-mix-lora.yaml` (data keys only) |
| B-1a | **Mixed schema (review 12 S1.2).** `corpus.py:146-155` keeps only the columns every entry shares with one type. A lost `images` column only logs a warning (`:207-216`). Only `tools_field` and `reasoning_effort_field` are null-filled (`:167-197`, list at `conversation.py:22`). | The CPU repro (`partB/repro_mixed_schema.py`, Halo's real `corpus.py`/`column_retyping.py`/`render_columns.py`, with torch/trl stubbed) gave four results. **A:** two entries with no `images` on replay drop `images` with a warning only. **B, C, D:** `[]` on replay rows, or one dataset, keep it. **G:** `tools` as a JSON string in one entry and a list in another raises an error. **H:** today's path-in-prompt format loses nothing. Mixing only breaks once images move into a column. | Alp | as B-1 |
| B-2 | Seeds | The pilot ran at seed 42: there is no `seed:` in the yaml, `set_seed(training_config.seed)` is at `run_setup.py:129`, transformers defaults it to 42, and `data_seed` falls back to it (`dataloaders.py:115-116`). B1 states both explicitly. `predict.py:195-208` sends T 0 and no seed. B3 sends `sha256(ecg_id\|variant\|condition\|seed)`. | Alp | B1, B3 |
| B-2a | Resume key: `predict.py:180-183` skips on `(ecg_id, variant, condition)`, so a rerun with another seed or effort into the same file silently does nothing. | Add model, effort, seed and max_tokens to the key. Note that `evaluate.py:60` keys on `(ecg_id, variant)`, so keep one model and one seed per file. | Alp | B3 |
| B-2b | One `eval_command` (`submission.yaml:112`: both models, 3 seeds) | `python -m inek3.ecg.run_eval --model M --seed S --rows <jsonl \| hf:org/name@commit> --out DIR`, with the server from `VLLM_SERVER_URL`. An `hf:` spec without a revision is refused. | Alp | B3 |
| B-3 | **Fresh-item pool.** EVAL-PLAN.md:20-22,44 makes all unprobed fold-10 records the frozen eval, which leaves nothing unseen for the jury's fresh items. | Measured with `partB/fold10_arithmetic.py`: 2,198 records in fold 10, 2,158 eligible. 218 patients have 2 or more eligible records (499 records). No patient crosses folds. The Dec 7 probe holds 286 distinct records (284 eligible). The gallery has 6 records (2 also probed). 1,874 are eligible and unprobed. **Split by patient** (salt `inek3-fold10-v1`, 25% of patients to fresh): frozen eval 1,410 records / 1,244 patients; fresh pool 460 / 415. Gallery and probed records stay out of both. Rare rhythms are thin in the fresh pool (SBRAD 7, STACH 15); 30% gives about 9 and 18 `[estimate]`. The id lists are in `partB/fold10-split/`. `fresh.py:279` hard-codes `only_ecg_ids=None`, so pass the frozen, gallery and probed lists through `--exclude-ecg-ids` (`fresh.py:227`). | Team call (Ege and Alp) | lists only |
| B-3a | "~2,551 SR under 60 bpm" | **Confirmed.** 12SL `HR__Global` gives 2,551 of 16,748 SR records (637 are SBRAD); fold 10 has 261 of 1,674. | (fact) | |
| B-4 | Render determinism | Ege's patch 0001 goes in `render.py:55-58` (sorted `listdir` before the kit import) and `:69` (`_seed_all`). That one place covers `build_dataset.py:143`, `fresh.py:38` and the demo's `build_gallery.py:35`. **Trap:** `render.py:62` returns early if the file already exists, and `image_dir` has no render version (`build_dataset.py:59`). A rebuild into the same `--out` keeps the old images. Build into a new folder. | Alp applies; Ege wrote it | 0001 (`git apply --check` passes) |
| B-5 | Offline GRPO on images refuses `tools_field`, `reasoning_effort_field` and `generate_eval_examples` (`scripts/training/grpo/offline.py:156-166`; `agent-docs/.../grpo/offline.md:45`). | Every image prompt then renders "Reasoning strength: high", while the ECG completions have no reasoning turn. Stage 2 would then reward "answer at once at high", which is the forgetting mechanism trained harder `[inf]`. **Workaround:** put the effort in a system message. The template skips its own line (`jinja:139-157`), and the result is byte-identical for low and high (`partB/effort_in_system_check.py`, plain jinja2, not Halo's image row map). There is no workaround for tools, so tool rows stay in SFT. White Circle reward: it is scored before training (`halo run score-offline-grpo`, `whitecircle.md:167-189`), so the refusal does not touch it. The scorer sends text only (`halo/rewards/samples.py:66-75`), so the image never reaches White Circle. Rewards are stored in the dataset, so the jury's retrain needs no key `[inf]`. The scoring step has no resume. | Alp; effort level from F's design | none (design) |
| B-6 | Manifest and SUBMISSION.md | `submission.yaml` sets only `track`, `base_commit` and `extra.model`. New values from this work: `result.seed: 42`; `result.conditions` (eval seeds 0,1,2, T 0, effort, max_tokens, image size, vLLM image digest); `finetune.eval_command` (the B3 command); `finetune.dataset` (the B4 dataset); `dataset_code` (`build_dataset.py`, `export_hf.py`, `replay.py`). SUBMISSION.md is blank at Team lead `:13`, Best-use tracks `:12` and Branch `:14`. The Acknowledgment has only Alp's line (`:45`). Every committer since `base_commit` adds their own line (`:43`, `AGENTS.md:41-43`), so nobody can fill it for them. | Alp (run, result, finetune); Ahmet (writeup, post); Ege (partner, demo); everyone (their own acknowledgment) | none |
| B-7 | Floating tag at `inek3/modal/ecg_pipeline.py:29` | Pin `-1.3.0` (same digest today). | Alp | B2 |

---

## Ranked fixes

| Rank | Fix | Cost | Risk | How to verify |
|---|---|---|---|---|
| 1 | Apply `geneval-v3.diff` to `inek3/ege/general-eval` (Ege, after he says yes to a push) | $0 | Low; CPU-tested in both layouts | `pytest`: 104 passed here, 103 in the pushed layout. On Modal: `modal run modal_geneval.py::smoke` (CPU, cents). |
| 2 | Alp reads `modal app list` / logs / dashboard for the 8 Dec app | $0 | none | The stopped-by field names the cause. |
| 3 | B4 + B5: one mixed dataset, `images_field`, no `/mnt/halo` | $0 code; the dataset push needs Alp's HF account | Medium: Halo's full loader on the export is untested | `repro_mixed_schema.py` cases J/K pass on CPU. Then a 5-step Halo SFT smoke reads `images` (a GPU run, Alp's call). |
| 4 | Fold-10 split by patient and the fresh-pool lists | $0 | A team call on the 25% share | `fold10_arithmetic.py` output; `fresh.py --exclude-ecg-ids`. |
| 5 | B1/B3 seeds, resume key, `run_eval` | $0 | Low (35 tests pass) | `pytest inek3/ecg/tests` |
| 6 | Effort in a system message for any image GRPO | $0 | Medium: Halo's row map not checked | Render one row through Halo's offline-GRPO row map before Stage 2. |
| 7 | GPU smoke of the forced-prefix path (F's run needs it) | About 15–20 min of B200, $2–3 `[estimate]` | Low | Run on the 8 Dec probe's own items (`--ids-from`), so every forced row has a paid-for chat row with the same id and seed. Check that each forced row's `forced_prompt_tokens - 3` equals the 8 Dec base row's `prompt_tokens` for that id (the rendering is identical). Base `self` rows should score like the 8 Dec base rows. |

Proposed command for item 7 (not run; Claude asks Ege first):

```
modal run --detach modal_geneval.py::main --lora /mnt/halo/checkpoints/ecg-pilot-lora/checkpoint-123 \
  --tier quick --bench gsm8k,bfcl --seeds 1 --efforts default --force-prefix self \
  --ids-from /mnt/halo/geneval/pilot123-quick/base_default --runaway-cap 32768 --run-id smoke-forced-v3
```

That is 20 items × 1 seed × 2 models × 2 benches = 80 requests. `--ids-from` runs exactly the item ids found in a results folder and overrides `--limit`. It is the way to pair new rows with the 8 Dec rows: v3's stratified `--limit` picks different items than the probe did.

A stratified re-probe of the pilot (the same as Alp's run but with v3) needs a new `--run-id` and no `--reuse-base-from`. The reuse guard refuses r2 base rows anyway.

## Open questions and what I could not check

- **Cancellation cause.** It needs Alp's Modal access, and I did not contact Modal.
- **GPU-dependent parts.** Nothing GPU-dependent ran:
  - `/tokenize` plus `/v1/completions` with a LoRA name and token-id prompts;
  - `return_token_ids` in the real response;
  - whether `--max-loras 3` fits B200 memory next to 65k context at 256 sequences. vLLM reserves LoRA slots per `max_loras` `[inf]`, so lower `--max-num-seqs` if startup fails.
- **The image's PEP 668 behaviour.** It is taken from Alp's report; I did not pull the image.
- **A digest reference on Modal.** Whether `modal.Image.from_registry` accepts `tag@sha256:…` is unverified. The digest pin (`GENEVAL_IMAGE_DIGEST`) is opt-in for that reason.
- **Halo loader on the B4 export.** The full loader (tokenizer, collator, image map) and the offline-GRPO row map with a system message are not run. They need the Halo image.
- **Replay licences.** ARC is CC-BY-SA-4.0 and OpenBookQA names none. Needs a team decision before use.
- **The jury's temperature and effort.** Still unknown (r2-rules Q3); v3 keeps the default leg as primary.
- **A rule I did not change.** `summarize_category`'s 100-item floor makes any `--limit` below 100 a NO DATA decision. Changing it would be a rule change, so it stays. Use `--limit` for screening only.
