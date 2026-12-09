> Part of `inek3/ege/` (owner: Ege, @egemertbalcik). Written on 8 Dec 2026 by research agents under Ege's direction, supervised by a second agent. Paths in the text such as `research/deep/r2-rules/...` refer to this folder; `team-repos/halo-private` means this repository. Nothing here has run on a GPU unless the text says so.

# r2-rules: how the jury will evaluate an ft-meta submission (inek[3])

Agent `r2-rules`, written Tue 8 Dec 2026, finished 13:13 TR (from `date '+%Y-%m-%d %H:%M TR'`). Earlier clock times in this report and in my notes were my estimates and ran about 1.5 h ahead; the order of events is right. Running notes, with the RULES block other agents read: `supervision/agent-notes/r2-rules.md`.

**Tags.** **[V]** = I read it in a primary source fetched today:
- Notion re-fetch, 8 Dec ~13:35 TR, `scratchpad/dl-r2-notion/*.txt`;
- Terms, `scratchpad/dl-r2-terms/terms.md`;
- the Halo `competition` tip `d1828363`, the same commit as `git ls-remote` today, in `scratchpad/dl-halo-tip/repo`;
- the team repos.

The other tags:
- **[code]**: I read it in Halo code but did not run it.
- **[relayed]**: a Discord statement passed on by the supervisor (`sources/discord.md`, `supervision/discord-updates.md`). I cannot read Discord myself.
- **[inf]**: my inference.
- **UNKNOWN**: no source says.

Notion page names used below: **PT** = Post-training, **HTS** = How to submit, **DFAQ** = the Discord FAQ page on Notion, **BU** = Best-use. `scratchpad` = `/private/tmp/claude-501/s/393081859589/scratchpad`.

Section order: the common brief requires the report to open with Readiness, the round-1 audit, Conflicts and Decisions, so the brief's "Jury checklist" follows them as §A.

---

## Readiness

**Verdict: ready for wave 2 as a rules reference. It is not a guarantee about the jury's private procedures.**
- Every one of the brief's eight questions is answered from a primary source, or marked UNKNOWN with the sources I checked.
- The three items added after review 01 are done.
- Nothing rule-relevant has changed since 7 Dec:
  - the Halo `competition/` folder and AGENTS.md are unchanged since our pinned `e29d6fc`;
  - the Notion pages match the 7 Dec 23:37 copies word for word, apart from link formatting;
  - the Terms are still dated 26 Nov.
- What remains open cannot be settled by reading. It needs an organizer answer on Discord (questions listed in §E) or a GPU run:
  - which time bucket fresh-item generation counts against;
  - the reasoning effort and serving setup of the general check;
  - how near-duplicates are judged on image rows that share one prompt.

Definition of ready, taken from the brief:

| Item | Status |
|---|---|
| Q1 fresh items: who runs the generator, where, limits, interface, "same kind", scoring | Done [V], with two UNKNOWNs: the time bucket and the interface spec |
| Q2 eval command: time per seed, seeds, GPU, network, downloads | Done [V] |
| Q3 general check: set, categories, thresholds, template and reasoning | Categories [V]; thresholds and reasoning effort UNKNOWN; template default `high` [V] |
| Q4 top-5 retrain: what must reproduce, how fast | Done [V]. Image-path answer from code reading, not test-loaded |
| Q5 scoring weights and what they reward; writeup format and host; demo | Done [V] |
| Q6 partner prizes | Done [V], plus relayed WC statements |
| Q7 manifest schema | Done [V], from the full template read |
| Q8 changes since 7 Dec | Done [V]; Discord changes [relayed] |
| Review 01: halo-private vs e29d6fc (files outside `inek3/` and `competition/`, >10 MB, symlinks) | Done [V]: clean |
| Review 01: relative paths or HF `Image` column for SFT and the public dataset | Done [code]: an `images` column with `images_field` on a Hub dataset is a shipped Halo pattern |
| Review 01: reasoning effort in the jury's general check | Answered: UNKNOWN. Default if unset is `high` [V] |

---

## Round-1 claim audit

This covers round-1 claims in my area (jury mechanics, rules, submission) that were tagged estimate, [inf], [relayed] or [not opened], plus untagged rule claims that today's sources change.

| # | Round-1 claim (location) | Tag then | Status now | Evidence |
|---|---|---|---|---|
| 1 | Fresh-item generation falls under the 30-min "everything else" limit (`research/03-question-generator.md:93`, `SUMMARY.md:105`) | [inf] | **Still open** | PT: "The limit for everything except retraining and evaluating the model is 30 minutes". DFAQ: 2 h covers "one run of your eval … grading included". Neither names generation. Keep sizing for ≤30 min. |
| 2 | A jury-runnable generator needs one documented command, public downloads, pinned installs, ≤30 min, writes outside the repo, scored by the unchanged eval command (`03:156-163`) | [inf] | **Mostly confirmed** | Downloads and pinned `pip install` allowed (DFAQ "Can my eval install or download things?"). Sandbox has "general internet access. Downloads only" (PT). "Writes outside the repo" is the `run.command` rule (AGENTS.md:92-94). No interface spec exists: "your own interface" (DFAQ). |
| 3 | "Fresh" = new records, new renders, new wording within the same distribution (`03:466`) | [inf] | **Open; partly conflicts with team code** | The organizer text says only "new eval items of the same kind that nobody has seen" (PT step 2). Alp uses one fixed prompt (`inek3/ecg/report.py:34-42`), so "new wording" is not "the same kind" for his eval. See Conflict C2. |
| 4 | Template pools must be disjoint, or the near-duplicate check flags them (`SUMMARY.md:17`, `03:39`) | [inf] | **Open** | PT step 3 checks training vs eval and fresh items for "exact and near-duplicate overlap". How that works on image rows sharing one prompt is UNKNOWN. Ask (§E). |
| 5 | The top-5 retrain reproduces without calling WC (`05:48`) | [inf] | **Premise corrected** | apsys (8 Dec 04:15 TR, `#support`): AWS supplies `WHITECIRCLE_API_KEY` during the top-5 retrain [relayed]. Publishing the scored GRPO data is still safer: WC verdicts may vary between calls, and the policies sit in our WC environment [inf]. |
| 6 | The jury's WC key does not hold our environment or policy IDs (`05:49`) | [inf] | **Still open** | No source. If the retrain re-scores, our policies must be recreatable from a file in the fork [inf]. |
| 7 | Every best-use track pays $5k/$3k/$1k cash, plus partner credits (`05` §2) | untagged | **Confirmed** | Notion Prizes: "Every one of the 22 tracks pays" $5k/$3k/$1k, and the 22-track list includes the seven "Best use of …" tracks. |
| 8 | HF is not a valid `partner_tracks` value (`05` §2, `CONTEXT.md:29`) | untagged | **Confirmed; Meta isn't one either** | `submission.yaml:28-31` lists `modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle` only. |
| 9 | The tip's changes since e29d6fc do not touch WC or offline-GRPO code (`05` §3.1) | measured | **Confirmed, with the full list** | `git diff --stat e29d6fc d1828363` (34 files) touches no `halo/rewards`, `halo/trainers` or offline-GRPO file. The `halo/` files it does touch are listed after this table. |
| 10 | Whether the jury serves our model through our launch line for the general check (`06:96`) | [inf] | **Still open** | DFAQ states the launch-line rule only for "your eval". |
| 11 | The reasoning strength the jury uses (`06:94`) | unknown | **Still unknown; new fact** | The default when nothing is passed is `high`: `dl-glimmer-cfg/chat_template.jinja:84`, and Halo's `muse-glimmer-reasoning-effort.jinja:79-81`. The team trains every row at `low` (`report.py:27`, `pilot-lora.yaml:15`). |
| 12 | Template and parsers decide what the jury sees (`06:100`) | [inf] | **Still open** | No source. |
| 13 | Eval limit is 2 h per run; everything else 30 min (`CONTEXT.md:66`) | relayed | **Confirmed and refined** | DFAQ: 2 h is "for one run of your eval on your model with one seed, grading included. **The base-model run and engine start-up don't count.**" |
| 14 | "Do not add fields of your own" (`CONTEXT.md:80`) | relayed | **Refined** | Own keys are allowed under `extra` only, each a quoted string (`submission.yaml:13-14, 162-165`; AGENTS.md:75). |
| 15 | A Gradio Space needs PRO (`SUMMARY.md:88`) | [inf] | **Softened (relevant to r2-demo)** | Notion HuggingFace page: Gradio and Docker Spaces "may need a paid plan to create (PRO for personal accounts)", and "brand-new accounts can't host free ZeroGPU Spaces". |
| 16 | Notion "Teams": "everyone redeems their code into the same workspace" (Modal pooling) | [V] page | **Conflicts with Modal staff** | Filip, 4 and 7 Dec [relayed]: no pooling; redeem before joining. Follow Filip. The Notion text is unchanged. |
| 17 | The 03 §4.1 vLLM launch line | [inf] | **Deferred to r2-serving** | Out of my scope. |

The `halo/` files the tip changes since e29d6fc:
- `collator_rules.py`: error-message text only (it adds `model_type`).
- `tasks/qa.py`: `exam_qa` letter grading now reads `Answer: B` and `\boxed{B}` (#440).
- `batch_requests.py`: resume replays a null-content reply (#442).
- `checkpoint/tools/vision_reattach.py`: refuses an export that lacks a replaced text weight (#438).
- `s3_client.py`: #436.
- `environments/sandbox/inprocess.py`: #441.

Plus tests and docs. None of these is on our SFT image-LoRA path, except that `vision_reattach` matters only if a text-only export is reattached [code].

---

## Conflicts for Ege

I edited no team repo. Each item gives both sides and a recommendation.

- **C1. There is no single `eval_command` yet.**
  - Rule: "ONE command that scores a model. We run it on the base model and on yours, 3 seeds" (`competition/submission.yaml:112`). Model and seed are passed "through your own interface" (DFAQ).
  - Team: `inek3/ecg/predict.py:121-132` (`--rows --base-url --model --seed`) and `inek3/ecg/evaluate.py:133-139` are two steps. `inek3/modal/ecg_pipeline.py:69-101` has `fetch`, `build` and `train`, and no eval entry.
  - Recommendation:
    - One wrapper, for example `python -m inek3.ecg.run_eval --model M --seed S --rows <path-or-HF> --out /tmp/...`, that runs predict then evaluate, reads `VLLM_SERVER_URL`, and takes a fresh-items file through the same `--rows`.
    - Owner: Alp, with Ege adding the fresh-items path.
- **C2. Fresh items have to be "of the same kind", and the team uses one fixed prompt.**
  - Round 1 (`03-question-generator.md:466`; `SUMMARY.md:17`) plans paraphrase pools disjoint from training.
  - Alp's builder writes one fixed question (`inek3/ecg/report.py:34-42`), and the model is trained on it.
  - Recommendation:
    - The primary fresh items use Alp's exact prompt. Freshness comes from records not used in training and not in our frozen eval, plus new render seeds.
    - Paraphrases become a secondary robustness slice.
    - Ask the organizers how near-duplicates are judged on image rows (§E Q3).
- **C3. Absolute `/mnt/halo` paths break the eval rerun and fresh items for every submission, and the top-5 retrain too.**
  - `build_dataset.py:5,55,83` writes absolute image paths. `pilot-lora.yaml:13` points at `/mnt/halo/ecg/pilot/train.jsonl`.
  - Halo reads a string path with a bare `open()` (`halo/data/vlm_render.py:213-216`), so the jury's node fails without our Modal volume.
  - **The eval breaks the same way.** `predict.py:121` takes "a split JSONL written by build_dataset", and it opens the row's image path directly: `Path(path).read_bytes()` and `Image.open(image["image"])` (`predict.py:57,67,71`). So J1 (eval rerun) and J5 (fresh items) fail on the jury's node unless the rows point at files that exist there.
  - Recommendation (owner Alp/Umut):
    - Publish the training set on HF with a `datasets.Image` column `images` (bytes embedded) and the `prompt` JSON-string column with `{"type":"image"}` placeholders.
    - The final recipe sets `dataset: <org>/<name>` and `images_field: images`. The same pattern ships as `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml:14-15`, documented at `agent-docs/training-methods/sft.md:96`.
    - Test-load it once on CPU in the Halo image before the final run.
    - For the eval and the generator: `eval_data` is a public HF dataset whose rows carry the image bytes, or a tarball plus a rows file with paths relative to a `--image-root` argument. The generator writes rows with paths relative to its own output folder. `predict.py` resolves them against that root [inf; owner Alp for predict.py, Ege for the generator].
- **C4. Rendering cannot sit inside the retrain's 30-minute budget.**
  - Rule: "Apart from retraining and evaluating a model, the whole rerun has 30 minutes" (`submission.yaml:47-49`).
  - Team: the build runs on 32 CPUs with a 6 h timeout (`ecg_pipeline.py:32,89`).
  - Recommendation: the published dataset holds the rendered images (C3). The build script stays in the fork as `dataset_code`, for transparency and not for the rerun.
- **C5. The training seed is not pinned in the recipe.**
  - `pilot-lora.yaml` has no `seed:` line. The manifest needs "Its seed goes in result.seed" (`submission.yaml:108`), and the retrain uses "your recipe and seed" (PT step 7).
  - Recommendation: add `seed: <n>` explicitly in the final recipe and record it.
- **C6. The general check's reasoning effort is unknown, and the team trains only at `low`.**
  - See audit #11. Recommendation: geneval compares base and LoRA at **both** the default (no level passed, so `high`) and `low`. Report both in the writeup.
- **C7. The `SUBMISSION.md` acknowledgment says "Filled once per participant".**
  - Only `@alpozaydin, 2026-12-07` is filled (halo-private `competition/SUBMISSION.md:45`).
  - Ege, Umut and Ahmet each add their line after reading the Terms and README (Terms "Last updated: November 26, 2026").

- **C8. The sources disagree on what `run.command` must be on an ft track.**
  - AGENTS.md:86-94 says `run.command` reproduces the result from a clean checkout, "finishes in a few minutes", runs "on unmodified Halo at `base_commit` too", and needs no token. The manifest comment says the same (`submission.yaml:47-53`).
  - That text is written for optimization rows. The DFAQ ("What are run.command and eval_command on a post-training track?") says: "run.command is your fine-tuning run. finetune.eval_command is your eval … Both run from your submission branch, so they can use scripts and packages that are not in base_commit."
  - The ft section has its own `finetune.command` ("the training command you ran", `submission.yaml:108`).
  - Recommendation:
    - Follow the DFAQ, which is the newer and track-specific text: put the training launch in `run.command` and the same line in `finetune.command`.
    - Make it a plain `halo launch sft <recipe>` or `torchrun` line run from the submission branch, with no Modal-only wrapper. The jury runs on its own nodes.
    - Put `run.hardware: "B200"` and `run.gpus: 1`.
    - Ask the organizers to confirm (§E Q5). Owner: Alp.
- **C9. The answer format: round 1 vs Alp's code.** This is the known D6/D10 conflict, restated for the submission side.
  - Round 1, `research/05-whitecircle-submission.md:22,27`: the last line is `Answer: X`, and Halo's built-in `accuracy` term is not used.
  - Alp's `inek3/ecg/report.py:34-55`: nine yes/no statement lines, optional HR, and `\boxed{<sorted superclass set>}`.
  - Halo's `accuracy` grader exact-matches the last `\boxed{}` (round-1 `05:22-24`, citing `halo/rewards/graders/verifiable.py:53-73`). On Alp's format it would give set-exact-match reward, not Jaccard [inf].
  - Recommendation: keep Alp's format (it is what gets trained). If stage-2 GRPO happens, write the Jaccard and HR reward in our own combine script, as round 1 planned. Details go to r2-generator and r2-serving.

---

## Decisions / recommendations

1. **Build the generator for the conservative budget:**
   - ≤30 min on CPU from a clean checkout;
   - public Halo image plus a pinned `pip install` at the start;
   - downloads only, from PhysioNet or our public HF dataset;
   - writes outside the repo;
   - output scored by the unchanged `eval_command` through `--rows`.
2. **Fresh means unseen records with the same prompt and format.** Draw from records excluded from training (folds 1–8) and from our frozen eval, with new render seeds. Ship a contamination check (ecg_id and patient_id vs train) inside the generator's output summary.
3. **One `eval_command`** that takes `--model`, `--seed` and `--rows`, with the vLLM launch line written in SUBMISSION.md, and stays under 2 h per seed on the declared `run.hardware`.
4. **No absolute `/mnt/halo` image paths anywhere the jury runs** (C3, C4).
   - Publish the rendered training images on HF as an `Image` column and train the final recipe from the Hub id.
   - Eval and fresh-item rows reference images that the jury's node can resolve, for example paths relative to an `--image-root`.
   - This is the biggest rerun risk I found. It hits every submission's eval rerun, not only the top 5.
5. **Pin `seed:` in the final recipe** and write it into `result.seed` (C5).
6. **geneval at two reasoning levels** (default `high` and `low`), per category, base vs LoRA (C6). Report each of the four jury categories separately, because "a clear drop in **any** of them costs points".
7. **`partner_tracks`:** only platforms with genuine, quantified use, from `modal, lovable, white-circle` (plus `openrouter` only if it is used as a judge). Never `hf` or `meta`. Each one also goes in "Platforms used" and in manifest section 6, with hours, tokens and $, and a link to the calling code.
8. **Writeup on the Space** (Ege's demo can host it):
   - open without sign-in;
   - `**Team lead:** @alpozaydin` near the top;
   - "Platforms used";
   - third-party materials with versions (PTB-XL 1.0.3, PTB-XL+ 1.0.1, ecg-image-kit commit, Glimmer revision `1297fd7…`).
   - **Every external eval set or model also goes in third-party materials and `builds_on`, with version and licence** (Terms 4.2: "attribute all third-party materials and list the models and datasets used, including their versions") [V]. Licences as given by the supervisor, not re-checked by me:
     - G12EC: CC BY 4.0.
     - CODE-test: CC BY 4.0.
     - ECG-Image-Database: CC BY-ND 4.0. Evaluation only; never republish its images or derived renders.
     - PULSE-7B: Apache-2.0.
9. **Trajectories (Ege's own share).**
   - Ege's Claude Code sessions for this work live in `~/.claude/projects/-Users-egemert-Desktop/`. That project folder mixes in unrelated personal work, and the sessions carry an injected personal memory index.
   - The project moved off the Desktop today, so later sessions may sit under `~/.claude/projects/-Users-egemert-Developer-halo-competition/`.
   - The Antigravity supervisor's logs are trajectories too.
   - Select sessions from all of these locations and secret-scrub every one.
   - Before sharing: select per session, remove personal data, then run trufflehog. The DFAQ allows removing "personal data and sessions unrelated to the competition" but says "Don't rewrite what remains".
   - Missing trajectories cost only "Best projects overall".
10. **Repo hygiene is currently clean.** Keep it so: no file >10 MB, changed files <100 MB in total including history, no symlinks or submodules, no checkpoints or datasets in git.
11. **Before ~16:12 TR today:**
   - Alp adds Ege, Umut and Ahmet as collaborators on the public fork `alpozaydin/halo`. Ege is not one now: from his account, `gh api repos/alpozaydin/halo/collaborators` returns 403 "Must have push access" (relayed from t11).
   - Confirm all three on the private repo too. The Notion Teams page says "Add your teammates as collaborators on both repos" [relayed cutoff].
12. **Do not rely on multi-GPU torchrun on Modal** until the gVisor `free_port()` report is answered [relayed]. The pilot is 1×B200 (`ecg_pipeline.py:100`), so it is not affected.

---

## A. Jury checklist for inek[3] (ft-meta)

| # | Rule (verbatim or close) | Source | What our submission must do | Owner / deliverable |
|---|---|---|---|---|
| J1 | "Rerun your eval. We run your command on the base model and on your checkpoint, with the same sampling settings and 3 seeds. The numbers have to match what you reported, within noise." | [V] PT step 1; `submission.yaml:112` | One command; model and seed as documented args; fixed sampling settings written in `result.conditions`; report the mean of 3 seeds with spread. `result.seed` holds the **training** seed (`submission.yaml:108`), so `result.conditions` must name the 3 eval seeds and the temperature. `predict.py:162` sends `temperature: 0`, so the seeds give near-zero spread (hardware and batching noise only) [V code; inf on spread] | Alp (eval); Ege (wrapper with generator input) |
| J2 | 2 h per seed on vLLM, grading included; base-model run and engine start-up don't count | [V] DFAQ | Size the frozen eval so one seed on our model finishes well under 2 h on the declared GPU | Alp |
| J3 | "We run your launch line and your eval command as written … Loading a LoRA by its Hub ID is fine. The server runs in a separate vLLM image." Stay on the 1.3.0 vLLM image; the eval may use an upstream vLLM image pinned by digest | [V] DFAQ | Write the exact `vllm serve` line (template, reasoning parser, LoRA by Hub id) in SUBMISSION.md; the eval reads `VLLM_SERVER_URL` | Alp + r2-serving contract |
| J4 | Eval sandbox: "general internet access. Downloads only: no uploads, except to partner services"; "Everything must work on the public Halo image"; pinned `pip install` allowed | [V] PT; DFAQ | No tokens of ours; data from public HF or PhysioNet; partner keys from env only | Alp, Ege |
| J5 | "Fresh items … new eval items of the same kind that nobody has seen, from your eval's generator if it has one … The gain has to hold there too." | [V] PT step 2 | Ship a documented generator command; same prompt and format as the eval; unseen records | **Ege (generator)** |
| J6 | Contamination check: "exact and near-duplicate overlap between your training data and both your eval and the fresh items" | [V] PT step 3 | Patient-level split; generator excludes training records; dedupe report in the writeup | Alp (split), Ege (generator exclusion) |
| J7 | "General check … instruction following, general knowledge, math, and tool use. A clear drop in any of them costs points. A large drop disqualifies." Sets private | [V] PT step 4; DFAQ | Base vs LoRA per category at default (`high`) and `low` effort; keep a text replay in training if drops show | **Ege (geneval)** |
| J8 | "We read a random sample of 100 training rows and check that the data is what the writeup says it is, and where it came from." | [V] PT step 5 | The dataset card describes the rows exactly; provenance columns (ecg_id, render seed, variant) | Alp |
| J9 | Efficiency claims are measured on the same serving setup | [V] PT step 6 | Make no efficiency claim we have not measured | Ahmet (writeup) |
| J10 | "For the top 5 … we retrain from your recipe and seed on our compute, then rerun steps 1 and 2." Hardware: the declared setup, or else a B200/B300 node | [V] PT step 7; DFAQ | Recipe trains from the public HF dataset (no `/mnt/halo`), explicit seed, 1-GPU config | Umut, Alp |
| J11 | "Apart from retraining and evaluating a model, the whole rerun has 30 minutes"; "no tokens", "installs nothing" (pyproject), public downloads only | [V] `submission.yaml:47-52` | No data rendering in the rerun path; Glimmer is ungated (`agent-docs/models/muse-glimmer.md:3`) | Umut |
| J12 | Scoring: result 35 (our eval + fresh items, as they measured), usefulness 20, data and evals 20, writeup 25 | [V] PT | See §B | All |
| J13 | Writeup on an HF Space or Lovable, open without sign-in, with the Team lead line, Platforms used, third-party materials and versions, reproduce commands, before/after with benchmark rationale; "Text generated in one go costs points" | [V] HTS; Teams; DFAQ; `submission.yaml:153-157` | Space page, written by the team | Ahmet (text), **Ege (Space/demo)** |
| J14 | X post linking the writeup; address in `finetune.post` | [V] HTS | Post before the cutoff | Ahmet |
| J15 | Model and datasets public on HF, with cards stating "for the WhiteCircle Halo competition", trained with Halo (link) | [V] HTS; PT | Cards with the competition line and Halo link; no HF commit after the cutoff | Umut, Alp |
| J16 | Manifest: template keys only; own names only in `extra` as quoted strings; numbers unquoted; `final_review: true` in the judged commit | [V] `submission.yaml:13-14,141,162-165`; AGENTS.md:71-75 | Key-tree diff against the template before the final push | Alp |
| J17 | Repo: no file >10 MB; changed files <100 MB including history; no symlinks or submodules; no secrets | [V] HTS; AGENTS.md:102-105 | Clean today (§D) | Alp |
| J18 | Partner prizes need `partner_tracks`, manifest section 6 and "Platforms used" (what, how much, why, and a link to the code) | [V] HTS; DFAQ; BU | Quantified usage per platform | Ahmet |
| J19 | Cutoff Dec 13 11:59 PM PT = **Mon 14 Dec 10:59 TR**; push nothing after it to GitHub or HF | [V] HTS; README | Final push Sunday evening TR | Alp |
| J20 | Team = private-repo collaborators plus everyone who ever committed, max 4; collaborators on both repos; GitHub App installed | [V] Teams; HTS | **Ege is not a collaborator on the public fork `alpozaydin/halo`** (coordinator t11: `gh api repos/alpozaydin/halo/collaborators` returns 403 "Must have push access" from Ege's account [relayed]). Alp must add Ege, Umut and Ahmet to the public fork as well as the private repo. Verify before ~16:12 TR 8 Dec [relayed spot cutoff] | Alp |

## B. What each score component rewards (ft)

| Component | Points | What the sources say it rewards [V PT, DFAQ] |
|---|---:|---|
| Objective result | 35 | The gain "on your eval and on the fresh items, as we measured it". So a gain that holds on fresh items under the jury's own runs. |
| Usefulness | 20 | "does the model get measurably better at something people care about?" "real applications you've already tried" (writeup). |
| Data and evals | 20 | "is your dataset meaningful, and does it drive the improvement?" Checked through the 100-row review and contamination. |
| Writeup | 25 | "clear results, the benchmarks you chose and why, and any real applications you've already tried", "no ai slop". "Results and how to reproduce them matter most". No rubric weights. |

The general check is not a separate score line. It "costs points" (a clear drop) or disqualifies (a large drop). Which component it is deducted from is UNKNOWN.

## C. Partner prizes (eligibility)

| Partner | Valid value? | Criterion (source) | Our fit [inf] |
|---|---|---|---|
| White Circle | `white-circle` | "post-trained a model with Halo, with White Circle scoring its RL trajectories" (WC page). A single-turn generator in offline GRPO qualifies (DFAQ). `halo run score-offline-grpo` qualifies [relayed apsys 8 Dec] | Only if stage-2 offline GRPO runs |
| Modal | `modal` | "Serverless GPUs and sandboxes for your Halo runs" (BU) | Yes, if the training runs on Modal |
| Lovable | `lovable` | "Showcasing your results, or building useful tools for Halo users" (BU) | Only if the writeup or showcase is on Lovable |
| OpenRouter | `openrouter` | "data generation and judging" (BU) | Weak unless used as a judge |
| Nebius / Baseten / Firecrawl | valid | Token Factory only, not GPUs (relayed); sandboxes or data APIs | No genuine use planned |
| HuggingFace | **not valid** | HF "has its own optimization and post-training tracks rather than a best-use track" (BU) | Hosting only; mention it in Platforms used |
| Meta | **not valid** | Meta gives "$10k, $5k, $2.5k Meta Model API Credits" for its track (Prizes) | Comes with the ft-meta placing; nothing to list |

Common to all: Halo is required, judging is subjective (WC plus the partner), and trajectories are not needed for partner prizes (DFAQ).

## D. halo-private (`work` 9b65276f) vs e29d6fc

- `git merge-base HEAD e29d6fc` is `e29d6fc`. The branch adds 2 commits by Alp (808f94c0, 9b65276f).
- 18 files changed (`git diff --name-status e29d6fc HEAD`):
  - `competition/SUBMISSION.md` and `competition/submission.yaml` are modified;
  - 16 files under `inek3/` are added.
- **No file changed outside `inek3/` and `competition/`.** AGENTS.md and CLAUDE.md are unchanged.
- Changed files total 80,771 bytes, none over 1 MB. The only symlinks are Halo's own `.agents/skills` and `.claude/skills` (mode 120000), which the rules allow. There are no submodules.
- Manifest so far:
  - `track: "ft-meta"`;
  - `base_commit: "e29d6fc1…"`;
  - `extra: {model: "meta-models/Muse-Glimmer-30B"}`, which matches the Hub id in `agent-docs/models/muse-glimmer.md:3`.
- `base_commit` is still e29d6fc. Moving it to the tip `d1828363` is optional. The tip changes no reward, trainer or offline-GRPO code. Its `halo/` changes are bug fixes listed under the audit table: #436–#443, plus an error-message text in `collator_rules.py`.

## D2. Manifest fields (Q7), from the full template (`competition/submission.yaml`, tip = e29d6fc)

| Field | Type | inek[3] value [inf unless noted] |
|---|---|---|
| `schema` | int | `1` (do not change) |
| `track` | str | `"ft-meta"` (already set [V]) |
| `partner_tracks` | list | subset of `modal`, `white-circle`, `lovable` (§C) |
| `title`, `description` | str | one line; what we changed and why |
| `base_commit` | 40-hex str | `e29d6fc1…` now [V]; the tip `d1828363…` if merged |
| `run.command` | str | the training launch (C8) |
| `run.config` | str | the final recipe path |
| `run.gpus` | int | `1` |
| `run.hardware` | str | `"B200"` (also sets the eval GPU, per the DFAQ) |
| `run.minutes` | number or null | measured training minutes |
| `result.metric`, `result.unit` | str | the headline eval metric (macro-AUROC per D11, if kept) |
| `result.baseline`, `result.value` | number | base and ours, mean of 3 seeds, unquoted |
| `result.repeats` | int | `3` (at least 3) |
| `result.seed` | int | the training seed (`submission.yaml:108`: "Its seed goes in result.seed") |
| `result.conditions` | str | the 3 eval seeds and the temperature (`predict.py:162` uses 0), reasoning effort, max_tokens, image size, vLLM image. `result.seed` is the training seed, so the eval seeds must be stated here |
| `result.points` | list | can stay `[]` on ft; that list is described for optimization points [inf] |
| `optimization.*` | — | leave as in the template (ft) |
| `finetune.checkpoint` | str | the HF adapter repo (public) |
| `finetune.recipe` | str | the Halo config path |
| `finetune.command` | str | the training command |
| `finetune.dataset` | str | the HF dataset with the FULL training data (with images; C3) |
| `finetune.dataset_code` | str | `inek3/ecg/build_dataset.py` |
| `finetune.generated_with` | list | `[]` unless an API model made rows (`"<service>: <model>"`) |
| `finetune.eval_command` | str | ONE command (C1) |
| `finetune.eval_data` | str | the HF eval dataset |
| `finetune.post` | str | the X post URL |
| `partner.used`, `partner.url`, `partner.video` | str | what ran where; the demo or writeup URL; `""` if there is no video |
| `final_review` | bool | `true` only in the judged commit |
| `trajectories` | list | the HF https URL(s), or an archive path under 10 MB |
| `builds_on` | list | PTB-XL 1.0.3, PTB-XL+ 1.0.1, ecg-image-kit at a commit, Glimmer revision |
| `writeup` | str | the Space URL; required with `final_review: true` |
| `artifacts` | list | log paths (`git add -f`, since `*.log` is ignored; AGENTS.md:78) |
| `agents` | list | `{name, model}` per coding agent |
| `notes`, `limitations` | str | free text; name the generator command in `notes` [inf] |
| `extra` | map of quoted str | `{model: "meta-models/Muse-Glimmer-30B"}` [V] |

There is no generator field. AGENTS.md:51 (acknowledgment) also says that on a team, "everyone who has committed to the copy since `base_commit` counts toward the four".

## E. Questions to put to organizers

For Ege to decide whether to post. The supervisor never posts, and I do not touch Discord.

1. Does running our fresh-item generator count against the 30-minute "everything else" limit or the 2-hour eval limit? Ours renders ECG images on CPU.
2. Which reasoning effort and serving setup does the general check use for a reasoning-effort model like Glimmer: the hub default (`high`), or our launch line and chat template?
3. How is near-duplicate overlap judged on image rows that share one fixed question prompt and differ only in the image?
4. Is a fresh-items generator that draws unseen PTB-XL records with new render seeds, with the same prompt and format as our eval, what "items of the same kind" means?
5. On an ft track, is `run.command` the full fine-tuning launch (as the DFAQ says), even though the manifest comment and AGENTS.md describe a few-minute command that also runs on `base_commit`?

---

## F. Changelog vs round-1 assumptions (dated)

- **8 Dec ~14:00 TR (this report):**
  - Halo tip still `d1828363`. Nothing under `competition/` changed since e29d6fc. README cutoff line re-timestamped only (20:02 → 20:14); the cutoff itself is unchanged.
  - Notion: 16 pages byte-identical to the 8 Dec 01:43 copies. Against the 7 Dec 23:37 copies (`scratchpad/web/notion/`), the normalized word diff of all 12 compared pages shows only link markup. I printed the remaining tokens for each of the 12: the guide, DFAQ, PT, HTS, BU, FAQ, Prizes, Teams, Meta, Compute, Modal and WC.
  - Terms unchanged (26 Nov).
  - New from relayed Discord: the spot-confirmation cutoff, the WC key in the retrain, the `score-offline-grpo` qualification, the Modal gVisor multi-GPU bug.
- **Refinements to round 1:**
  - 2 h excludes the base-model run and engine start-up.
  - Own manifest keys are allowed under `extra`.
  - The eval may use an upstream vLLM image pinned by digest.
  - The retrain's 30-minute "everything else" budget makes the absolute-path and rendering issues (C3, C4) real.
  - The default reasoning strength is `high`, while the team trains at `low`.

## G. Evidence and method

**Commands run:**
- `git ls-remote https://github.com/whitecircle/halo refs/heads/competition` returned `d18283633f24…`, equal to `scratchpad/dl-halo-tip/repo` HEAD. I reused that clone instead of making a new `dl-r2-halo-tip` folder (same commit; saves disk).
- `git diff --stat e29d6fc d1828363` and `git diff e29d6fc d1828363 -- README.md human-docs AGENTS.md competition agent-docs/infrastructure/docker.md`.
- `python3 -I research/deep/r2-rules/notion_dump.py <page-id>` for 19 public pages, output in `scratchpad/dl-r2-notion/`. This is the public `loadPageChunk` endpoint, with no login. Compared with `cmp` against `dl-notion/`, and with a normalized word diff (`research/deep/r2-rules/norm.py`) against `web/notion/`.
- `curl https://whitecircle.com/halo/competition/terms.md` and `…/competition.md`, saved to `scratchpad/dl-r2-terms/`.
- In `team-repos/halo-private`: `git merge-base`, `git diff --name-status e29d6fc HEAD`, size and symlink scans (`git ls-files -s`, mode 120000/160000).

**Files read:**
- Halo tip: `competition/submission.yaml` (all 165 lines), `competition/SUBMISSION.md`, AGENTS.md (all 226 lines), README.md:120-175.
- Halo image handling: `halo/data/vlm_render.py:189-283`, `halo/data/sources/loading.py:55-125`, `agent-docs/data/dataset-formats.md:172-220`, `agent-docs/training-methods/sft.md:90-110`, `agent-docs/models/muse-glimmer.md:3,32,43`.
- Notion pages: Post-training, How to submit, Discord FAQ, Best-use, Prizes, Teams, Meta, Modal, Lovable, HuggingFace, White Circle.
- Terms §4, §5, §7.
- Team code: `inek3/ecg/{build_dataset,predict,evaluate,report}.py`, `configs/pilot-lora.yaml`, `inek3/modal/ecg_pipeline.py`.

**Not done, and why:**
- Discord: the supervisor handles it.
- Test-loading an HF `Image` dataset through Halo: needs the Halo image (GPU host or Docker). It is code-read only.
- Checking the public fork's collaborators: needs a logged-in GitHub call.
