# Round 4: common brief for every research agent (9 Dec 2026, ~03:45 TR)

You are one of five research agents working for Claude Code (terminal t11) on behalf of Ege (team inek[3], White Circle Halo Competition, track ft-meta, model Muse Glimmer 30B, entry: a LoRA that reads 12-lead ECG images, including photos). Antigravity (Gemini, terminal t13) supervises everything you do and reads your notes file. Write everything in English.

## Goal of round 4
Ege wants the team to win the track. Find what will raise our score the most between now and the deadline, given the new results below: better ECG accuracy (rare classes above all), honest abstention on blank or non-ECG inputs, no drop on the jury's general check, and a full run that works the first time. The deliverable is a **ranked experiment queue**, not a survey.

## Timeline and money
- Now: 9 Dec ~03:45 TR. **Gate 1: 9 Dec 21:00 TR** (team decides the recipe for the full run). Gate 2: 11 Dec 21:00 TR. Deadline: 14 Dec 10:59 TR.
- Team Modal budget ~$160 base, $290 cap; already spent ~$17 on R/M plus pilot costs. One full run is ~$53 (2016×1568, 1 epoch) to ~$79 (1.5 epochs); ~$28 at 1344×1008 (estimate).
- **First cut of your report by 9 Dec ~10:00 TR** so the team can use it before Gate 1. Then refine.

## What is new since round 3 (do not rediscover)
Alp merged Ege's route mask into `halo-private` `work` (`dbe1ceff`, `halo/data/completion_spans.py::mask_turn_start_route`, env `HALO_MASK_TURN_START_ROUTE=76976`). He trained two arms on the same 2,000 pilot ECG rows plus 666 self-replay rows (~25%), seed 42, LoRA r64, lr 1e-4, accumulation 16, 164 steps, 2016×1568, `low` effort, answer-only ECG targets:
- **R** = pilot + replay. **M** = R + route mask.
- Fold 9, n=500, clean, temperature 0, `low` effort (predict.py default), **free generation (no prefill)**:

| | Base | Pilot | R | M |
|---|---|---|---|---|
| Jaccard | 0.194 | 0.546 | **0.606** | 0.534 |
| Superclass AUROC | 0.574 | 0.784 | **0.817** | 0.733 |
| Rhythm AUROC | 0.611 | 0.802 | **0.843** | 0.776 |
| Superclass F1 / Rhythm F1 | 0.232 / 0.304 | 0.424 / 0.318 | 0.526 / 0.380 | 0.373 / 0.357 |
| HR MAE (bpm) | 15.10 | 4.04 | **3.56** | 4.92 |
| Reasoning turn on ECG prompts | 100% | 0% | 0% | 100% (median 884 chars) |

**Correction (review 19 B2):** these ECG predictions ran at **`low` effort** (`predict.py:165` defaults `--reasoning-effort low`; prompt_tokens 4214 on R and M). So M reasons on 100% of ECG prompts even at `low`. M's inline AUROC is likely saturated after its reasoning (round-3 trap): compare R vs M on decision metrics, not inline AUROC.

- Sensitivity (clean), pilot / R / M: NORM .82/.86/.97, MI .46/.43/.60, STTC .44/.50/.09, CD .30/.45/.19, HYP .00/.14/.05, SR .95/.95/.93, SBRAD .00/.00/.00, STACH .11/.44/.89, AFIB .23/.23/.07. Gate 1 asks ≥ 0.30 on HYP, SBRAD, STACH, AFIB.
- Photo Jaccard base .220, pilot .549, R .579, M .526.
- Blank and no-image: every model gives one fixed confident read to all 500 rows (R and M: `SR yes, STTC yes, 60 bpm`). No abstention rows were trained.
- **General check** (Ege's harness v3 from `ege/round3`, 115 items/bench stratified, 1 seed, default and low effort, `--runaway-cap 16384`): pilot BLOCK (every category LARGE DROP); R BLOCK (tool: BFCL 60.0→46.1 default, 69.6→52.2 low, calls/item 0.97→0.63, reasoning share on BFCL 64%); M MITIGATE (no drop found; BFCL 58.3→58.3; most verdicts INCONCLUSIVE at n=115). Base side varies up to 3.5 pt between servers.
- Harness v3 ran on GPU on its standard path only. Its forced-prefix and route-probe paths (`geneval/forced.py`) are still untested on GPU.
- **Running now, do not redo:** Umut's arm A = arm R at 1344×1008 (`umut/pilot-mid-res` 507b71b5, card `exp/ecg-v2-train/results/2026-12-09-arm-a-mid-res-lora.md`). Umut also made the training launcher resumable (`umut/train-launcher`) and wrote the full-run handoff (`notes/2026-12-09-HUmutI-full-sft-handoff.md`).
- **Still unfixed in every arm:** blank abstention, SBRAD at 0, the SR-under-60 label conflict (2,551 records; 12SL says SBRAD on 2,516), HYP low.
- **Alp's open recipe choice** (`notes/2026-12-09-alpozaydin-replay-test-results.md`): (1) M as is; (2) M with ECG targets that carry a short analysis turn (~$15 rerun); (3) R with more tool rows instead of the mask.

## The jury's ECG condition (read by t11 from `research/deep/r2-rules.md`)
- "ONE command that scores a model. We run it on the base model and on yours, 3 seeds" and "We run your launch line and your eval command as written" (J1, J3). So **our eval command defines the ECG condition**, including any prefill, and the same command runs on base. Fresh items (J5) go through the same command.
- So a `to=user` prefill would be legal and would count, but it also changes how base is measured (base then cannot reason first). Whether that reads as fair to the judges is an open question (writeup is 25 points, result 35, usefulness 20, data/evals 20).
- The general check's effort and serving setup are UNKNOWN; the template default is `high`.

## Constraints carried forward from round 3
- An analysis turn on ECG rows makes `predict.py`'s inline P(yes) reader saturate, so AUROC then needs the independent probe (prefill `<|start|>assistant to=user<|message|>AFIB:`, no trailing space; ids " yes"=19690, " no"=916).
- Base is not reproducible at T=0 (198/500 identical answers on byte-identical requests): base decision metrics need 3 seeds.
- Halo SFT has no per-line loss mask: labels can be dropped or relabelled per row, not masked per line.
- Halo drops `images` when an image dataset and a text-only dataset are concatenated as two entries: one dataset with `images: [img]` / `[]` is the fix (Alp's current path-in-prompt format works).
- Offline GRPO on images refuses `reasoning_effort_field` and `tools_field`.
- Fold 10 must be split by patient (218 patients have several records); plan is ~1,000 frozen eval / ~870 fresh.

## Where things are (local; read-only unless stated)
- ROOT = `~/Developer/halo-competition/`.
- Latest team code snapshots: `ROOT/research/deep/r4/src/work/` (`halo-private` `work` @ dbe1ceff, whole Halo fork + `inek3/`), `ROOT/research/deep/r4/src/umut-pilot-mid-res/` (507b71b5).
- Team notes and result cards: `ROOT/team-repos/inek3-halo/` (main @ 50315f4): `FT-PIPELINE.md`, `TASKS.md`, `notes/`, `exp/ecg-pilot/results/2026-12-08-pilot-lora-sft/` (pilot + base preds `preds-{base,tuned}.jsonl.gz`, eval JSONs), `exp/ecg-pilot-replay/results/` (R and M cards, `2026-12-09-pilot-replay-ecg-eval/preds-tuned-{R,M}.jsonl.gz`, `tuned-{R,M}-{clean,photo}.json`, `summary.txt`, `2026-12-09-pilot-replay-geneval/pr-g1-*/`).
- Round-3 reports: `ROOT/research/deep/r3-{forgetting,ecg-quality,rerun,opt-inkling}.md`, `SUMMARY-R3.md`, `review-ft-pipeline.md`; scripts in `ROOT/research/deep/r3/`. Agent Q's scripts (`r3/ecg-quality/q*.py`) already parse the preds and PTB-XL metadata: reuse them.
- Rules: `ROOT/research/deep/r2-rules.md`; verbatim sources in `ROOT/team-repos/inek3-halo/exp/ecg-pilot/results/2026-12-08-neon-plan-review/sources/`.
- Data: PTB-XL metadata `~/Developer/halo-competition-backup/dl-ptbxl-meta/ptbxl_database.csv`; PTB-XL+ 12SL `~/Developer/halo-competition-backup/dl-ptbxlplus/`; Glimmer tokenizer/config `~/Developer/halo-competition-backup/r2-data/dl-r2-glimmer-tok/`.

## Rules
- **No money.** Do not launch Modal, OpenRouter or any paid API. Where a GPU run would settle a question, design it exactly (command, inputs, outcome expected under each hypothesis, cost) and stop. Claude asks Ege; Alp holds the budget.
- **No pushes, posts, forms or accounts.** Never modify `team-repos/`. Write only under `ROOT/research/deep/r4/<your-id>/`, your report `ROOT/research/deep/r4-<your-id>.md`, and your notes file `ROOT/supervision/agent-notes/r4-<your-id>.md`.
- **Literature numbers must come from a page you fetched** (give the URL and the table or section). Never quote a benchmark number from memory. Signal-based PTB-XL results (1D CNNs on raw waveforms) are not like for like with an LLM reading images: label them as such and look for image-based or multimodal-LLM baselines.
- **Any extra dataset** needs three checks before you propose it: licence (our training data goes on a public HF dataset, so it must be redistributable), the competition rules (`r2-rules.md`), and patient overlap with PTB-XL fold 10. Downloads only from official sources, only if essential, **< 20 MB per agent (disk is 98% full: no weights, waveform archives or new venvs)**, into `ROOT/research/deep/r4/<your-id>/dl/`. Run Python that reads downloaded files with `-I`.
- **Evidence:** every claim cites a file:line, a count you computed (with the script), a URL, or is tagged `[hypothesis]`. Separate measured from estimated. Say what you could not check.
- **Transparency:** keep your notes file updated as you go (read, ran, found, dead ends). Antigravity reads it.
- **Report format:** open with a 10-line answer. Then **at most five experiments, ranked**, each with: hypothesis; exact change (file, config key, data rule); cost in $ and hours; the metric and the result that would make us adopt it; the result that would kill it; how it interacts with the other agents' areas. Then evidence. Then open questions. Plain English, short sentences.
