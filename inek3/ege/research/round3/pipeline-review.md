# Review of Alp's FT-PIPELINE.md and TASKS.md against round-3 findings (8 Dec ~21:40 TR; revised ~21:55 TR after supervisor review 16)

Reviewed: `inek3-halo` main at 1f03747 (`FT-PIPELINE.md`, 855 lines; `TASKS.md`, 163 lines), both read in full. Compared against the round-3 reports `inek3/ege/research/round3/forgetting.md` (agent F, supervisor review 14 PASS), `r3-ecg-quality.md` (agent Q, review 15 PASS), `r3-opt-inkling.md` (agent O, review 13 PASS); agent R (rerun) finished later the same evening.

**Overall:** a careful, honest plan. Tags ([measured]/[code]/[est.]) are used well, Ege's A1–A14 are tracked, and the gates are the right ones. Six things from round 3 should change it before Gate 1; the first two can decide whether Gate 1 passes.

## Must change before Step 1

1. **The forgetting fix targets the wrong mechanism, or only half of it.** §6.2 and §11.1 say the cause is "no `to=self` turn" and v2 fixes it with ~25% replay. Agent F found the concrete mechanism: with `assistant_message_template: "<|start|>assistant"` and `include_marker: True`, the SFT loss trains the routing token `=user` (id 76976) after ` to` on every ECG row (`halo/data/completion_spans.py:26`; Halo's own test `tests/cpu/models/test_muse_glimmer_support.py:497-504` asserts it). In v2, ~73% of rows still train "always `=user`". Replay teaches conditional routing and may be enough, but it is a bet.
   - **Proposal:** add a masked arm. F's opt-in patch (`inek3/ege/research/round3/forgetting/mask-turn-start-route.patch`, ~25 lines, `HALO_MASK_TURN_START_ROUTE=76976`) drops only the turn-opening `=user` label on ECG rows; replay rows keep `=self` and tool routes. Under review 14 the patch needs a packing guard (packing is `false` in the config, so v2 is not affected) and its CPU test has not been run (no torch locally).
   - **Arms:** U1.1 plans arm A (1344×1008) vs arm B (2016×1568). Cheapest informative set: arm A unmasked, arm A masked (~$4 each), then the resolution question on the winner. Or 2×2 if the budget allows (~$22).
   - With the mask, ECG eval must pre-fill `to=user` (predict v2 and the probe do this anyway) and the free-generation ECG read must be checked once.
2. **Gate 1's ECG numbers cannot be met or measured as written.**
   - **Blank abstention ≥ 90%:** the blank and no-image conditions are cached to 1–2 distinct requests (FT-PIPELINE §9.2; agent Q measured 1 distinct base and 2 distinct tuned answers over 1,000 rows). A rate over 2 requests is meaningless. Use ~200 varied controls (blank and grid-only paper, non-ECG images, unreadable renders), < $1 (Q §2).
   - **Sensitivity ≥ 0.30 on HYP, SBRAD, STACH, AFIB:** pilot is 0/64 HYP, 0/17 SBRAD; AFIB is the one class no threshold rescues (Q §3). Oversampling + HR first + relabelling may get there; it is not guaranteed in one v2 pilot. Decide in advance what happens if only AFIB misses.
   - **Base is not deterministic at T=0:** only 198 of 500 byte-identical base requests gave the same answer (tuned 467/500; Q §1). Base decision metrics need 3 seeds, and the jury's "rerun must match within noise" (J1) needs this checked on our eval command.

### Added after supervisor review 16

3a. **Gate 1's general check at `--limit 100` is brittle and underpowered** (review 16 B1, checked with `geneval/power.py`).
   - `geneval/stats.py:145` needs ≥ 100 complete paired items per bench, so one HTTP error turns a bench into NO DATA and the call into MITIGATE. Use `--limit 115`.
   - At n = 100 and a paired item SD of 0.15–0.25, the one-sided 95% half-width is 2.5–4.1 points, wider than the 2-point margins (and IFEval's 3 at SD ≥ 0.20). A healthy adapter with Δ = 0 will often read INCONCLUSIVE, not NO DROP.
   - Proposal: Gate 1 passes on no CLEAR or LARGE DROP (NO DROP, or INCONCLUSIVE with Δ ≥ −2 points) plus reasoning on ≥ 90% of default-leg rows and no runaways. Keep strict NO DROP for Gate 2 at the quick tier (300–420 items per bench).
3b. **Three Step-0 specs would be built wrong as written** (review 16 B2).
   - **A0.1 trailing space.** §9.4 says the forced prefix runs "up to `<NAME>: `". Trained answers tokenize as `':'` (38) then `' yes'` (19690) / `' no'` (916) (`inek3/ege/research/round3/ecg-quality/q1_probe_design.out:18`). A trailing space in the prefix forces the off-distribution `yes`/`no` tokens (8628/1537). The prefix must end at `<NAME>:` with no space.
   - **A0.3 cannot "mask" one line.** Halo's SFT has no per-line loss mask (`vlm.py:79,141`), so `labels.py` can only drop or relabel a row. Relabelling (12SL-agreed SBRAD, SARRH as SR) and dropping the 585 rows with no rhythm statement is what is implementable without a collator patch.
   - **A0.6 blank target.** TASKS proposes "all nine lines no, no heart-rate line, an empty `\boxed{}`, one sentence". Agent Q argues against it: nine "no" lines are clinical claims about a heart, make an abstention look like a real read, and clash with HR first. Q's target is `Unreadable: no 12-lead ECG is visible in this image.` then `\boxed{}`. Decide before A0.6 is coded.

## Should change

3. **Rhythm shows no decision-level gain.** On yes/no decisions with a paired patient bootstrap, superclass +0.108 [0.083, 0.133] but rhythm −0.024 [−0.071, +0.025] (SR +0.09, SBRAD −0.26) (Q §1). The writeup and Gate 2 ("beats the pilot") should lead with decision metrics; AUROC from the independent probe second.
4. **Probe design (A0.1).** §9.4 says "forced assistant prefix up to `<NAME>: `". It must be independent: prefill `<|start|>assistant to=user<|message|>AFIB:` with no earlier statement lines and no reasoning, for base and tuned alike (Q §1, review 12 S2). Note also: base mid-range probabilities are 55 of 22,500, not 0 (Q, checked by t11). With HR first (A0.2) the token positions of any line-1 self-check and the abstain first-token check move (review 15 S2).
5. **Labels (A0.3).** Masking "SR: yes" under 60 bpm throws away signal: 12SL itself says SBRAD on 2,516 of the 2,551 such records, and PTB-XL's effective SBRAD cut is ~50 bpm. Q proposes relabelling to SBRAD where 12SL agrees (SBRAD rises to 15.3% of folds 1–8), counting SARRH as SR, and dropping the 585 training rows with no rhythm statement; pre-register one label set for fold 10 and report the other.
6. **Replay (E1.1/E0.2).** F: `--max-length 8192` drops long reasoning rows (check p99 length and 16k VRAM first, review 14 S2); keep tool rows where base answers without a call (today they are rejected, which teaches "always call"); add the single-letter MCQ slice (already in E0.2).

- **Gate 2 "beats the pilot" needs a defined metric** (review 16 S2): the pilot's inline AUROC is not comparable with A0.1's probe AUROC. Define Gate 2 on decision metrics (superclass macro-F1 > 0.424, Jaccard > 0.546, HR MAE < 4.04, rare-class recall), and/or re-score `checkpoint-123` once with the A0.1 probe (~$2).

## Smaller points

- §6.2 sliding window: the vision tower has 13 full-attention layers too, so "answer sees the image start only through 13 global layers" overstates it (Q §6). 1344×1008 is 1,969 tokens, 4.8 vs 7.2 px/mm; the A/B is the right test, with a non-inferiority rule set in advance.
- §3.3 costs agree with Q's: one epoch $51–75 at full res, $27–40 at 1344×1008.
- FT-PIPELINE §7.4 (line ~400) already keeps images inside `prompt`, so mixing with `tools_field: tools` keeps them; only the HF-upload portability (A0.4/U3.1) needs a format choice.
- opt side bet: agent O's estimate for opt-inkling is ~1.23× geomean (1.15–1.40), not 1.1–1.2× as §O3 says, with no proven 4-GPU compute path; no-go this week. No view yet on the opt-meta Glimmer kernels.
- Ege's task E0.1 merges `ege/research` into `work`: that is a push, which needs Ege's explicit OK.

## For Ege's own tasks (E0.x, E1.x)

- E0.2 is mostly done in agent R's copy (stratified `--limit`, runaway flag, path defaults, launch fixes); R's report will say what passed.
- E0.3 fold-10 split: TASKS' arithmetic (2,158 − 288 = 1,870; ~1,000 frozen + ~870 fresh) matches Ege's round-1 counts, but agent R found 218 fold-10 patients with several records, so the split must be patient-disjoint (see `rerun.md` and the README).
- E1.2 should also log the one-token routing probe (only with F's review-14 fixes in `forced_prefix.py`: no `python3 -I`, BPE-merged tool routes counted, greedy in route mode; done 8 Dec) from F's design (P(`=self`/`=user`/tool) at the first assistant token): it is nearly free and shows directly whether the route is fixed.
