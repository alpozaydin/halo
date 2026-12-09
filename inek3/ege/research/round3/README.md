# Round 3: the pilot's weaknesses and how to overcome them (8 Dec 2026)

Ege's round-3 research for inek[3] (ft-meta, Muse Glimmer 30B, ECG photo reader). **CPU-tested only; nothing here has run on a GPU.**

| File | What it is |
|---|---|
| `README.md` (this file) | The synthesis |
| [`forgetting.md`](forgetting.md) + `forgetting/` | Why the pilot LoRA collapses on general tasks; the route-token mask patch; the discriminating GPU run (designed, not run) |
| [`ecg-quality.md`](ecg-quality.md) + `ecg-quality/` | AUROC comparison, blank-input answers, rare classes and D7, SR under 60 bpm, photo, resolution, token cost (scripts with outputs) |
| [`rerun.md`](rerun.md) + `rerun/` | Fixes to the general-eval harness and demo (applied in this branch's second commit), jury-rerun blockers and patches B1–B5 for `work` |
| [`pipeline-review.md`](pipeline-review.md) | Alp's FT-PIPELINE.md and TASKS.md (inek3-halo 1f03747) checked against round 3 |
| [`opt-inkling.md`](opt-inkling.md) + `opt-inkling/` | The Inkling-2-Small dequant-kernel idea: estimate and go/no-go |

Each report was audited by an independent reviewer (Gemini via Antigravity) and corrected before this push.

Four research agents (F forgetting, Q ecg-quality, R rerun, O opt-inkling), each audited by Antigravity (reviews 12–17). Nothing was launched on a GPU, nothing was pushed or posted. Every number below is in the agents' reports with its script; "verified" means Claude (t11) or Antigravity re-ran or re-read it independently.


## 1. Forgetting: the cause and the fix

**Cause (about 85% confident; mechanism verified in Halo's code and test).** Glimmer opens every assistant turn with `<|start|>assistant to` and then one token picks the route: `=self` (reason first), `=user` (answer directly) or a tool name (call a tool). The pilot config (`assistant_message_template: "<|start|>assistant"`, `include_marker: True`, `halo/data/completion_spans.py:26`) puts that route token inside the SFT loss. Halo's own test asserts it (`tests/cpu/models/test_muse_glimmer_support.py:497-504`). All 2,000 rows trained `=user`, while base chooses `=self` on 100% of ECG inputs. So the adapter learned "always answer directly", at every effort level: it stops reasoning and stops calling tools (BFCL answers become prose with invented results).

**The skill looks intact; the adapter skips the work.** LoRA scores sit in the published no-chain-of-thought band for strong models (GSM8K 0.37, MATH 0.25). When it does write a worked answer it is mostly right: GSM8K 7/7 worked vs 15/53 not worked; MATH 3/4 vs 12/56 (MATH n too small to carry weight). Real weight damage is not ruled out; the GPU run below settles it.

**Fixes, in order:**
1. **Mask the route token on ECG rows.** A ~25-line opt-in Halo patch (`r3/forgetting/mask-turn-start-route.patch`, `HALO_MASK_TURN_START_ROUTE=76976`) drops only the turn-opening `=user` label on image rows; replay rows keep `=self` and tool routes. Changing the config alone cannot do this (the marker itself is then in the loss). It refuses packed multi-conversation sequences (packing is off in our config). ECG eval then pre-fills `to=user`. Risk: in free generation the masked adapter may reason first on an ECG and then answer in a state it never trained, so the free-generation ECG read must be checked once. CPU test written, not run (no torch locally).
2. **~25% self-replay** from base Glimmer with reasoning and tool calls, plus a single-letter multiple-choice slice, keeping some tool rows where base answers without a call, `max_length` chosen from the measured p99 (8k/12k/16k).
3. **Adapter scaling at serve time** as a safety net.
Not recommended: KL/self-distillation (needs a second 60 GB model, untested on Glimmer with images), DoRA.

**Discriminating GPU run (designed, not launched, ~$5–8 on one B200):** route-token probe, LoRA forced to reason first, base forced to answer directly, scaled adapters, low leg. Scripts fixed after review 14 (container imports, BPE-merged tool routes, greedy route mode).

## 2. ECG-side weaknesses

| Problem | Measured | Fix | Cost to verify |
|---|---|---|---|
| AUROC not like for like | Base inline P(yes) saturated (55 of 22,500 mid-range; tuned 57.7%, verified). On decisions only: superclass +0.108 [0.083, 0.133]; **rhythm −0.024 [−0.071, +0.025], no gain** | Independent per-class probe (prefill `…to=user<|message|>AFIB:`, no earlier lines, **no trailing space**), same for both models; lead the writeup with decision metrics | ~$2–4 |
| Base not reproducible at T=0 | 198 of 500 identical answers on byte-identical requests (tuned 467/500) | Base decision metrics over 3 seeds; check the jury's "rerun within noise" on our eval command | in eval |
| Blank / no-image hallucination | Only 1–2 distinct requests behind the "1,000 rows" (verified) | ~3% abstain rows: blank and grid-only paper, non-ECG images, unreadable renders; target `Unreadable: no 12-lead ECG is visible in this image.` then `\boxed{}` | <$1 on ~200 varied controls |
| Rare classes, gate D7 | HYP 0/64, SBRAD 0/17; mostly the operating point (STACH 0.69 sensitivity at 0.93 specificity with a threshold fit on half of fold 9, post hoc); AFIB not rescued by any threshold; HR shrinks to the mean (pred = 11.1 + 0.863 × true) | Relabel, oversample (STACH ~2.5×, AFIB ~1.5×, HR > 105 tail), HR first | v2 pilot $5–18 |
| SR under 60 bpm | 2,551 records (261 in fold 10); 12SL says SBRAD on 2,516 | Relabel to SBRAD where 12SL agrees, SARRH as SR, drop 585 no-rhythm rows (per-line masking is not possible in Halo) | $0 |
| Photo per-class loss | CD: threshold shift (AUROC, F1 unchanged); AFIB drop is noise | One shared threshold, more photo styles | $0 |
| Resolution / 2,048 window | 1344×1008 = 1,969 tokens (fits), 2.17× cheaper, 4.8 vs 7.2 px/mm; vision tower has full-attention layers, so "half the ECG is lost" is weaker than claimed | A/B with a non-inferiority rule set in advance | ~$5 |
| Token cost | 4,273 tokens per full-res row (exact) | One epoch: $51–75 full res, $27–40 at 1344×1008 | — |

## 3. Jury rerun and Ege's harness

- **Ege's general-eval harness v3** (local copy + `r3/rerun/patches/geneval-v3.diff`): stratified `--limit`, runaway rows scored 0 (a scorer bugfix; margins unchanged), forced-prefix and routing probe, adapter scales, MCQ replay, `--ids-from`, stricter base reuse, path defaults, Alp's launch fixes, pinned image tag `vllm-0.32.0-1.3.0` (same digest as `vllm-0.32.0` on 8 Dec). Tests after the review 17 B1 fix (route mode now classifies by token text, so merged tool tokens like `=get` count as tool calls, greedy settings): 104 passed / 3 skipped with cached data, 81/26 without, 103/4 in the pushed layout (earlier counts verified by t11 and Antigravity).
- **Demo backend** had the same launch bugs; fixed, 4 tests pass.
- **The 14:56 UTC cancellation**: not the timeout, no crash trace. Alp should check `modal app list`, app logs and the workspace spend limit. v3 writes a heartbeat file.
- **Alp's branch (patches B1–B5, 35 tests pass):** one dataset with `images: [img]` on ECG rows and `[]` on replay rows (two separate dataset entries drop `images` with only a logged warning in `corpus.py`; reproduced with Halo's code). Alp's current path-in-prompt format works on Modal; B4's embedded `images` column is what the public HF dataset (U3.1) needs; seeds, resume key, one `run_eval` command; pin the floating image tag in `ecg_pipeline.py:29`. B5 keeps pilot placeholders (`max_length: 4608`, `test_size: 0.02`): do not run v2 with B5 verbatim.
- **Fresh items: the fold-10 split must be by patient.** EVAL-PLAN makes all ~1,900 unprobed fold-10 records the frozen eval, which would leave nothing unseen for fresh items; TASKS E0.3 already reserves ~870. 218 patients have several records, so the split must be by patient. Recommendation: R's patient-disjoint split with Alp's ~1,000 eval / ~870 fresh ratio, which keeps more rare rhythms in the fresh pool (R's 1,410/460 leaves SBRAD 7, STACH 15).
- **Offline GRPO on images** refuses the effort and tools columns; a system-message effort line renders identically (jinja2 only).
- **Licences** of the new MCQ replay sources need a team call: ARC is CC-BY-SA-4.0, OpenBookQA names none.

## 4. Alp's FT-PIPELINE.md / TASKS.md

Good plan; full comments in `review-ft-pipeline.md` (review 16 PASS). The changes that matter most:
1. Add a masked arm to the v2 pilot (route token), not replay alone.
2. Gate 1: `--limit 115`, pass on "no CLEAR or LARGE DROP" (at n = 100 a healthy adapter often reads INCONCLUSIVE); strict NO DROP at Gate 2.
3. A0.1 prefix must end at `<NAME>:` with no space; A0.3 relabel instead of mask; A0.6 use the `Unreadable:` target.
4. Measure blank abstention on ~200 varied controls; plan for AFIB missing its 0.30 sensitivity.
5. Define Gate 2's "beats the pilot" on decision metrics.

## 5. opt-inkling dequant kernel

Real bottleneck (0.9 s of a 1.64 s step at 1k), but geomean ~1.23× (1.15–1.40) over the sweep, no proven 4-GPU compute path (Modal multi-GPU broken in a kit file; HF `h200x4` unverified), high uniqueness risk, ~$120–290 to measure. **No-go this week** unless someone off the ECG path owns it and Ege approves the money.

## 6. What still needs a decision

Untested on a GPU so far: the forced/route paths through vLLM, the mask patch's effect, three adapters in B200 memory, the Halo loader on the B4 export, the free-generation ECG read under the mask.

GPU runs (none launched; each needs a yes, and Alp holds the team budget):
- R's GPU smoke of harness v3, ~$2–3, first.
- F's discriminating run, ~$5–8, after the smoke. It uses harness v3's `forced.py`, which supersedes F's standalone `forced_prefix.py` (review 17 B1 fixed 8 Dec).

This branch (`ege/round3`, from `ege/research` 6df7d7af, which stays unchanged because FT-PIPELINE pins it) holds this research in its first commit and applies `rerun/patches/geneval-v3.diff` and `rerun/patches/demo-v3-backend.diff` to `inek3/ege/general-eval` and `inek3/ege/demo/backend` in its second, so they can be reverted alone. Both are CPU-tested only.


