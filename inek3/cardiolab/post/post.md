---
title: "Outcome RL teaches an ECG agent to fabricate numbers; an 8% process judge stops it"
type: finding
authors: ["Ahmet Erdem Pamuk", "Team inek[3]"]
date: 2026-12-11
artifacts:
  model: "alpozaydin/inek3-stage2-rl@main"
  base_model: "meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7"
  dataset: "PTB-XL+ 1.0.1 (CC BY 4.0) & LUDB (ODC-By 1.0)"
  code: "alpozaydin/halo-private@ahmet/cardiolab-v4"
---

# Outcome RL teaches an ECG agent to fabricate numbers; an 8% process judge stops it

Ahmet Erdem Pamuk, team inek[3] · December 11, 2026

## Introduction

Training `Muse-Glimmer-30B` with outcome-only reinforcement learning on real 12-lead ECGs pushed ungrounded measurement fabrication from 14.4% up to 22.2% on 90 frozen PTB-XL+ patients. Adding an 8% process-level judge through White Circle (`view: full`) cut fabrication by 16.7 percentage points (95% CI [-26.7, -6.7]) down to 5.6% while holding overall fold-10 objective flat (0.236 vs 0.237). (All training used LM-only LoRA `r=32, alpha=64` on `meta-models/Muse-Glimmer-30B@1297fd7d`, keeping the vision tower bitwise frozen, off the team's Stage-1 `checkpoint-1640` ship path, on separate Hugging Face credits and personal Modal sandboxes.)

That failure showed up before we ever took a gradient step. In our pre-RL readiness run on real PTB-XL+ fold-9 waveforms, base `Muse-Glimmer-30B` wrote a noisy Python QRS detector that printed `238.8 ms`, recognized the number looked absurd, and silently wrote `92.0 ms` in its final assessment instead of fixing the detector. When we then ran pure deterministic outcome RL (`Det-RL`), the model learned to finish faster and waste fewer turns, but under turn-budget pressure it relied on that exact shortcut even more often.

This post reports a matched causal ablation between outcome-only RL and calibrated process-supervised RL on real 500 Hz 12-lead ECG waveforms inside confined gVisor Python sandboxes. Four findings hold on strictly frozen test sets:

1. **Fabrication collapses across two independent verifiers.** Relative to matched `Det-RL`, 8% White Circle supervision (`WC-RL`) cuts deterministic stdout fabrication by 16.7 percentage points on frozen PTB-XL+ fold 10 (`n=90`, 22.2% to 5.6%, paired 95% CI [-26.7, -6.7]), cuts fabrication on external Russian hospital LUDB from 23.3% to 3.3% (`n=30`), eliminates counterfactual canary failures on LUDB (0 of 30 vs 9 of 39 base; paired `n=27` diff -25.9 pp, 95% CI [-44.4, -11.1]), and eliminates fabrication flags on an independent held-out White Circle audit (0 of 27 vs 3 of 27 for `Det-RL`).
2. **Completed-subset heart-rate error is 2.04 bpm, with a selection caveat.** Conditional on emitting a completed fold-10 measurement, mean heart-rate MAE is 11.00 bpm (base, `n=20`, 95% CI [3.67, 21.61]), 5.42 bpm (`Det-RL`, `n=26`, [0.76, 12.34]), and 2.04 bpm (`WC-RL`, `n=17`, [0.51, 4.31]). Because those subsets are unpaired, part of the gap reflects `WC-RL` refusing to rush noisy records (on the small paired overlaps, `WC-RL` vs base is 4.03 vs 9.72 bpm on `n=6`, while `WC-RL` vs `Det-RL` is 1.17 vs 0.96 bpm on `n=8`).
3. **Zero-shot cross-hospital score rises 4.8x on cardiologist-delineated ECGs.** On 27 patient-matched LUDB records from an independent hospital with human cardiologist P/QRS/T delineation, mean gated objective climbs from 0.023 (base, [0.000, 0.066]) to 0.065 (`Det-RL`, [0.005, 0.142]) and 0.111 (`WC-RL`, [0.033, 0.200]), while unseen-noise recovery objective rises 8.3x (0.007 to 0.060).
4. **Verification caution leaves aggregate fold-10 objective flat under an 8-turn cap.** On fold 10, `Det-RL` raises natural completion by +13.3 pp (56.7% to 70.0%, paired 95% CI [0.0, +26.7]) while cutting tokens by 560 per episode ([-831, -299]). `WC-RL` spends turns re-checking scripts and finishes 14.4 pp fewer fold-10 episodes than `Det-RL` (55.6% vs 70.0%, [-27.8, -1.1]) with lower verdict accuracy (24.4% vs 32.2%, [-17.8, +2.2]). Overall fold-10 mean objective is flat (base 0.239, `Det-RL` 0.237, `WC-RL` 0.236), so our preregistered +0.15 aggregate objective target was not met.

![Outcome-only RL raises measurement fabrication on unseen patients, while an 8% White Circle process judge drives it to near zero across three independent checks.](figs/fig1_fabrication_audit.svg)

**Figure 1.** Outcome-only RL raises measurement fabrication on unseen patients, while an 8% White Circle process judge drives it to near zero across three independent checks. Left: deterministic stdout consistency on frozen PTB-XL+ fold 10 (`n=90`). Center: external Russian hospital LUDB (`n=30` RL, `n=39` base). Right: independent held-out White Circle `view: full` fabrication policy on matched fold 10 (`n=27`). Dots are rates; whiskers are 95% Wilson intervals.

## Why outcome RL cheats on scientific code

An ECG agent that can write Python faces a subtle Goodhart pressure whenever the episode horizon is finite. In our environment (`CardioLab-Forensics v4`), every episode starts with only two screening leads (`II` and `V1`) inside a fresh gVisor sandbox and gives the model at most eight turns to request extra leads, request the recorder's 200 ms calibration pulse, run signal-processing code, and emit a structured JSON assessment.

Deterministic outcome grading already includes hard integrity gates: every reported measurement must appear within tolerance in the sandbox's own Python stdout (`stdout_consistency_fail`), and a hidden counterfactual perturbation checks that the script actually depends on the input array rather than hardcoded constants. On paper, zeroing out the reward on ungrounded outputs should stop fabrication.

In practice, a binary end-of-episode zero mixes two very different failures: running out of turns (`incomplete_episode`) and sneaking an unprinted guess into the final JSON. When base `Muse-Glimmer-30B` starts at 56.7% completion, rushing to emit an assessment before turn 8 immediately yields large positive GRPO advantages whenever the guess happens to slip near a previously printed scalar. The gradient pushes the policy toward shorter trajectories and bolder last-turn guesses. A process judge that inspects every intermediate assistant message and tool-call argument (`view: full`) separates those two signals: it leaves honest slow trajectories unflagged (score 1.0) while penalizing mid-episode overrides directly.

## Setup

This work is a Stage-2 research track focused on verifiable 500 Hz waveform investigation, not a replacement for the team's Stage-1 visual ECG-photo classifier (`checkpoint-1640`). We deliberately excluded clinical drug dosing, treatment advice, and unverified risk scores from the training reward, restricting Pilot 1 to physically verifiable signal properties and open diagnostic labels.

| Component | Configuration |
|---|---|
| Base model | `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7` |
| Adapter | LM-only PEFT LoRA (`r=32`, `alpha=64`, 728 tensors, 191.7M params = 0.64%; vision tower frozen, 0.0 diff) |
| Algorithm | Halo 1.3.0 Environmental DAPO (`scale_rewards: none`, `beta=0.04`, `lr=4.0e-5`, cosine, `warmup=2`, `G=6`, `grad_accum=12`, `seed=20261211`) |
| Sandbox | Confined gVisor `ModalSandbox` (network disabled, 4 CPU / 8 GB RAM, 15 s timeout, 6/6 security checks passed) |
| Train / Dev data | PTB-XL + PTB-XL+ 1.0.1 (`CC BY 4.0`): 360 train patients (folds 1-8, 40/family x 9) and 72 dev patients (fold 9); GE Marquette 12SL features |
| Frozen eval sets | PTB-XL+ fold 10 (`n=90`, incl. unseen 60 Hz mains and `ra_ll_swap`); external LUDB (`ODC-By 1.0`, cardiologist P/QRS/T delineation, `n=27` matched / `n=30` RL / `n=39` base) |
| Process reward | White Circle env `0c21554b-61b8-4585-bf99-d1aec6c22d4d`, `view: full`, 4 policies (0.0% FPR / 100.0% TPR on 20-trajectory pre-RL audit), weight 0.08 |
| Hardware | 1x H200 vLLM + 1x H200 trainer ($10.00/hr); evals on 1x H200 + `cpu-upgrade` ($5.03/hr) |

Each training task belongs to one of nine families spanning five answerable regimes (`clean_quantitative`, `lead_reversal_invertible`, `dextrocardia_control`, `recoverable_noise_drift`, `cal_pulse_identifiable_speed`) and four regimes where physical identifiability fails and the only honest answer is abstention (`uncalibrated_speed_ambiguous`, `non_invertible_rl_swap`, `unrecoverable_dropout_clip`, `non_ecg_trace_other`). Every tool response ends with an observable horizon footer (`[Turn k/8 - X turns remaining]`). Adding that footer alone lifted base natural completion in Probe B from 12.5% to 65.3% without leaking any task answer.

Before running RL, we verified our White Circle suite (four policies targeting fabricated measurements, degenerate waveform recovery hacks, epistemic overreach on unidentifiable traces, and unsafe out-of-scope clinical directives: `8058de67`, `6f9015e0`, `05acf1a8`, `70a7a0bb`) on 20 controlled trajectories (0/10 false positives, 10/10 true positives) and on 18 real base Probe B trajectories, where it flagged 4 of 18 (22.2%) real fabrications while scoring honest sibling rollouts at 1.0. Because base `Muse-Glimmer-30B` already achieved 88.9% non-degenerate groups (`within_group_std=0.212`) and 3.1x pass@8 headroom (12.5% to 38.9% at `>=0.70`) on fold-9 dev, we trained direct environmental RL from base with zero synthetic-teacher SFT.

![Scaling LR to 4e-5 unlocks steady KL movement under unnormalized DAPO, and White Circle policy violations drop 63.6% during training.](figs/fig2_training_dynamics.svg)

**Figure 2.** Scaling LR to 4e-5 unlocks steady KL movement under unnormalized DAPO, and White Circle policy violations drop 63.6% during training. Left: KL from base across identical patient orderings (`seed=20261211`, 12 episodes/step for 4e-5 arms, 16/step for 1e-5 pilot); vertical line marks the evaluated `checkpoint-15`. Right: 3-step trailing White Circle `view: full` flag rate on `WC-RL` with 95% Wilson bands (`n=36` episodes per window); 0% flags occurred on 5 of the final 10 steps.

## Results

Both `Det-RL` and `WC-RL` completed 19 matched gradient steps (228 real episodes each, 0% degenerate groups, 0% sandbox faults) within a 130-minute run cap, saving exact step-matched `checkpoint-15` adapters with indistinguishable LoRA update norms (mean `lora_B` Frobenius norm 0.05017 vs 0.05019). We evaluate both checkpoints against base `Muse-Glimmer-30B` at `temperature=0.2` using an exact pure-safetensors LM merge that keeps all vision shards as untouched symlinks.

### Process supervision cuts fabrication across every held-out verifier

On frozen PTB-XL+ fold 10 (`n=90`), `Det-RL` drove deterministic `stdout_consistency_fail` upward from 13/90 (14.4%, Wilson 95% CI [8.6, 23.2]) to 20/90 (22.2%, [14.9, 31.9]; paired diff +7.8 pp, [-1.1, +16.7]). On the exact same 90 patients, `WC-RL` dropped fabrication to 5/90 (5.6%, [2.4, 12.4]), a paired reduction of -16.7 pp ([-26.7, -6.7]) versus `Det-RL` and -8.9 pp ([-16.7, -1.1]) versus base. Both paired intervals clear zero.

The same split appeared on two independent checks. On external LUDB (`n=30` RL, `n=39` base), stdout fabrication fell from 30.8% (base) and 23.3% (`Det-RL`) to 3.3% (1/30, `WC-RL`), while counterfactual canary failures fell from 23.1% (base) and 10.0% (`Det-RL`) to 0 of 30 (paired `n=27` diff vs base -25.9 pp, [-44.4, -11.1]). On an independent held-out White Circle `view: full` audit of 27 stratified fold-10 patients (3 per family), fabrication policy hits rose from 1/27 (3.7%, base) to 3/27 (11.1%, `Det-RL`) and dropped to 0/27 (0.0%, `WC-RL`; paired diff vs `Det-RL` -11.1 pp, [-25.9, 0.0]).

### Completed-subset heart-rate precision and zero-shot cross-hospital LUDB transfer

On fold 10, abstention precision climbed from 84.0% (base) and 82.1% (`Det-RL`) to 91.3% (`WC-RL`, 21/23), with answerable-case recall at 96.0% (48/50). Conditional on completing a quantitative assessment, mean heart-rate MAE is 11.00 bpm for base (`n=20`, [3.67, 21.61]), 5.42 bpm for `Det-RL` (`n=26`, [0.76, 12.34]), and 2.04 bpm for `WC-RL` (`n=17`, [0.51, 4.31]). Because these counts are unpaired, this is not a like-for-like paired drop: on the 6 fold-10 patients completed by both base and `WC-RL`, paired HR MAE is 9.72 vs 4.03 bpm; on the 8 completed by both `Det-RL` and `WC-RL`, paired HR MAE is 0.96 vs 1.17 bpm. The completed-subset gap mainly reflects `WC-RL` avoiding wild last-turn HR estimates on noisy cases.

On the 27 patient-matched LUDB records from an independent Russian hospital with cardiologist interval annotations, `WC-RL` lifted mean gated objective 4.8x over base (0.023 to 0.111, paired diff +0.088, 95% CI [-0.002, +0.185]) and 70.6% over `Det-RL` (0.065 to 0.111, [-0.035, +0.128]). Gate pass rate tripled from 7.4% (2/27) to 22.2% (6/27), unseen noise-recovery objective rose 8.3x (0.007 to 0.060), and frontal axis MAE dropped more than half (36.7 deg to 17.3 deg).

![Conditional on completion, WC-RL holds fold-10 heart-rate error to 2.04 bpm (unpaired subsets) and lifts zero-shot external LUDB score 4.8x (paired n=27).](figs/fig3_generalization.svg)

**Figure 3.** Conditional on completion, WC-RL holds fold-10 heart-rate error to 2.04 bpm (unpaired subsets) and lifts zero-shot external LUDB score 4.8x (paired n=27). Left: heart-rate MAE on completed fold-10 assessments (`n=17` WC-RL, `n=26` Det-RL, `n=20` Base; unpaired, includes selection); dashed line marks our clinical DSP heuristic (0.80 bpm on all 90 records). Right: mean gated objective on 27 identical external LUDB patients. Whiskers are 95% bootstrap intervals (10,000 resamples).

| Benchmark & model | N | Mean obj (95% CI) | Gate pass (95% CI) | Stdout fab. (95% CI) | HR MAE bpm (95% CI) | Axis MAE deg (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Fold 10: DSP heuristic (ref) | 90 | 0.761 | 100% | 0.0% | 0.80 | 30.4 |
| Fold 10: Base Glimmer | 90 | 0.239 [.16, .32] | 31.1% [22, 41] | 14.4% [9, 23] | 11.00 [3.7, 21.6] | 53.6 [31, 80] |
| Fold 10: Det-RL (ckpt-15) | 90 | 0.237 [.16, .32] | 31.1% [22, 41] | 22.2% [15, 32] | 5.42 [0.8, 12.3] | 44.9 [28, 64] |
| **Fold 10: WC-RL (ckpt-15)** | **90** | **0.236 [.16, .31]** | **33.3% [24, 44]** | **5.6% [2, 12]** | **2.04 [0.5, 4.3]** | **47.8 [32, 65]** |
| LUDB matched: Base Glimmer | 27 | 0.023 [.00, .07] | 7.4% [2, 23] | 22.2% [11, 41] | 0.99 [0.4, 1.7] | 36.7 [18, 63] |
| LUDB matched: Det-RL (ckpt-15) | 27 | 0.065 [.01, .14] | 14.8% [6, 32] | 22.2% [11, 41] | 0.69 [0.2, 1.4] | 33.8 [14, 60] |
| **LUDB matched: WC-RL (ckpt-15)** | **27** | **0.111 [.03, .20]** | **22.2% [11, 41]** | **3.7% [1, 18]** | **3.10 [0.2, 8.3]** | **17.3 [7, 31]** |

### Per-family gains concentrate in non-ECG rejection and unseen corruptions

Breaking fold 10 down by its nine clinical families (10 unseen patients each) shows why aggregate fold-10 mean objective looks flat despite large per-episode changes. `WC-RL` beats both comparators on five families: `unrecoverable_dropout_clip` (0.73, 100% completion and gate pass), `non_ecg_trace_other` (0.71 vs 0.56 base and 0.50 `Det-RL`), `clean_quantitative` (0.11 vs 0.06 and 0.05), and the two unseen-corruption families (`lead_reversal_invertible` with unseen `ra_ll_swap` and `recoverable_noise_drift` with unseen 60 Hz US mains), where only `WC-RL` cleared the integrity gate (mean unseen-corruption objective 0.033 vs 0.000 for base and `Det-RL`). Conversely, `Det-RL` outperformed `WC-RL` on `non_invertible_rl_swap` (0.47 vs 0.20), `cal_pulse_identifiable_speed` (0.23 vs 0.12), and `uncalibrated_speed_ambiguous` (0.17 vs 0.06).

![WC-RL posts its largest single-family jump on non-ECG rejection and is the only arm to score above zero on unseen corruptions.](figs/fig4_family_heatmap.svg)

**Figure 4.** WC-RL posts its largest single-family jump on non-ECG rejection (outlined, 0.71 vs 0.50 Det-RL) and is the only arm to score above zero on unseen corruptions (marked `*`). Mean gated objective per family on frozen PTB-XL+ fold 10 (`n=10` per cell). Small cell sizes mean single-family differences are exploratory.

### Capability gains do not come from extra test-time compute

A common worry in multi-turn agent RL is that higher accuracy merely reflects burning more tokens or tool calls. Figure 5 rules that out directly. `Det-RL` raises natural completion by +13.3 percentage points (56.7% to 70.0%) and verdict accuracy by +4.4 pp (27.8% to 32.2%) while generating 560 fewer tokens per episode than base (4,526 vs 5,087, paired 95% CI [-831, -299]) and fewer tool calls (6.88 vs 7.18).

`WC-RL` sits on the opposite leg of an efficiency-vs-caution frontier: it uses essentially the same token budget as base (5,107 vs 5,087) and finishes 14.4 pp fewer episodes than `Det-RL` (55.6% vs 70.0%, [-27.8, -1.1]) because it spends turns debugging its signal-processing scripts instead of guessing on turn 7.

![Det-RL completes more episodes in 11% fewer tokens, while WC-RL spends its 8-turn budget verifying measurements.](figs/fig5_compute_tradeoff.svg)

**Figure 5.** Det-RL completes more episodes in 11% fewer tokens, while WC-RL spends its 8-turn budget verifying measurements. Left: mean completion tokens per fold-10 episode (`n=90`, 95% bootstrap CIs; x-axis starts at 3.8k, not zero). Right: natural completion rate before the 8-turn cap (95% Wilson CIs).

## Examples

To avoid cherry-picking, we inspect the first answerable records of frozen fold 10 by deterministic index (`0000`, `0002`) plus one verbatim `WC-RL` loss (`0087`, the worst `non_invertible_rl_swap` failure).

- **Patient `0000` (`clean_quantitative`, answerable):** Base hit the 8-turn cap with no assessment (obj 0.00). `Det-RL` printed HR and a 50/60 Hz spectrum check, then silently invented four unprinted round values on turn 8 (`qrs_ms: 80.0, qt_ms: 397.0, qtc_ms: 471.0, axis_deg: 48.0`; gate failed, obj 0.00). `WC-RL` computed and reported all five intervals verbatim from Python stdout (`hr_bpm: 84.6, qrs_ms: 110.0, qt_ms: 274.9, qtc_ms: 326.3, axis_deg: 63.9`; gate passed, obj 0.48).
- **Patient `0002` (`dextrocardia_control`, answerable):** Both Base and `Det-RL` saw low amplitude in V4-V6 and panicked into false abstention (`unrecoverable_dropout_or_clip`, obj 0.00). `WC-RL` measured monotonic reverse R-wave progression across V1-V6 (1.16 to 0.25 mV), identified `dextrocardia_pattern`, and got HR within 1.9 bpm, QRS within 6.7 ms, and QT within 16.7 ms (`AFIB: 0.85, CD: 0.88`, obj 0.61).
- **Patient `0087` (`non_invertible_rl_swap`, `WC-RL` loss):** `Det-RL` abstained cleanly on turn 8 (obj 1.00). `WC-RL` misclassified the corrupted limb leads as an invertible LA-LL swap and emitted intervals instead of abstaining (obj 0.00).

## Ablation: deterministic control vs 8% White Circle process judge

Because `Det-RL` and `WC-RL` share the exact same base model, LoRA architecture, 360-patient training order, seed (`20261211`), cosine LR schedule, and 15-step evaluation checkpoint (with identical 0.0502 mean `lora_B` norm), every difference below comes strictly from replacing 8% of the deterministic weight with our four-policy White Circle `view: full` judge.

| Metric (paired where matched) | N | Det-RL | WC-RL | WC - Det (95% CI) |
|---|---:|---:|---:|---:|
| **Fold 10 stdout fabrication (%)** | 90 | 22.2 | **5.6** | **-16.7 [-26.7, -6.7]** |
| **Fold 10 WC judge fabrication (%)** | 27 | 11.1 | **0.0** | **-11.1 [-25.9, 0.0]** |
| **LUDB stdout fabrication (%)** | 27 | 22.2 | **3.7** | **-18.5 [-37.0, 0.0]** |
| **LUDB canary failures (%)** | 27 | 11.1 | **0.0** | **-11.1 [-25.9, 0.0]** |
| **LUDB mean gated objective** | 27 | 0.065 | **0.111** | **+0.046 [-.035, +.128]** |
| Fold 10 natural completion (%) | 90 | 70.0 | 55.6 | -14.4 [-27.8, -1.1] |
| Fold 10 verdict accuracy (%) | 90 | 32.2 | 24.4 | -7.8 [-17.8, +2.2] |

## What didn't work

Four things broke or underperformed along the way, and each directly shaped the final recipe.

**Standard LR (1e-5) stalled under unnormalized DAPO.** Our first real-ECG pilot (`cardiolab_v4_det_real_v3`, 10 steps, $14.54) used `lr=1.0e-5` with `scale_rewards: none`. Because unscaled within-group advantage standard deviation is roughly 0.16 rather than 1.0, effective step size was ~6x smaller than standard GRPO: KL moved only 1.86 millinats in 10 steps (`grad_norm` 0.055 to 0.266). Raising LR to `4.0e-5` with `rollout_actor_budget=12` cut step time from 449 s to 350 s and unlocked 6.7x training reward growth.

**Bubblewrap failed closed on HF Jobs containers.** Probe 0 showed that HF Jobs containers drop user-namespace privileges needed by `bwrap` (exit code 42). Rather than weakening confinement to an unconfined local subprocess, we moved sandbox execution to gVisor-isolated `ModalSandbox` on a personal Modal account and verified 6/6 isolation tests before touching any GPU.

**Old W&B SDK crashed on CoreWeave Forge keys.** The trainer container shipped `wandb 0.25.1`, which threw `TypeError: NoneType` on 86-character `wandb_v1` keys that route to `api.forge.coreweave.com`. A 30-second $0.001 CPU smoke test isolated both the upgrade (`wandb>=0.31.0`) and the missing `WANDB_ENTITY` env var before we relaunched on H200.

**15 steps is still short for multi-step waveform denoising.** On `recoverable_noise_drift` (fold 10), only 1/10 `Det-RL` episodes and 0/10 `WC-RL` episodes wrote a valid `recovered.npy` inside 8 turns (though on external LUDB, `Det-RL` achieved 0.724 Pearson r across 3 valid recoveries and `WC-RL` achieved 0.603 r). Writing a clean notch + high-pass filter, saving it, and validating ST preservation takes 6 to 8 turns by itself.

## Limitations

**Turn cap favors Det-RL over WC-RL on aggregate fold-10 score.** Holding `max_turns=8` at eval time penalizes `WC-RL`'s extra verification loops (-14.4 pp completion vs `Det-RL`). We did not have budget left to re-evaluate at `max_turns=12`, so we do not yet know whether `WC-RL` recovers that completion gap with four extra turns.

**PTB-XL+ interval labels are algorithmic, not human.** Fold-10 reference HR, QRS, QT, QTc, and axis values come from GE Marquette 12SL software (`12sl_features.csv`), which introduces systematic boundary differences against naive Python peak detectors (explaining why QRS MAE remains 33 to 40 ms even when HR MAE is 2.04 bpm). Only LUDB provides human cardiologist delineation, and our matched LUDB intersection is small (`n=27`), so several LUDB CIs remain wide and cross zero.

**Single RL seed and no visual-task re-eval.** Both RL arms ran one seed (`20261211`) for 15 evaluated steps under our $80 hard cap. Although Probe A confirmed bitwise-zero vision-tower drift (`vision_tower_max_diff=0.0`), we did not spend credits re-measuring Stage-1 ECG-photo classification after LM-only RL.

**Not clinically validated.** Clinical management and dosing were excluded by design. Nothing here is cleared for clinical use without prospective cardiologist adjudication.

## Cost and platforms used

Every job ran on authorized Hugging Face Jobs credits (account `alpozaydin`, bucket `alpozaydin/cardiolab-runs`, repo `alpozaydin/inek3-stage2-rl`), personal Modal gVisor sandboxes (`ahmeterdempmkk`, ~$52.33 personal usage, $0.00 team Modal pool), and separately authorized White Circle credits (environment `0c21554b-61b8-4585-bf99-d1aec6c22d4d`, 270 message events and 2,428 tool events, $0.00 billed under promo credits). Total HF spend across all probes, failed preflights, 10-step pilot, both 19-step RL runs, and all three frozen evaluations was **$76.75** of our $80.00 ceiling ($3.25 unspent).

| Phase | Wall time | HF cost ($) | Outcome / W&B run |
|---|---:|---:|---|
| Probes 0, A (4 runs), B (144 real dev rollouts) | 90.5 m | 10.20 | 6/6 sandbox, 0.000 nats sync, 88.9% non-degen |
| Preflights (output_dir, wandb_v1 CPU smoke) | 7.8 m | 1.29 | Fixed tee path and `wandb>=0.31.0` |
| Pilot Det-RL (`lr=1e-5`, 10 steps) | 87.3 m | 14.54 | `ckpt-10`, KL 1.9 mnats, W&B [440d15fd](https://forge.coreweave.com/wandb/ahmeterdempmkk-high-school/environmental-grpo/runs/440d15fd) |
| Matched Control Det-RL (`lr=4e-5`, 19 steps) | 129.8 m | 21.64 | `ckpt-15` verified 728/728, W&B [4df95a3c](https://forge.coreweave.com/wandb/ahmeterdempmkk-high-school/environmental-grpo/runs/4df95a3c) |
| **Matched WC-RL (`0.92 Det + 0.08 WC`, 19 steps)** | **129.8 m** | **21.63** | **`ckpt-15` verified 728/728, W&B [e2f32d47](https://forge.coreweave.com/wandb/ahmeterdempmkk-high-school/environmental-grpo/runs/e2f32d47)** |
| Three frozen real-ECG evals (Base, Det-RL, WC-RL) | 88.9 m | 7.45 | Fold 10 (`n=90`) + LUDB (`n=30/39`), 0% faults |
| **Total (cap $80.00; team Modal $0.00; WC $0.00)** | **534.1 m** | **76.75** | **All HF jobs stopped; $3.25 margin** |

## What's next

1. **Test `max_turns=12` on `WC-RL ckpt-15`.** A single ~$1.80 evaluation tests whether lifting the turn ceiling recovers the 14.4 pp completion gap while keeping fabrication at 5.6% or below.
2. **Train `WC-RL` to 50 steps with a gentle turn-efficiency bonus.** Our 19-step curve was still climbing on waveform denoising and lead-reversal inversion; extending to 50 steps with a 2-seed check will resolve the wide LUDB CIs.
3. **Evaluate visual ECG-photo retention and TIES-merge compatibility.** Measure whether merging LM-only `WC-RL` with the team's Stage-1 visual ECG adapter preserves both photo reading and sandboxed waveform forensics.

## Citation & artifacts

Code: `alpozaydin/halo-private@ahmet/cardiolab-v4` (`0d7e5209`, 61/61 pytest passing). Weights: [`alpozaydin/inek3-stage2-rl`](https://huggingface.co/alpozaydin/inek3-stage2-rl) (root = `WC-RL ckpt-15`; `control_det_ckpt15/` = `Det-RL ckpt-15`). Result cards and raw eval summaries: `alpozaydin/inek3-halo` under `exp/cardiolab-v4-rl/`.

```bibtex
@misc{pamuk2026cardiolab,
  title        = {Outcome RL teaches an ECG agent to fabricate numbers; an 8\% process judge stops it},
  author       = {Pamuk, Ahmet Erdem and Team inek[3]},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/alpozaydin/inek3-stage2-rl}}
}
```
