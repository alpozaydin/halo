## General check: `base_low` (A) vs `base_s3_low` (B)

NO DROP = the one-sided 95% lower bound of B - A clears -margin (margins pre-registered per category). Scores are % (IFEval: prompt-level strict; DocVQA: ANLS x100). Each item is the mean of its seeds; CIs are paired bootstrap over items (10,000 resamples).

### By category (* = a category the jury's private check covers)

| Category | Benchmarks | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| instruction* | ifeval | 541 | -0.0 | [-1.3, +1.4] | -1.1 | -3.0 | **NO DROP** |
| knowledge* | mmlu_pro, mmlu | 2540 | -0.5 | [-1.7, +0.8] | -1.5 | -2.0 | **NO DROP** |
| math* | gsm8k, math500 (not pooled: aime2026) | 1819 | -0.3 | [-1.7, +1.1] | -1.5 | -2.0 | **NO DROP** |
| tool* | bfcl | 2196 | +0.2 | [-1.0, +1.5] | -0.8 | -2.0 | **NO DROP** |
| vision | chartqa, mmmu_val | 1847 | +0.8 | [-0.7, +2.3] | -0.5 | -2.0 | **NO DROP** |

### By benchmark

| Benchmark | Items x seeds | Dropped items (error rows A / B) | A | B | Delta (pt) | 95% CI | p (sign-flip) | Items for 80% power at 2 / 3 pt | Verdict |
|---|---|---|---:|---:|---:|---|---:|---|---|
| ifeval | 541 x 3 | 0 (0 / 0) | 23.0 | 23.0 | -0.0 | [-1.3, +1.4] | 1.000 | 389 / 173 | NO DROP |
| mmlu_pro | 1400 x 3 | 0 (0 / 0) | 65.0 | 65.0 | +0.0 | [-1.6, +1.6] | 1.000 | 1477 / 657 | NO DROP |
| mmlu | 1140 x 3 | 0 (0 / 0) | 66.1 | 65.1 | -1.1 | [-2.8, +0.8] | 0.267 | 1504 / 669 | INCONCLUSIVE |
| gsm8k | 1319 x 3 | 0 (0 / 0) | 76.7 | 75.9 | -0.7 | [-2.3, +0.9] | 0.396 | 1385 / 616 | INCONCLUSIVE |
| math500 | 500 x 3 | 0 (0 / 0) | 76.7 | 77.5 | +0.8 | [-1.8, +3.5] | 0.590 | 1431 / 636 | NO DROP |
| aime2026 | 30 x 3 | 0 (0 / 0) | 77.8 | 74.4 | -3.3 | [-13.3, +6.7] | 0.680 | 1345 / 598 | INCONCLUSIVE |
| bfcl | 2196 x 3 | 0 (0 / 0) | 64.8 | 65.0 | +0.2 | [-1.0, +1.5] | 0.722 | 1437 / 639 | NO DROP |
| chartqa | 1000 x 3 | 0 (0 / 0) | 56.7 | 57.5 | +0.8 | [-1.2, +2.8] | 0.446 | 1578 / 702 | NO DROP |
| mmmu_val | 847 x 3 | 0 (0 / 0) | 59.5 | 60.3 | +0.8 | [-1.3, +2.9] | 0.487 | 1530 / 680 | NO DROP |

### Behaviour (A -> B)

| Benchmark | Completion tokens | Truncated | Empty answer | Parse fail | Channel leak | Tool path |
|---|---|---|---|---|---|---|
| ifeval | 337 -> 337 | 0.0% -> 0.0% | 27.5% -> 27.5% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu_pro | 718 -> 716 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu | 410 -> 415 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| gsm8k | 275 -> 276 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| math500 | 966 -> 977 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| aime2026 | 4954 -> 4913 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| bfcl | 228 -> 229 | 0.0% -> 0.0% | 0.0% -> 0.0% | 25.2% -> 24.8% | 0.0% -> 0.0% | calls/item 0.81 -> 0.82; ATEM fallback 0.0% -> 0.0% |
| chartqa | 224 -> 222 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmmu_val | 668 -> 665 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
