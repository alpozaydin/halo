## General check: `base_default` (A) vs `base_s3_default` (B)

NO DROP = the one-sided 95% lower bound of B - A clears -margin (margins pre-registered per category). Scores are % (IFEval: prompt-level strict; DocVQA: ANLS x100). Each item is the mean of its seeds; CIs are paired bootstrap over items (10,000 resamples).

### By category (* = a category the jury's private check covers)

| Category | Benchmarks | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| instruction* | ifeval | 541 | -0.9 | [-2.2, +0.4] | -1.9 | -3.0 | **NO DROP** |
| knowledge* | mmlu_pro, mmlu | 2540 | +0.6 | [-0.6, +1.7] | -0.4 | -2.0 | **NO DROP** |
| math* | gsm8k, math500 (not pooled: aime2026) | 1819 | -0.4 | [-1.7, +1.0] | -1.5 | -2.0 | **NO DROP** |
| tool* | bfcl | 2196 | -0.6 | [-1.9, +0.7] | -1.7 | -2.0 | **NO DROP** |
| vision | chartqa, mmmu_val | 1847 | +0.6 | [-0.8, +2.1] | -0.5 | -2.0 | **NO DROP** |

### By benchmark

| Benchmark | Items x seeds | Dropped items (error rows A / B) | A | B | Delta (pt) | 95% CI | p (sign-flip) | Items for 80% power at 2 / 3 pt | Verdict |
|---|---|---|---:|---:|---:|---|---:|---|---|
| ifeval | 541 x 3 | 0 (0 / 0) | 24.7 | 23.8 | -0.9 | [-2.2, +0.4] | 0.219 | 349 / 155 | NO DROP |
| mmlu_pro | 1400 x 3 | 0 (0 / 0) | 67.6 | 68.4 | +0.8 | [-0.8, +2.3] | 0.358 | 1384 / 616 | NO DROP |
| mmlu | 1140 x 3 | 0 (0 / 0) | 69.4 | 69.7 | +0.3 | [-1.4, +2.0] | 0.739 | 1353 / 602 | NO DROP |
| gsm8k | 1319 x 3 | 0 (0 / 0) | 80.0 | 79.7 | -0.3 | [-1.8, +1.2] | 0.745 | 1253 / 557 | NO DROP |
| math500 | 500 x 3 | 0 (0 / 0) | 80.1 | 79.5 | -0.6 | [-3.2, +1.9] | 0.681 | 1339 / 595 | INCONCLUSIVE |
| aime2026 | 30 x 3 | 0 (0 / 0) | 81.1 | 83.3 | +2.2 | [-7.8, +13.3] | 0.853 | 1414 / 629 | INCONCLUSIVE |
| bfcl | 2196 x 3 | 0 (0 / 0) | 68.2 | 67.6 | -0.6 | [-1.9, +0.7] | 0.366 | 1400 / 622 | NO DROP |
| chartqa | 1000 x 3 | 0 (0 / 0) | 61.9 | 62.3 | +0.4 | [-1.5, +2.3] | 0.727 | 1443 / 642 | NO DROP |
| mmmu_val | 847 x 3 | 0 (0 / 0) | 63.4 | 64.4 | +1.0 | [-1.2, +3.1] | 0.384 | 1576 / 701 | NO DROP |

### Behaviour (A -> B)

| Benchmark | Completion tokens | Truncated | Empty answer | Parse fail | Channel leak | Tool path |
|---|---|---|---|---|---|---|
| ifeval | 1273 -> 1279 | 0.0% -> 0.0% | 22.2% -> 24.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu_pro | 2831 -> 2795 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu | 1591 -> 1578 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| gsm8k | 1054 -> 1052 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| math500 | 3887 -> 3834 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| aime2026 | 19838 -> 19634 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| bfcl | 700 -> 695 | 0.0% -> 0.0% | 0.0% -> 0.0% | 22.0% -> 22.4% | 0.0% -> 0.0% | calls/item 0.86 -> 0.85; ATEM fallback 0.0% -> 0.0% |
| chartqa | 844 -> 845 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmmu_val | 2619 -> 2623 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
