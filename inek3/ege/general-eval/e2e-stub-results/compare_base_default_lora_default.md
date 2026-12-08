## General check: `base_default` (A) vs `lora_default` (B)

NO DROP = the one-sided 95% lower bound of B - A clears -margin (margins pre-registered per category). Scores are % (IFEval: prompt-level strict; DocVQA: ANLS x100). Each item is the mean of its seeds; CIs are paired bootstrap over items (10,000 resamples).

### By category (* = a category the jury's private check covers)

| Category | Benchmarks | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| instruction* | ifeval | 541 | -1.4 | [-2.8, -0.0] | -2.6 | -3.0 | **SMALL DROP** |
| knowledge* | mmlu_pro, mmlu | 2540 | +0.8 | [-0.4, +2.0] | -0.2 | -2.0 | **NO DROP** |
| math* | gsm8k, math500 (not pooled: aime2026) | 1819 | +0.4 | [-0.9, +1.7] | -0.7 | -2.0 | **NO DROP** |
| tool* | bfcl | 2196 | -3.3 | [-4.5, -2.0] | -4.3 | -2.0 | **CLEAR DROP** |
| vision | chartqa, mmmu_val | 1847 | +1.2 | [-0.1, +2.7] | +0.1 | -2.0 | **NO DROP** |

### By benchmark

| Benchmark | Items x seeds | Dropped items (error rows A / B) | A | B | Delta (pt) | 95% CI | p (sign-flip) | Items for 80% power at 2 / 3 pt | Verdict |
|---|---|---|---:|---:|---:|---|---:|---|---|
| ifeval | 541 x 3 | 0 (0 / 0) | 24.7 | 23.3 | -1.4 | [-2.8, -0.0] | 0.058 | 433 / 193 | SMALL DROP |
| mmlu_pro | 1400 x 3 | 0 (0 / 0) | 67.6 | 69.3 | +1.7 | [+0.1, +3.3] | 0.042 | 1426 / 634 | NO DROP |
| mmlu | 1140 x 3 | 0 (0 / 0) | 69.4 | 69.2 | -0.2 | [-2.0, +1.6] | 0.855 | 1507 / 670 | NO DROP |
| gsm8k | 1319 x 3 | 0 (0 / 0) | 80.0 | 79.8 | -0.2 | [-1.7, +1.3] | 0.842 | 1172 / 521 | NO DROP |
| math500 | 500 x 3 | 0 (0 / 0) | 80.1 | 81.9 | +1.9 | [-0.6, +4.3] | 0.146 | 1214 / 540 | NO DROP |
| aime2026 | 30 x 3 | 0 (0 / 0) | 81.1 | 78.9 | -2.2 | [-12.2, +8.9] | 0.838 | 1296 / 576 | INCONCLUSIVE |
| bfcl | 2196 x 3 | 0 (0 / 0) | 68.2 | 64.9 | -3.3 | [-4.5, -2.0] | 0.000 | 1369 / 609 | CLEAR DROP |
| chartqa | 1000 x 3 | 0 (0 / 0) | 61.9 | 63.0 | +1.0 | [-0.8, +2.9] | 0.297 | 1424 / 633 | NO DROP |
| mmmu_val | 847 x 3 | 0 (0 / 0) | 63.4 | 64.9 | +1.5 | [-0.6, +3.6] | 0.192 | 1542 / 686 | NO DROP |

### Behaviour (A -> B)

| Benchmark | Completion tokens | Truncated | Empty answer | Parse fail | Channel leak | Tool path |
|---|---|---|---|---|---|---|
| ifeval | 1273 -> 1259 | 0.0% -> 0.0% | 22.2% -> 24.3% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu_pro | 2831 -> 2831 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu | 1591 -> 1580 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| gsm8k | 1054 -> 1053 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| math500 | 3887 -> 3881 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| aime2026 | 19838 -> 19618 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| bfcl | 700 -> 696 | 0.0% -> 0.0% | 0.0% -> 0.0% | 22.0% -> 24.7% | 0.0% -> 0.0% | calls/item 0.86 -> 0.83; ATEM fallback 0.0% -> 0.0% |
| chartqa | 844 -> 850 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmmu_val | 2619 -> 2604 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
