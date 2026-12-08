## General check: `base_low` (A) vs `lora_low` (B)

NO DROP = the one-sided 95% lower bound of B - A clears -margin (margins pre-registered per category). Scores are % (IFEval: prompt-level strict; DocVQA: ANLS x100). Each item is the mean of its seeds; CIs are paired bootstrap over items (10,000 resamples).

### By category (* = a category the jury's private check covers)

| Category | Benchmarks | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| instruction* | ifeval | 541 | +0.9 | [-0.4, +2.2] | -0.2 | -3.0 | **NO DROP** |
| knowledge* | mmlu_pro, mmlu | 2540 | +0.1 | [-1.1, +1.2] | -0.9 | -2.0 | **NO DROP** |
| math* | gsm8k, math500 (not pooled: aime2026) | 1819 | -7.8 | [-9.2, -6.4] | -9.0 | -2.0 | **LARGE DROP** |
| tool* | bfcl | 2196 | -0.3 | [-1.5, +1.0] | -1.3 | -2.0 | **NO DROP** |
| vision | chartqa, mmmu_val | 1847 | -0.0 | [-1.4, +1.5] | -1.2 | -2.0 | **NO DROP** |

### By benchmark

| Benchmark | Items x seeds | Dropped items (error rows A / B) | A | B | Delta (pt) | 95% CI | p (sign-flip) | Items for 80% power at 2 / 3 pt | Verdict |
|---|---|---|---:|---:|---:|---|---:|---|---|
| ifeval | 541 x 3 | 0 (0 / 0) | 23.0 | 23.8 | +0.9 | [-0.4, +2.2] | 0.221 | 362 / 161 | NO DROP |
| mmlu_pro | 1400 x 3 | 0 (0 / 0) | 65.0 | 66.1 | +1.1 | [-0.5, +2.7] | 0.178 | 1394 / 620 | NO DROP |
| mmlu | 1140 x 3 | 0 (0 / 0) | 66.1 | 64.9 | -1.3 | [-3.0, +0.5] | 0.161 | 1363 / 606 | INCONCLUSIVE |
| gsm8k | 1319 x 3 | 0 (0 / 0) | 76.7 | 68.6 | -8.1 | [-9.7, -6.5] | 0.000 | 1380 / 614 | LARGE DROP |
| math500 | 500 x 3 | 0 (0 / 0) | 76.7 | 69.5 | -7.1 | [-9.7, -4.5] | 0.000 | 1378 / 613 | LARGE DROP |
| aime2026 | 30 x 3 | 0 (0 / 0) | 77.8 | 73.3 | -4.4 | [-14.4, +5.6] | 0.536 | 1272 / 566 | INCONCLUSIVE |
| bfcl | 2196 x 3 | 0 (0 / 0) | 64.8 | 64.5 | -0.3 | [-1.5, +1.0] | 0.706 | 1417 / 630 | NO DROP |
| chartqa | 1000 x 3 | 0 (0 / 0) | 56.7 | 57.0 | +0.2 | [-1.7, +2.2] | 0.843 | 1577 / 701 | NO DROP |
| mmmu_val | 847 x 3 | 0 (0 / 0) | 59.5 | 59.2 | -0.3 | [-2.3, +1.7] | 0.826 | 1444 / 642 | INCONCLUSIVE |

### Behaviour (A -> B)

| Benchmark | Completion tokens | Truncated | Empty answer | Parse fail | Channel leak | Tool path |
|---|---|---|---|---|---|---|
| ifeval | 337 -> 337 | 0.0% -> 0.0% | 27.5% -> 26.5% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu_pro | 718 -> 721 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmlu | 410 -> 414 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| gsm8k | 275 -> 278 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| math500 | 966 -> 967 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| aime2026 | 4954 -> 5012 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| bfcl | 228 -> 229 | 0.0% -> 0.0% | 0.0% -> 0.0% | 25.2% -> 25.5% | 0.0% -> 0.0% | calls/item 0.81 -> 0.81; ATEM fallback 0.0% -> 0.0% |
| chartqa | 224 -> 224 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
| mmmu_val | 668 -> 671 | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% | 0.0% -> 0.0% |  |
