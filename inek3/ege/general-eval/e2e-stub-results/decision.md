## General check decision: **BLOCK**

Rule fixed 2026-12-08 (geneval/decision.py docstring). Primary leg: `default`.

Reasons: default/instruction: SMALL DROP; default/tool: CLEAR DROP; low/math: LARGE DROP

### Leg `default`

| Category | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Noise floor (base vs base) | Verdict |
|---|---:|---:|---|---:|---:|---|---|
| instruction* | 541 | -1.4 | [-2.8, -0.0] | -2.6 | -3.0 | -0.9 (NO DROP) | **SMALL DROP** |
| knowledge* | 2540 | +0.8 | [-0.4, +2.0] | -0.2 | -2.0 | +0.6 (NO DROP) | **NO DROP** |
| math* | 1819 | +0.4 | [-0.9, +1.7] | -0.7 | -2.0 | -0.4 (NO DROP) | **NO DROP** |
| tool* | 2196 | -3.3 | [-4.5, -2.0] | -4.3 | -2.0 | -0.6 (NO DROP) | **CLEAR DROP** |
| vision | 1847 | +1.2 | [-0.1, +2.7] | +0.1 | -2.0 | +0.6 (NO DROP) | **NO DROP** |

Behaviour flags: ifeval: empty answers 22.2% -> 24.3%

### Leg `low`

| Category | Items | Delta (pt) | 95% CI | One-sided lower | Margin | Noise floor (base vs base) | Verdict |
|---|---:|---:|---|---:|---:|---|---|
| instruction* | 541 | +0.9 | [-0.4, +2.2] | -0.2 | -3.0 | -0.0 (NO DROP) | **NO DROP** |
| knowledge* | 2540 | +0.1 | [-1.1, +1.2] | -0.9 | -2.0 | -0.5 (NO DROP) | **NO DROP** |
| math* | 1819 | -7.8 | [-9.2, -6.4] | -9.0 | -2.0 | -0.3 (NO DROP) | **LARGE DROP** |
| tool* | 2196 | -0.3 | [-1.5, +1.0] | -1.3 | -2.0 | +0.2 (NO DROP) | **NO DROP** |
| vision | 1847 | -0.0 | [-1.4, +1.5] | -1.2 | -2.0 | +0.8 (NO DROP) | **NO DROP** |

Behaviour flags: none

