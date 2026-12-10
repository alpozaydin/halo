
## Leakage check

patient overlap train&val 0, train&test 0, val&test 0


## Composition (rows / unique records / max renders per record)

| split | task | rows | unique_records | max_renders |
|---|---|---|---|---|
| test | dx_multi | 2011 | 2011 | 1 |
| test | dx_single | 787 | 787 | 1 |
| test | hr | 252 | 252 | 1 |
| test | rhythm | 429 | 429 | 1 |
| train | axis | 489 | 489 | 1 |
| train | dx_multi | 5000 | 5000 | 1 |
| train | dx_single | 4968 | 4242 | 4 |
| train | hr | 2272 | 2102 | 2 |
| train | pr | 400 | 400 | 1 |
| train | qrs | 400 | 400 | 1 |
| train | qtc | 300 | 300 | 1 |
| train | rhythm | 5000 | 3829 | 2 |
| val | dx_multi | 1990 | 1990 | 1 |
| val | dx_single | 438 | 438 | 1 |
| val | hr | 140 | 140 | 1 |
| val | rhythm | 286 | 286 | 1 |


### Per-label rows

| split | task | lab | rows | unique |
|---|---|---|---|---|
| test | dx_multi | (numeric/multi) | 2011 | 2011 |
| test | dx_single | CD | 181 | 181 |
| test | dx_single | HYP | 26 | 26 |
| test | dx_single | MI | 180 | 180 |
| test | dx_single | NORM | 200 | 200 |
| test | dx_single | STTC | 200 | 200 |
| test | hr | (numeric/multi) | 252 | 252 |
| test | rhythm | AFIB | 145 | 145 |
| test | rhythm | SBRAD | 58 | 58 |
| test | rhythm | SR | 150 | 150 |
| test | rhythm | STACH | 76 | 76 |
| train | axis | extreme | 39 | 39 |
| train | axis | left | 150 | 150 |
| train | axis | normal | 150 | 150 |
| train | axis | right | 150 | 150 |
| train | dx_multi | (numeric/multi) | 5000 | 5000 |
| train | dx_single | CD | 1000 | 1000 |
| train | dx_single | HYP | 968 | 242 |
| train | dx_single | MI | 1000 | 1000 |
| train | dx_single | NORM | 1000 | 1000 |
| train | dx_single | STTC | 1000 | 1000 |
| train | hr | (numeric/multi) | 2272 | 2102 |
| train | pr | (numeric/multi) | 400 | 400 |
| train | qrs | (numeric/multi) | 400 | 400 |
| train | qtc | (numeric/multi) | 300 | 300 |
| train | rhythm | AFIB | 1250 | 1189 |
| train | rhythm | SBRAD | 1250 | 759 |
| train | rhythm | SR | 1250 | 1250 |
| train | rhythm | STACH | 1250 | 631 |
| val | dx_multi | (numeric/multi) | 1990 | 1990 |
| val | dx_single | CD | 100 | 100 |
| val | dx_single | HYP | 38 | 38 |
| val | dx_single | MI | 100 | 100 |
| val | dx_single | NORM | 100 | 100 |
| val | dx_single | STTC | 100 | 100 |
| val | hr | (numeric/multi) | 140 | 140 |
| val | rhythm | AFIB | 75 | 75 |
| val | rhythm | SBRAD | 61 | 61 |
| val | rhythm | SR | 75 | 75 |
| val | rhythm | STACH | 75 | 75 |


### HR bins in each split

| bin | test | train | val |
|---|---|---|---|
| [0, 50) | 41 | 357 | 21 |
| [100, 120) | 41 | 357 | 21 |
| [120, 150) | 36 | 357 | 21 |
| [150, 400) | 11 | 130 | 14 |
| [50, 60) | 41 | 357 | 21 |
| [60, 80) | 41 | 357 | 21 |
| [80, 100) | 41 | 357 | 21 |


### Multi-label test: class prevalence and masked (uncertain) labels

records 2011; per class present: {'NORM': 937, 'MI': 406, 'STTC': 509, 'CD': 486, 'HYP': 219}; masked: {'NORM': 2, 'MI': 63, 'STTC': 0, 'CD': 0, 'HYP': 11}


## Cross-task record reuse in train

rows per unique train record: max 9, distribution {1: 6552, 2: 2875, 3: 1124, 4: 487, 5: 163, 6: 43, 7: 12, 8: 4, 9: 2}

single-HYP train records (242): total rows per record max 9, mean 4.97

train SBRAD rows 1250: from original PTB-XL SBRAD 982 rows (491 records), from SR->SBRAD relabel 268 rows


## Expected 95% CI half-width of headline metrics (normal approx.)

val dx_single: n per class {'NORM': 100, 'MI': 100, 'STTC': 100, 'CD': 100, 'HYP': 38}; p=0.4: macro-recall ±4.9 pts; equal-n subset (38/class, n=190) accuracy ±7.0 pts

val dx_single: n per class {'NORM': 100, 'MI': 100, 'STTC': 100, 'CD': 100, 'HYP': 38}; p=0.6: macro-recall ±4.9 pts; equal-n subset (38/class, n=190) accuracy ±7.0 pts

val rhythm: n per class {'SR': 75, 'AFIB': 75, 'STACH': 75, 'SBRAD': 61}; p=0.4: macro-recall ±5.7 pts; equal-n subset (61/class, n=244) accuracy ±6.1 pts

val rhythm: n per class {'SR': 75, 'AFIB': 75, 'STACH': 75, 'SBRAD': 61}; p=0.6: macro-recall ±5.7 pts; equal-n subset (61/class, n=244) accuracy ±6.1 pts

test dx_single: n per class {'NORM': 200, 'STTC': 200, 'CD': 181, 'MI': 180, 'HYP': 26}; p=0.4: macro-recall ±4.7 pts; equal-n subset (26/class, n=130) accuracy ±8.4 pts

test dx_single: n per class {'NORM': 200, 'STTC': 200, 'CD': 181, 'MI': 180, 'HYP': 26}; p=0.6: macro-recall ±4.7 pts; equal-n subset (26/class, n=130) accuracy ±8.4 pts

test rhythm: n per class {'SR': 150, 'AFIB': 145, 'STACH': 76, 'SBRAD': 58}; p=0.4: macro-recall ±5.0 pts; equal-n subset (58/class, n=232) accuracy ±6.3 pts

test rhythm: n per class {'SR': 150, 'AFIB': 145, 'STACH': 76, 'SBRAD': 58}; p=0.6: macro-recall ±5.0 pts; equal-n subset (58/class, n=232) accuracy ±6.3 pts
