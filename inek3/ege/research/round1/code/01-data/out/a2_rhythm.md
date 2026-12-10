
## Rhythm statement counts per fold (any likelihood; rhythm codes carry likelihood 0 in 20,731/21,174 cases)

| fold | SR | AFIB | STACH | SARRH | SBRAD | PACE | SVARR | BIGU | AFLT | SVTAC | PSVT | TRIGU | no_rhythm | one | two_plus |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1676 | 151 | 82 | 77 | 63 | 29 | 16 | 9 | 7 | 3 | 3 | 2 | 76 | 2081 | 18 |
| 2 | 1675 | 151 | 83 | 77 | 64 | 30 | 16 | 8 | 7 | 2 | 2 | 2 | 73 | 2099 | 9 |
| 3 | 1676 | 151 | 82 | 77 | 63 | 29 | 16 | 8 | 7 | 2 | 2 | 2 | 90 | 2089 | 13 |
| 4 | 1678 | 151 | 83 | 77 | 64 | 30 | 16 | 8 | 8 | 3 | 3 | 2 | 66 | 2093 | 15 |
| 5 | 1677 | 152 | 83 | 78 | 64 | 30 | 16 | 8 | 8 | 3 | 2 | 2 | 66 | 2093 | 15 |
| 6 | 1674 | 151 | 82 | 77 | 63 | 30 | 16 | 8 | 7 | 3 | 3 | 2 | 78 | 2074 | 21 |
| 7 | 1676 | 152 | 83 | 78 | 64 | 29 | 16 | 8 | 7 | 3 | 2 | 2 | 66 | 2100 | 10 |
| 8 | 1672 | 152 | 83 | 77 | 64 | 30 | 16 | 9 | 8 | 2 | 2 | 2 | 71 | 2087 | 15 |
| 9 | 1670 | 151 | 83 | 77 | 64 | 29 | 15 | 8 | 7 | 3 | 3 | 2 | 83 | 2088 | 12 |
| 10 | 1674 | 152 | 82 | 77 | 64 | 28 | 14 | 8 | 7 | 3 | 2 | 2 | 100 | 2083 | 15 |
| total | 16748 | 1514 | 826 | 772 | 637 | 294 | 157 | 82 | 73 | 27 | 24 | 20 | 769 | 20887 | 143 |


## Rhythm co-occurrence (records carrying both codes, all folds)

| code | SR | AFIB | STACH | SARRH | SBRAD | PACE | SVARR | BIGU | AFLT | SVTAC | PSVT | TRIGU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SR | 16748 | 0 | 0 | 2 | 0 | 3 | 0 | 37 | 5 | 2 | 2 | 11 |
| AFIB | 0 | 1514 | 0 | 0 | 0 | 4 | 0 | 7 | 17 | 1 | 1 | 0 |
| STACH | 0 | 0 | 826 | 0 | 0 | 0 | 0 | 11 | 5 | 0 | 1 | 4 |
| SARRH | 2 | 0 | 0 | 772 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| SBRAD | 0 | 0 | 0 | 3 | 637 | 2 | 0 | 3 | 0 | 0 | 0 | 0 |
| PACE | 3 | 4 | 0 | 0 | 2 | 294 | 0 | 0 | 0 | 0 | 0 | 0 |
| SVARR | 0 | 0 | 0 | 0 | 0 | 0 | 157 | 0 | 4 | 0 | 2 | 1 |
| BIGU | 37 | 7 | 11 | 2 | 3 | 0 | 0 | 82 | 0 | 0 | 0 | 0 |
| AFLT | 5 | 17 | 5 | 0 | 0 | 0 | 4 | 0 | 73 | 6 | 0 | 0 |
| SVTAC | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 27 | 9 | 0 |
| PSVT | 2 | 1 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 9 | 24 | 0 |
| TRIGU | 11 | 0 | 4 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 20 |


### Multi-rhythm combinations

| scp | records |
|---|---|
| BIGU+SR | 37 |
| AFIB+AFLT | 17 |
| SR+TRIGU | 11 |
| BIGU+STACH | 11 |
| PSVT+SVTAC | 8 |
| AFIB+BIGU | 7 |
| AFLT+SVTAC | 6 |
| AFLT+SR | 5 |
| AFLT+STACH | 5 |
| AFIB+PACE | 4 |
| STACH+TRIGU | 4 |
| AFLT+SVARR | 4 |
| SARRH+SBRAD | 3 |
| BIGU+SBRAD | 3 |
| PACE+SR | 3 |
| PACE+SBRAD | 2 |
| BIGU+SARRH | 2 |
| SARRH+SR | 2 |
| PSVT+SVARR | 2 |
| PSVT+STACH | 1 |
| PSVT+SR | 1 |
| SR+SVTAC | 1 |
| PSVT+SR+SVTAC | 1 |
| AFIB+SVTAC | 1 |
| SVARR+TRIGU | 1 |
| AFIB+PSVT | 1 |


## Feature coverage

PTB-XL records 21799; 12SL rows 21799; Uni-G rows 21795

non-null per column: {'strat_fold': 21799, '12sl_HR_Ventr_Global': 21799, '12sl_RR_Mean_Global': 21799, '12sl_HR_Atrial_Global': 20217, '12sl_QRS_Count_Global': 21799, '12sl_HR__Global': 21799, 'unig_HR__Global': 21795, 'unig_HR_Sinus_Global': 21706, 'unig_HR_Ventr_Global': 21795, 'unig_RR_Mean_Global': 21706, 'unig_HR_Var_Global': 21795, 'unig_RR_StdDev_Global': 21706, 'unig_P_Found_Global': 21795}

describe:
```
       12sl_HR_Ventr_Global  12sl_RR_Mean_Global  12sl_HR_Atrial_Global  12sl_QRS_Count_Global  12sl_HR__Global  unig_HR__Global  unig_HR_Sinus_Global  unig_HR_Ventr_Global  unig_RR_Mean_Global  unig_HR_Var_Global  unig_RR_StdDev_Global  unig_P_Found_Global
count               21799.0              21799.0                20217.0                21799.0          21799.0          21795.0               21706.0               21795.0              21706.0             21795.0                21706.0              21795.0
mean                   74.3                845.3                   74.8                   12.2             74.3             73.7                  73.7                  73.8                847.4               313.0                  381.9                  0.9
std                    17.1                175.5                   26.3                    2.8             17.1             17.2                  17.2                  17.2                177.7               474.4                  525.2                  0.3
min                    27.0                280.0                   16.0                    5.0             27.0             23.0                  23.0                  23.0                280.0                 0.0                    0.0                  0.0
25%                    63.0                728.0                   62.0                   10.0             63.0             62.0                  62.0                  62.0                729.0                80.0                  108.0                  1.0
50%                    71.0                840.0                   71.0                   12.0             71.0             71.0                  71.0                  71.0                842.0               156.0                  201.0                  1.0
75%                    82.0                954.0                   81.0                   14.0             82.0             82.0                  82.0                  82.0                956.0               316.5                  415.0                  1.0
max                   214.0               2196.0                  441.0                   35.0            214.0            214.0                 214.0                 218.0               2571.0              8640.0                15554.0                  1.0
```


## 12SL VentRate vs Uni-G ventricular rate agreement

n=21795; mean diff (12SL-UniG) 0.47 bpm; MAE 0.59; median |d| 0.0; |d|<=2: 99.1%; <=5: 99.3%; <=10: 99.7%; >20: 38 records; Pearson r 0.9900

12SL VentRate vs Uni-G HR__Global (beat-to-beat display HR): n=21795; MAE 0.70; |d|<=5: 98.8%; <=10: 99.5%

Agreement by PTB-XL rhythm label:

| rhythm | n | MAE | |d|<=5 % | |d|<=10 % | >20 n |
|---|---|---|---|---|---|
| SR | 16748 | 0.5 | 99.6 | 99.9 | 7 |
| AFIB | 1514 | 0.6 | 99.0 | 99.6 | 2 |
| STACH | 826 | 0.4 | 99.8 | 100 | 0 |
| SBRAD | 637 | 0.6 | 99.7 | 99.8 | 0 |
| SARRH | 772 | 0.6 | 99.2 | 99.7 | 1 |
| AFLT | 73 | 0.4 | 100 | 100 | 0 |
| PACE | 290 | 6.1 | 80.3 | 85.2 | 28 |


## Rhythm label vs measured ventricular rate (zones <60 / 60-100 / >100)

**12SL VentRate**

| 12SL VentRate | <60 | 60-100 | >100 | missing | n |
|---|---|---|---|---|---|
| SR | 2551 | 14132 | 65 | 0 | 16748 |
| STACH | 0 | 16 | 810 | 0 | 826 |
| SBRAD | 619 | 18 | 0 | 0 | 637 |
| AFIB | 93 | 963 | 458 | 0 | 1514 |
| AFLT | 5 | 10 | 58 | 0 | 73 |
| SARRH | 134 | 637 | 1 | 0 | 772 |
| PACE | 18 | 256 | 20 | 0 | 294 |

**Uni-G HR_Ventr**

| Uni-G HR_Ventr | <60 | 60-100 | >100 | missing | n |
|---|---|---|---|---|---|
| SR | 2759 | 13946 | 43 | 0 | 16748 |
| STACH | 0 | 20 | 806 | 0 | 826 |
| SBRAD | 623 | 14 | 0 | 0 | 637 |
| AFIB | 100 | 959 | 455 | 0 | 1514 |
| AFLT | 5 | 10 | 58 | 0 | 73 |
| SARRH | 136 | 635 | 1 | 0 | 772 |
| PACE | 43 | 230 | 17 | 4 | 294 |


### STACH / SBRAD agreement with HR, both algorithms

STACH: n=826; agrees with 12SL 98.1%; with Uni-G 97.6%; with both 97.6%; with neither 1.9%

  STACH 12SL rate 95-100 (borderline): 6; <95: 10

SBRAD: n=637; agrees with 12SL 97.2%; with Uni-G 97.8%; with both 97.2%; with neither 2.2%

  SBRAD 12SL rate 60-65 (borderline): 12; >65: 6

SR-only records (n=16687) by 12SL rate: {'60-100': 14086, '<60': 2542, '>100': 59}

SR-only records (n=16687) by Uni-G rate: {'60-100': 13900, '<60': 2750, '>100': 37}

SR-only records where BOTH algorithms say >100 or <60 (i.e. SR label but rate says STACH/SBRAD): 2568 (>100: 35, <60: 2533)


## PTB-XL rhythm label vs GE 12SL machine statements (PTB-XL+ labels/12sl_statements.csv)

12SL codes containing 'PAC' (pacing candidates): {}

12SL codes with FLUT/AFIB/BRAD/TACH/AR: {'NSR': 12631, 'SBRAD': 3378, 'SRTH': 2570, 'SAR': 1195, 'FLUT': 151, 'MSAR': 278, 'STACH': 957, 'AFIB': 1396, 'MSBRAD': 98, 'JUNCT-R': 120, 'EAR': 47, 'EATACH': 8, 'EABRAD': 13, 'IRREG': 6, 'JTACH': 8, 'WQTACH': 8, 'JUNBRAD': 5}

Cross-tab of PTB-XL rhythm (single-code records; multi-code collapsed to other/multi) vs a 12SL primary-rhythm derived from its statements (PACED=APR/VPR/ASVPR/AVDPR; AFLT=FLUT; SBRAD=SBRAD/MSBRAD; SR(+SAR)=NSR/SRTH with SAR/MSAR). Note 12SL STACH/SBRAD are rate-driven by construction.

| PTB-XL rhythm \ 12SL | AFIB | AFLT | PACED | SBRAD | SR | SR(+SAR) | STACH | no_rhythm_stmt | other | other_tachy |
|---|---|---|---|---|---|---|---|---|---|---|
| (none) | 44 | 10 | 1 | 178 | 347 | 51 | 63 | 6 | 58 | 11 |
| AFIB | 1302 | 51 | 0 | 6 | 26 | 11 | 18 | 4 | 64 | 2 |
| AFLT | 0 | 30 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 3 |
| BIGU | 0 | 0 | 0 | 1 | 17 | 0 | 0 | 0 | 4 | 0 |
| PACE | 15 | 0 | 219 | 7 | 18 | 3 | 5 | 5 | 12 | 1 |
| SARRH | 1 | 3 | 0 | 130 | 195 | 428 | 1 | 0 | 7 | 0 |
| SBRAD | 1 | 0 | 0 | 601 | 20 | 1 | 1 | 0 | 5 | 0 |
| SR | 20 | 12 | 0 | 2510 | 13269 | 664 | 67 | 18 | 123 | 4 |
| STACH | 2 | 5 | 0 | 0 | 11 | 2 | 771 | 1 | 9 | 4 |
| SVARR | 2 | 9 | 0 | 28 | 77 | 6 | 3 | 1 | 21 | 3 |
| other/multi | 9 | 31 | 2 | 15 | 40 | 7 | 23 | 0 | 19 | 21 |

- PTB-XL SR-only (n=16687): 12SL agrees (SR/SR(+SAR)) 83.5%

- PTB-XL AFIB-only (n=1484): 12SL agrees (AFIB/AFLT) 91.2%

- PTB-XL STACH-only (n=805): 12SL agrees (STACH) 95.8%

- PTB-XL SBRAD-only (n=629): 12SL agrees (SBRAD) 95.5%

- PTB-XL SARRH-only (n=765): 12SL agrees (SBRAD/SR(+SAR)/STACH) 73.1%

- PTB-XL AFLT-only (n=36): 12SL agrees (AFLT) 83.3%

- PTB-XL PACE-only (n=285): 12SL agrees (PACED) 76.8%

- PTB-XL AFIB-only: 12SL says AFIB 87.7%, AFLT 3.4%, SR/SBRAD/STACH 4.1%

- PTB-XL SR-only: 12SL says SBRAD 15.0% (n=2510), STACH 67, AFIB 20, AFLT 12, PACED 0


### RR variability index (Uni-G RR_StdDev_Global / RR_Mean_Global; RAW units, scale unverified, relative ranking only)

| rhythm | n | p10 | p25 | median | p75 | p90 |
|---|---|---|---|---|---|---|
| SR | 16687 | 0.08 | 0.13 | 0.21 | 0.36 | 0.59 |
| SBRAD | 629 | 0.11 | 0.16 | 0.29 | 0.45 | 0.76 |
| STACH | 805 | 0.04 | 0.06 | 0.10 | 0.24 | 0.70 |
| SARRH | 765 | 0.33 | 0.76 | 1.00 | 1.24 | 1.58 |
| AFIB | 1484 | 1.10 | 1.44 | 1.88 | 2.33 | 2.79 |
| AFLT | 36 | 0.04 | 0.08 | 0.16 | 1.31 | 1.95 |
| PACE | 285 | 0 | 0 | 0.03 | 0.32 | 1.69 |

AFIB-only records with index below the SR 90th percentile (0.59), i.e. RR as regular as typical SR: 50 of 1484 (candidates for flutter/mislabel review)


## Single-rhythm pools: all single-code, HR-consistent, and strict (HR-consistent AND GE 12SL statement agrees)

| pool | f1 | f2 | f3 | f4 | f5 | f6 | f7 | f8 | f9 | f10 | folds1-8 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SR (all single-code) | 1665 | 1671 | 1670 | 1674 | 1672 | 1669 | 1669 | 1664 | 1667 | 1666 | 13354 | 16687 |
| AFIB (all single-code) | 149 | 149 | 150 | 148 | 148 | 145 | 151 | 149 | 146 | 149 | 1189 | 1484 |
| STACH (all single-code) | 79 | 82 | 79 | 78 | 82 | 77 | 83 | 83 | 82 | 80 | 643 | 805 |
| SBRAD (all single-code) | 63 | 64 | 62 | 64 | 62 | 61 | 64 | 63 | 63 | 63 | 503 | 629 |
| SARRH (all single-code) | 77 | 77 | 76 | 77 | 77 | 76 | 77 | 76 | 76 | 76 | 613 | 765 |
| AFLT (all single-code) | 3 | 4 | 5 | 2 | 4 | 2 | 4 | 5 | 5 | 2 | 29 | 36 |
| PACE (all single-code) | 27 | 30 | 29 | 29 | 30 | 28 | 29 | 28 | 28 | 27 | 230 | 285 |
| SR (single-code, HR 60-100 both algos) | 1391 | 1369 | 1412 | 1402 | 1361 | 1397 | 1377 | 1385 | 1390 | 1383 | 11094 | 13867 |
| STACH (single-code, HR>100 both) | 77 | 81 | 77 | 77 | 79 | 76 | 81 | 83 | 80 | 77 | 631 | 788 |
| SBRAD (single-code, HR<60 both) | 61 | 62 | 60 | 62 | 62 | 59 | 63 | 62 | 61 | 61 | 491 | 613 |
| SR [strict: +12SL agrees] | 1380 | 1362 | 1397 | 1387 | 1342 | 1381 | 1363 | 1363 | 1375 | 1370 | 10975 | 13720 |
| AFIB [strict: +12SL agrees] | 136 | 135 | 129 | 138 | 126 | 132 | 131 | 131 | 123 | 121 | 1058 | 1302 |
| STACH [strict: +12SL agrees] | 75 | 77 | 76 | 75 | 77 | 75 | 79 | 80 | 79 | 74 | 614 | 767 |
| SBRAD [strict: +12SL agrees] | 58 | 59 | 59 | 61 | 62 | 58 | 61 | 62 | 60 | 61 | 480 | 601 |
| SARRH [strict: +12SL agrees] | 53 | 47 | 55 | 63 | 58 | 53 | 54 | 58 | 60 | 58 | 441 | 559 |
| AFLT [strict: +12SL agrees] | 3 | 2 | 4 | 1 | 4 | 2 | 4 | 5 | 4 | 1 | 25 | 30 |
| PACE [strict: +12SL agrees] | 15 | 26 | 23 | 27 | 19 | 24 | 21 | 22 | 22 | 20 | 177 | 219 |
| SR->SBRAD (relabel candidate) [strict: +12SL agrees] | 176 | 170 | 168 | 166 | 201 | 153 | 189 | 177 | 161 | 191 | 1400 | 1752 |
| SR->STACH (relabel candidate) [strict: +12SL agrees] | 1 | 0 | 1 | 1 | 1 | 4 | 2 | 1 | 1 | 4 | 11 | 16 |
