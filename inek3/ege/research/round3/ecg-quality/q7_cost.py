"""Q7: full-SFT token and GPU cost at 2016x1568 and 1344x1008. Inputs (sources in the report):
row tokens 4,273 / 1,969 (q7_row_layout.out); pilot 2,000 rows in 42 min wall on 1xB200 (README Setup); B200 $7.49/h
list (r2-geneval.md:42) and the pilot's own $6.5 per 42 min ($9.29/h effective); replay rows ~2,000 tokens [estimate:
r2-geneval.md:273 medians, prompt ~100-1,200 + ~1,830 completion]. Usage: python3 -I q7_cost.py
"""
pilot_tokens = 2000 * 4273
tps = pilot_tokens / (42 * 60)  # wall clock incl. load + 3 evals -> a LOWER bound on training tok/s
print(f"pilot: {pilot_tokens / 1e6:.2f}M tokens in 42 min -> >= {tps:,.0f} tok/s (halo doc: 2,505 tok/s/GPU LoRA text on B300)")
for ecg_rows in (17084, 20000):
    for replay in (5000, 0.25):
        n_rep = replay if isinstance(replay, int) else round(ecg_rows * replay / (1 - replay))
        for name, row in (("2016x1568", 4273), ("1344x1008", 1969)):
            tok = ecg_rows * row + n_rep * 2000
            h = tok / tps / 3600
            print(f"ECG {ecg_rows:,} + replay {n_rep:,} @ {name}: {tok / 1e6:5.1f}M tokens/epoch -> {h:4.1f} h "
                  f"-> ${h * 7.49:4.0f} (list) / ${h * 9.29:4.0f} (pilot-effective)")
