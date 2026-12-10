"""S2: arithmetic behind the full-run config (steps, checkpoints, replay rows to generate, aux-line token cost).
Inputs are measured numbers from the cards (cited inline). Usage: python3 -I s2_scale_math.py"""
ECG_ROWS = 17_000                 # TASKS.md / Umut handoff sec. 2 (estimate; real count replaces it)
REPLAY_SHARE, BLANK_SHARE = 0.25, 0.02
SEC_PER_ROW = 2879 / 2612         # arm R card: train_runtime 2,879 s for 2,612 rows (incl. 4 evals of 54 rows)
B200_PER_H = 7.49                 # Umut handoff, Modal list price
ACC = 16
total = round(ECG_ROWS / (1 - REPLAY_SHARE - BLANK_SHARE))
replay = round(total * REPLAY_SHARE)
steps = total // ACC
print(f"rows {total:,} (ECG {ECG_ROWS:,}, replay {replay:,}, blank {total - ECG_ROWS - replay:,}); steps/epoch {steps:,}")
for ep in (1.0, 1.5):
    h = total * ep * SEC_PER_ROW / 3600
    print(f"  {ep} epoch: {h:.1f} h, ${h * B200_PER_H:.0f}")
print(f"save/eval every 1/8 epoch = {steps // 8} steps -> {8} checkpoints/epoch at ~2.3 GB each (Umut dry run) = {8 * 2.3:.0f} GB")
# replay generation: replay-p1 card: 900 rows kept in 288 s of generation after ~6 min load; ~12 min B200 incl start-up
gen_s = replay / 900 * 288
print(f"replay rows to generate: {replay:,} (have 900, 666 used) -> ~{gen_s / 60:.0f} min generation + ~6 min load "
      f"-> ~${(gen_s + 360) / 3600 * B200_PER_H:.1f} (draft rejects ~23% extra: 271 rejected/1,171 drafts)")
print(f"tool rows at 15% of replay: {round(replay * 0.15):,}; pool = 1,893 hermes single-turn rows (replay.py:82-85) "
      f"-> max tool share of replay without repeats ~{1893 / replay:.0%}")
# aux lines: R's ECG target = 59 completion tokens for 11 lines (9 statements + HR + boxed) -> ~5.4 tokens/line
per_line = 59 / 11
for n in (3, 4, 5):
    print(f"aux lines {n}: ~{n * per_line:.0f} more target tokens/row (+{n * per_line / 59:.0%} target, "
          f"+{n * per_line / 4273:.1%} of a 4,273-token row)")
# loss weighting: per-row (accepts_loss_kwargs=False) vs per-token (num_items_in_batch)
ecg_tok, rep_tok = 59, 1_356_144 / 1_171   # R preds median; replay-p1 card completion tokens per request
for share in (0.25, 0.15, 0.10):
    tok_share = (1 - share) * ecg_tok / ((1 - share) * ecg_tok + share * rep_tok)
    print(f"replay {share:.0%} of rows -> ECG gradient share: per-row weighting {1 - share:.0%}; "
          f"if per-token weighting {tok_share:.0%}")
