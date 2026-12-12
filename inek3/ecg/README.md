# Checking an ECG row or score

Use the commands in the submission manifest from the fork root. The two training dataset configurations are `ecg` and `replay`. They keep the source order so that Halo can recreate the held-out loss split. That split is separate from the patient split used for the reported scores.

## Follow a training row

- **ECG.** Decode `prompt` as JSON. The image placeholder takes its bytes from `images`. Use `ecg_id` to look up PTB-XL statements and PTB-XL+ measurements. Check `patient_id` and `fold` for the split, `variant` for the drawing style and `copy` for repeats. The byte hash is `image_sha256`. See `build_dataset.py` and `export_hf.py`.
- **Answer.** In `report.py`, `build_answer` writes the measurement lines, the rhythm and diagnosis decisions and the diagnosis box. Compare `superclasses` and `rhythms` with the written lines. For a sinus label that changed, compare `rhythms_ptbxl` with `rhythms_rate` and check `labels.rate_consistent_rhythms` against the rounded rate and 12SL statements. A null rate label removes that record from the rhythm part of S. An empty list means the rhythm lines are all negative.
- **Refusal.** A variant starting with `abstain-` identifies a training control. Check the stated reason against the input. A missing image is intentional for the no-image prompts. Control IDs do not identify patients.
- **Replay.** Use `source` and `source_id` to trace the prompt. The reply came from `replay_model`. Inspect the conversation, `tools` and `reasoning_effort` together. The text rows have an empty image list.

## Trace possible overlap

The replay audit found exact question text after normalisation in MATH train rows `prealgebra-919`, `number_theory-16` and `algebra-1440`. The corresponding MMLU and MMLU-Pro questions were outside the scored subsets. Two scored MATH-500 problems did share templates with training prompts. Check `counting_and_probability-300` against `c&p/1060` and `c&p-157` against `c&p/71`. The answers differ.

`splits/fold10-excluded.tsv` records the early exclusions by record. `fold10_split.py` assigns remaining records by patient. The current recorded gallery comes from the fixed test. The old gallery exclusions refer to earlier examples.

## Trace the printed score

`run_eval.py` selects rows by variant and split. `report.parse_answer` takes the last recognised answer per label. `sweep_readout.mats` treats an absent decision as negative for S. Check completeness separately. `sweep_readout.score` averages diagnosis and rate-based rhythm scores. A label without both positive and negative cases is skipped in that average.

For each evaluation seed, compare `preds.jsonl` with `summary.txt` in the seed directory. The first S uses written decisions. The later prevalence rule thresholds probabilities. For the paired change, point `--base-out` at the base output root containing the corresponding seed directory. `summary.json` covers the seeds in that invocation. Separate invocations need separate summaries.
