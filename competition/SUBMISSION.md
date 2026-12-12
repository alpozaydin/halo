# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

**Team inek[3] · @alpozaydin · ft-meta · public fork branch `work`**  
Partner tracks are Modal and White Circle. See “Platforms used” in the write-up.

- Write-up <!-- copy writeup at release -->
- X post <!-- copy finetune.post at release -->
- Trajectories are currently unlisted. <!-- align with trajectories at release -->

## Reading a 12-lead ECG image

We trained a rank-64 LoRA adapter for `meta-models/Muse-Glimmer-30B` with Halo. Researchers can inspect the model's nine yes/no answers against archive labels. It also reports measurements and can decline unreadable images.

The training mix has 19,020 ECG rows from 16,438 PTB-XL records in folds 1 to 8, 571 examples of when to decline and 6,900 general prompts answered by base Glimmer. After a pilot lost tool use, we left the opening user route label out of the training loss on image rows. We chose checkpoint 1640 on fold 9.

## Result

Score S gives equal weight to balanced accuracy across five diagnosis groups and across four rhythms with rate labels. Use the written answers. Both models answer directly at low effort and temperature 0 on clean fold 10 images.

| Set | Base S | Adapter S | Seed 0 gain in points [95% interval by patient] |
|---|---:|---:|---:|
| Fixed, 1,000 records, mean over seeds 0, 1 and 2 | 0.549 | 0.865 | +31.7 [+30.0, +33.5] |
| Fresh, 200 records, seed 0 | 0.562 | 0.849 | +28.7 [+22.4, +34.3] |

**Limits.** On the fixed test at seed 0, rhythm balanced accuracy was 0.962 with our rate rule and 0.889 with original labels. Sensitivity for myocardial infarction was 0.48. The rate read too high on 96% of 93 phone photos. In chat the adapter gave unconditional emergency advice in 12 of 28 cases against 28 of 28 for base. Research only.

Our general check found no clear drop at default effort. At low effort, tool use changed by −3.6 points [−6.2, −1.1] and knowledge by −1.9 [−3.4, −0.4].

## Reproduce from the fork root

- In `extra.vllm_image`, start `extra.vllm_launch`. In a second shell run `finetune.eval_command` for each seed. Score `--model base` first. Give each run a new `--out`. For `--model ecg` add `--base-out` with that seed's base folder. Read the first S line.
- For a new draw, choose a seed in `extra.fresh_items_command` and pair the runs of `extra.fresh_items_eval_command` the same way. The rehearsal used cached weights and a local adapter.
- To retrain, mount the fork at `/workspace` in the training image named in `notes`. Use `run.command` with one B200. The submitted run used local files and seed 42. The Hub recipe reproduced the rows and first two losses.
- See `builds_on` for credits and licences, `partner.used` for partner work and `extra` for revisions. The write-up gives the full Bash commands.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @alpozaydin, 2026-12-07
- Rules read and accepted by: @egemertbalcik, 2026-12-08
- Rules read and accepted by: @HUmutI, 2026-12-09
- Rules read and accepted by: @ahmeterdempmk, <!-- date, filled in by Ahmet after he reads the Terms and the README -->
