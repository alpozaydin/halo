---
title: ECG photo reader (Halo, Glimmer 30B)
colorFrom: red
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Research demo and writeup. Not a medical device.
models:
- meta-models/Muse-Glimmer-30B
---

Research demo and writeup for team inek[3], White Circle Halo Competition (track ft-meta).
Muse Glimmer 30B fine-tuned with Halo to read photos of 12-lead ECGs.

Not a medical device. Not for clinical use.

The page is static. Example answers are stored in `contract/`. Live readings go to a GPU backend on Modal whose
address is the Space variable `ECG_ENDPOINT`.
