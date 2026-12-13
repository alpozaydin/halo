---
title: ECG image interpreter (Halo, Glimmer 30B)
colorFrom: red
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Research demo and write-up. Not a medical device.
models:
- meta-models/Muse-Glimmer-30B
- inek3/inek3-ecg-glimmer-lora
---

Research demo and write-up for team inek[3], White Circle Halo Competition (track ft-meta).
Muse Glimmer 30B fine-tuned with Halo to interpret 12-lead ECG images. The write-up is `writeup.html`, and the full technical report is `report.html`.

Not a medical device. Not for clinical use.

The page is static. It shows the answers both models gave to each example in our test run (`contract/`).
Live interpretation is off.
