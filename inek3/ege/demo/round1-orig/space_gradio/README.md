---
title: ECG photo reader
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Glimmer 30B + Halo LoRA reads ECG photos (research only)
models:
- meta-models/Muse-Glimmer-30B
---

Gradio variant of the demo. Creating it needs a PRO account, or a free account older than 30 days on ZeroGPU hardware.
Set the Space variable `ECG_ENDPOINT` (and optionally the secret `ECG_API_KEY`). Unset means mock mode.
Copy `../contract/mock_responses.json` (or the real `stored_outputs.json`) and `../gallery/` next to `app.py` before pushing.
Made for the White Circle Halo Competition (track ft-meta).
