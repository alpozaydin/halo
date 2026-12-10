#!/usr/bin/env python
"""Halo 1.3.0 thin evaluation launcher for `cardiolab_forensics` (per `custom.md` contract).

Registers `cardiolab_forensics` into Halo's environment registry, then delegates directly to
Halo's unmodified `scripts/environments/inference/eval_env.py`.
"""

from __future__ import annotations

import inek3.cardiolab.register  # noqa: F401 — registers "cardiolab_forensics"
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
