#!/usr/bin/env python
"""Halo 1.3.0 thin training launcher for `cardiolab_forensics` (per `custom.md` contract).

Registers `cardiolab_forensics` into Halo's environment registry, then delegates directly to
Halo's unmodified `scripts/training/grpo/environmental.py`.
"""

from __future__ import annotations

import inek3.cardiolab.register  # noqa: F401 — registers "cardiolab_forensics"
from halo.distributed.lifecycle import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
