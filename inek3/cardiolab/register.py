"""Halo 1.3.0 environment registration entry point for `cardiolab_forensics`.

Import this module before invoking Halo's trainer or evaluator (per Halo `custom.md` pattern):
    import inek3.cardiolab.register  # noqa: F401
"""

from __future__ import annotations

from halo.environments.registry import register_environment

from inek3.cardiolab import ENVIRONMENT_TYPE
from inek3.cardiolab.environment import CardioLabForensicsEnvironment


def register_cardiolab_environment() -> None:
    """Register `cardiolab_forensics` in Halo 1.3.0's global environment registry."""
    register_environment(ENVIRONMENT_TYPE, lambda cfg: CardioLabForensicsEnvironment(**cfg))


register_cardiolab_environment()

__all__ = ["ENVIRONMENT_TYPE", "CardioLabForensicsEnvironment", "register_cardiolab_environment"]
