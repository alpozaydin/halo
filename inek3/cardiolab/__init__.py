"""CardioLab-Forensics Pilot 1 package (pure-Python core; Halo registration in `inek3.cardiolab.register`)."""

from __future__ import annotations

from inek3.cardiolab.reward_v4 import (
    PILOT1_CLASS_WEIGHTS,
    RewardV4Breakdown,
    RewardV4Config,
    bounded_weighted_brier,
    score_episode_v4,
)
from inek3.cardiolab.schemas import (
    PILOT1_DIAG_CLASSES,
    PILOT1_TASK_FAMILIES,
    VALID_SIGNAL_VERDICTS,
    ApplicabilityMask,
    EpisodeSpec,
)

ENVIRONMENT_TYPE = "cardiolab_forensics"

__all__ = [
    "ENVIRONMENT_TYPE",
    "PILOT1_CLASS_WEIGHTS",
    "PILOT1_DIAG_CLASSES",
    "PILOT1_TASK_FAMILIES",
    "VALID_SIGNAL_VERDICTS",
    "ApplicabilityMask",
    "EpisodeSpec",
    "RewardV4Breakdown",
    "RewardV4Config",
    "bounded_weighted_brier",
    "score_episode_v4",
]
