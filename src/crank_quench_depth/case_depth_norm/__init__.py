"""Offset-shifted centered standardization and extreme thermal-gradient weighting."""

from crank_quench_depth.case_depth_norm.contracts import (
    CHANNEL_NAMES,
    ChannelMomentState,
    NormConfig,
    NormalizedJournalSample,
    NormalizedThrowBundle,
    ThrowStatsSnapshot,
)
from crank_quench_depth.case_depth_norm.service import (
    CaseDepthNormalizerService,
    merge_channel_moments,
    safe_thermal_weights,
)

__all__ = [
    "CHANNEL_NAMES",
    "CaseDepthNormalizerService",
    "ChannelMomentState",
    "NormConfig",
    "NormalizedJournalSample",
    "NormalizedThrowBundle",
    "ThrowStatsSnapshot",
    "merge_channel_moments",
    "safe_thermal_weights",
]
