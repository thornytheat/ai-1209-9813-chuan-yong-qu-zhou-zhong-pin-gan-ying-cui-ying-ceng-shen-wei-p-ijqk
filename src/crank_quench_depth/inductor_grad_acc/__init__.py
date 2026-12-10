"""Micro-batch hardened-case-depth model gradient accumulation with norm cap and fencing."""

from crank_quench_depth.inductor_grad_acc.contracts import (
    FEATURE_COUNT,
    AccumulatorConfig,
    GradientStepResult,
    InductorModelState,
    MicroBatchGradientSlice,
    StaleSpecVersionError,
)
from crank_quench_depth.inductor_grad_acc.service import (
    InductorGradAccumulatorService,
    clip_gradient_l2,
    effective_pass_lr,
)

__all__ = [
    "AccumulatorConfig",
    "FEATURE_COUNT",
    "GradientStepResult",
    "InductorGradAccumulatorService",
    "InductorModelState",
    "MicroBatchGradientSlice",
    "StaleSpecVersionError",
    "clip_gradient_l2",
    "effective_pass_lr",
]
