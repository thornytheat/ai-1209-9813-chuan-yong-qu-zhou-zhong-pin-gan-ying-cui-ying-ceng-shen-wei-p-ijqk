"""Contracts for micro-batch case-depth model gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from crank_quench_depth.coil_shard_merge.contracts import CompensatedPair

FEATURE_COUNT: int = 4


class StaleSpecVersionError(RuntimeError):
    """Raised when gradient updates arrive with an outdated or mismatched spec version."""


@dataclass(frozen=True)
class AccumulatorConfig:
    """Hyperparameters for micro-batch gradient accumulation and pass decay."""

    base_lr: float = 0.04
    pass_decay: float = 0.92
    min_lr: float = 1e-4
    max_grad_norm: float = 2.5
    l2_penalty: float = 1e-4

    def validate(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if not (0.0 < self.pass_decay <= 1.0):
            raise ValueError("pass_decay must be in (0, 1]")
        if self.min_lr <= 0.0 or self.min_lr > self.base_lr:
            raise ValueError("min_lr must be in (0, base_lr]")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.l2_penalty < 0.0:
            raise ValueError("l2_penalty must be non-negative")


@dataclass(frozen=True)
class InductorModelState:
    """Immutable hardened-case-depth predictor parameters tied to a spec generation."""

    spec_version: int = 1
    step_count: int = 0
    weights: Tuple[float, float, float, float] = (0.35, -0.20, 0.55, 0.25)
    bias_mm: float = 6.20

    def to_dict(self) -> Dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "step_count": self.step_count,
            "weights": [round(w, 12) for w in self.weights],
            "bias_mm": round(self.bias_mm, 12),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "InductorModelState":
        raw_w = payload.get("weights", [0.35, -0.20, 0.55, 0.25])
        if not isinstance(raw_w, (list, tuple)) or len(raw_w) != FEATURE_COUNT:
            raise ValueError("weights must have length 4")
        return cls(
            spec_version=int(payload.get("spec_version", 1)),  # type: ignore[arg-type]
            step_count=int(payload.get("step_count", 0)),  # type: ignore[arg-type]
            weights=(float(raw_w[0]), float(raw_w[1]), float(raw_w[2]), float(raw_w[3])),
            bias_mm=float(payload.get("bias_mm", 6.20)),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class MicroBatchGradientSlice:
    """Compensated un-normalized gradient slice computed from one micro-batch."""

    spec_version: int
    sample_count: int
    weight_sum: CompensatedPair = field(default_factory=CompensatedPair)
    grad_weights: Tuple[CompensatedPair, ...] = field(
        default_factory=lambda: tuple(CompensatedPair() for _ in range(FEATURE_COUNT))
    )
    grad_bias: CompensatedPair = field(default_factory=CompensatedPair)
    weighted_sq_err: CompensatedPair = field(default_factory=CompensatedPair)


@dataclass(frozen=True)
class GradientStepResult:
    """Result returned after applying a clipped, pass-decayed optimizer step."""

    spec_version: int
    step_count: int
    effective_samples: int
    effective_weight: float
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    applied_lr: float
    averaged_grad_weights: Tuple[float, float, float, float]
    averaged_grad_bias: float
    updated_model: InductorModelState
