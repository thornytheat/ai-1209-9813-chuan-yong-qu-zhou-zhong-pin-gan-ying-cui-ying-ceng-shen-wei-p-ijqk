"""Contracts for quench-crack outlier attenuation, quarantine holds, and spec fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


class GateSpecVersionError(RuntimeError):
    """Raised when crack-risk gate receives scan shards tagged with a stale spec version."""


@dataclass(frozen=True)
class CrackGateConfig:
    """Thresholds for overheat quarantine and outlier thermal-shock attenuation."""

    nominal_pyro_c: float = 920.0
    overheat_quarantine_c: float = 1040.0
    grad_quarantine_c_mm: float = 420.0
    attenuate_prob_threshold: float = 0.65
    quarantine_prob_threshold: float = 0.92
    z_attenuate_threshold: float = 3.0
    min_attenuated_scale: float = 0.10
    stress_temp_slope: float = 0.045
    stress_grad_slope: float = 0.012
    stress_bias: float = -3.8

    def validate(self) -> None:
        if self.overheat_quarantine_c <= self.nominal_pyro_c:
            raise ValueError("overheat_quarantine_c must exceed nominal_pyro_c")
        if self.grad_quarantine_c_mm <= 0.0:
            raise ValueError("grad_quarantine_c_mm must be positive")
        if not (0.0 < self.attenuate_prob_threshold < self.quarantine_prob_threshold < 1.0):
            raise ValueError("must satisfy 0 < attenuate_prob_threshold < quarantine_prob_threshold < 1")
        if not (0.0 < self.min_attenuated_scale < 1.0):
            raise ValueError("min_attenuated_scale must be in (0, 1)")


@dataclass(frozen=True)
class CrackHoldRecord:
    """Quarantine hold emitted when a crankshaft journal sample presents quench-crack risk."""

    record_id: str
    crankshaft_id: str
    throw_id: int
    coil_zone: str
    spec_version: int
    pyro_temp_c: float
    thermal_grad_c_mm: float
    stress_score: float
    stress_prob: float
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "record_id": self.record_id,
            "crankshaft_id": self.crankshaft_id,
            "throw_id": self.throw_id,
            "coil_zone": self.coil_zone,
            "spec_version": self.spec_version,
            "pyro_temp_c": round(self.pyro_temp_c, 6),
            "thermal_grad_c_mm": round(self.thermal_grad_c_mm, 6),
            "stress_score": round(self.stress_score, 6),
            "stress_prob": round(self.stress_prob, 12),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CrackGateDecision:
    """Per-sample disposition produced by the quench-crack risk gate."""

    record_id: str
    status: str  # "admitted" | "attenuated" | "quarantined"
    stress_score: float
    stress_prob: float
    normalized_share: float
    weight_multiplier: float
    effective_weight: float
    reason: str


@dataclass(frozen=True)
class CrackGateOutcome:
    """Aggregate gating result with effective weight map and quarantine holds."""

    spec_version: int
    decisions: Tuple[CrackGateDecision, ...]
    weight_overrides: Dict[str, float] = field(default_factory=dict)
    holds: Tuple[CrackHoldRecord, ...] = field(default_factory=tuple)
    admitted_count: int = 0
    attenuated_count: int = 0
    quarantined_count: int = 0
    stress_log_partition: float = 0.0

    def summary_dict(self) -> Dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "admitted_count": self.admitted_count,
            "attenuated_count": self.attenuated_count,
            "quarantined_count": self.quarantined_count,
            "stress_log_partition": round(self.stress_log_partition, 12),
            "holds": [h.to_dict() for h in self.holds],
        }
