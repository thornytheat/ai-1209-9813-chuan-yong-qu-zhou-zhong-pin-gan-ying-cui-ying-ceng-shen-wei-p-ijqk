"""Contracts for the global, batching-invariant hardened-layer calibration registry.

The calibration ledger accumulates statistics across *all currently admitted* scan records
(active, non-quarantined, non-retracted). Because every accumulator is associative and
commutative, splitting a lot into arbitrary batches, coil zones, or out-of-order submissions
yields exactly the same calibration state as one clean full-batch submission.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

# Process channels whose weighted moments feed the standardized z-scores.
CALIBRATION_CHANNELS: Tuple[str, ...] = ("inductor_khz", "spray_bar", "pyro_temp_c")


@dataclass(frozen=True)
class CalibrationConfig:
    """Tunable guards mirroring :class:`NormConfig` for the float calibration path."""

    variance_floor: float = 1e-12
    thermal_scale_beta: float = 0.05
    zscore_clip: float = 12.0

    def validate(self) -> None:
        if self.variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        if self.thermal_scale_beta <= 0.0:
            raise ValueError("thermal_scale_beta must be positive")
        if self.zscore_clip <= 0.0:
            raise ValueError("zscore_clip must be positive")


@dataclass(frozen=True)
class WeightedMoment:
    """Compensated weighted first/second moment for one channel (Welford-style, order independent)."""

    channel: str
    count: int = 0
    weight_sum: float = 0.0
    weighted_mean: float = 0.0
    weighted_m2: float = 0.0

    @property
    def mean(self) -> float:
        return self.weighted_mean if self.weight_sum > 0.0 else 0.0

    @property
    def variance(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        var = self.weighted_m2 / self.weight_sum
        return var if var > 0.0 else 0.0

    @property
    def std(self) -> float:
        return self.variance ** 0.5

    def to_dict(self) -> Dict[str, object]:
        return {
            "channel": self.channel,
            "count": self.count,
            "weight_sum": self.weight_sum,
            "weighted_mean": self.weighted_mean,
            "weighted_m2": self.weighted_m2,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "WeightedMoment":
        return cls(
            channel=str(payload["channel"]),
            count=int(payload["count"]),  # type: ignore[arg-type]
            weight_sum=float(payload["weight_sum"]),  # type: ignore[arg-type]
            weighted_mean=float(payload["weighted_mean"]),  # type: ignore[arg-type]
            weighted_m2=float(payload["weighted_m2"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class CalibrationState:
    """Immutable global calibration baseline derived from the admitted record set."""

    spec_version: int
    active_count: int
    moments: Dict[str, WeightedMoment] = field(default_factory=dict)
    # log-sum-exp components of the thermal-gradient softmax partition (shift invariant)
    thermal_log_weight_sum: float = 0.0
    thermal_count: int = 0

    def is_empty(self) -> bool:
        return self.active_count <= 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "active_count": self.active_count,
            "moments": {name: self.moments[name].to_dict() for name in sorted(self.moments)},
            "thermal_log_weight_sum": self.thermal_log_weight_sum,
            "thermal_count": self.thermal_count,
        }

    @classmethod
    def empty(cls, spec_version: int) -> "CalibrationState":
        return cls(spec_version=spec_version, active_count=0, moments={}, thermal_log_weight_sum=0.0, thermal_count=0)

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "CalibrationState":
        moments = {
            str(name): WeightedMoment.from_dict(dict(mp))  # type: ignore[arg-type]
            for name, mp in dict(payload.get("moments", {})).items()
        }
        return cls(
            spec_version=int(payload.get("spec_version", 1)),  # type: ignore[arg-type]
            active_count=int(payload.get("active_count", 0)),  # type: ignore[arg-type]
            moments=moments,
            thermal_log_weight_sum=float(payload.get("thermal_log_weight_sum", 0.0)),  # type: ignore[arg-type]
            thermal_count=int(payload.get("thermal_count", 0)),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class CalibratedFeatures:
    """Standardized feature triple plus the global thermal weight for one record."""

    record_id: str
    freq_z: float
    spray_z: float
    pyro_z: float
    thermal_weight: float
