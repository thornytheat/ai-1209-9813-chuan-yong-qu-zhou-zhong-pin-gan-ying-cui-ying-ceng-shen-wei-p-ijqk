"""Contracts for compensated pair reduction and coil-zone shard merging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


class ShardFenceError(RuntimeError):
    """Raised when a coil shard fragment carries a stale or mismatched spec version."""


@dataclass(frozen=True)
class CompensatedPair:
    """Two-part floating-point accumulator (hi, lo) carrying residual rounding error."""

    hi: float = 0.0
    lo: float = 0.0

    @property
    def value(self) -> float:
        return self.hi + self.lo

    def to_tuple(self) -> Tuple[float, float]:
        return (self.hi, self.lo)


@dataclass(frozen=True)
class CoilZoneBucket:
    """Per-coil-zone compensated sums for hardened case depth and process signals."""

    coil_zone: str
    active_count: int = 0
    weight_sum: CompensatedPair = field(default_factory=CompensatedPair)
    weighted_depth_sum: CompensatedPair = field(default_factory=CompensatedPair)
    weighted_pyro_sum: CompensatedPair = field(default_factory=CompensatedPair)
    weighted_grad_sum: CompensatedPair = field(default_factory=CompensatedPair)

    @property
    def mean_case_depth_mm(self) -> float:
        denom = self.weight_sum.value
        if self.active_count <= 0 or denom <= 0.0:
            return 0.0
        return self.weighted_depth_sum.value / denom

    @property
    def mean_pyro_temp_c(self) -> float:
        denom = self.weight_sum.value
        if self.active_count <= 0 or denom <= 0.0:
            return 0.0
        return self.weighted_pyro_sum.value / denom

    def to_dict(self) -> Dict[str, object]:
        return {
            "coil_zone": self.coil_zone,
            "active_count": self.active_count,
            "weight_sum": round(self.weight_sum.value, 12),
            "weighted_depth_sum": round(self.weighted_depth_sum.value, 12),
            "mean_case_depth_mm": round(self.mean_case_depth_mm, 12),
            "mean_pyro_temp_c": round(self.mean_pyro_temp_c, 12),
        }


@dataclass(frozen=True)
class ShardFragment:
    """Immutable partial reduction produced by one micro-batch or coil-zone worker."""

    fragment_id: str
    spec_version: int
    zones: Dict[str, CoilZoneBucket]
    record_ids: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CoilShardDigest:
    """Canonical summary & SHA-256 fingerprint for parity verification."""

    spec_version: int
    total_active: int
    total_weight: float
    global_mean_depth_mm: float
    global_mean_pyro_c: float
    zone_means_mm: Dict[str, float]
    parity_sha256: str


@dataclass(frozen=True)
class MergedShardState:
    """Complete reduced shard state across all induction coil zones."""

    spec_version: int
    zones: Dict[str, CoilZoneBucket]
    total_active: int
    total_weight: CompensatedPair
    total_weighted_depth: CompensatedPair
    total_weighted_pyro: CompensatedPair
    digest: CoilShardDigest
