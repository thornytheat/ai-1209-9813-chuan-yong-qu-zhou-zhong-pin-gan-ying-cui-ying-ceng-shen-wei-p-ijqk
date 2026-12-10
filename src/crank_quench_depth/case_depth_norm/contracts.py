"""Contracts for shifted centered feature standardization and thermal weighting."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple

CHANNEL_NAMES: Tuple[str, ...] = ("inductor_khz", "spray_bar", "pyro_temp_c")


@dataclass(frozen=True)
class NormConfig:
    """Configuration for centered moment precision and thermal scaling."""

    variance_floor: float = 1e-12
    thermal_scale_beta: float = 0.05
    zscore_clip: float = 12.0
    decimal_digits: int = 34

    def validate(self) -> None:
        if self.variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        if self.thermal_scale_beta <= 0.0:
            raise ValueError("thermal_scale_beta must be positive")
        if self.zscore_clip <= 0.0:
            raise ValueError("zscore_clip must be positive")
        if self.decimal_digits < 28:
            raise ValueError("decimal_digits must be >= 28 for high-offset stability")


@dataclass(frozen=True)
class ChannelMomentState:
    """Mergeable exact centered moment accumulator for one process channel."""

    channel: str
    count: int = 0
    weight_sum: Decimal = Decimal("0")
    anchor: Decimal = Decimal("0")
    shifted_sum: Decimal = Decimal("0")
    centered_m2: Decimal = Decimal("0")

    @property
    def mean_decimal(self) -> Decimal:
        if self.weight_sum <= 0:
            return Decimal("0")
        return self.anchor + (self.shifted_sum / self.weight_sum)

    @property
    def mean(self) -> float:
        return float(self.mean_decimal)

    @property
    def variance_decimal(self) -> Decimal:
        if self.weight_sum <= 0:
            return Decimal("0")
        var = self.centered_m2 / self.weight_sum
        return var if var > 0 else Decimal("0")

    @property
    def variance(self) -> float:
        return float(self.variance_decimal)

    @property
    def std(self) -> float:
        var = self.variance
        return var ** 0.5 if var > 0.0 else 0.0


@dataclass(frozen=True)
class ThrowStatsSnapshot:
    """Aggregated channel moments across a crankshaft throw or lot."""

    active_count: int
    total_weight: float
    channels: Dict[str, ChannelMomentState]
    zero_variance_channels: Tuple[str, ...] = field(default_factory=tuple)
    is_empty: bool = False

    def summary_dict(self) -> Dict[str, object]:
        return {
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "is_empty": self.is_empty,
            "zero_variance_channels": list(self.zero_variance_channels),
            "channels": {
                name: {
                    "mean": round(state.mean, 12),
                    "variance": round(state.variance, 12),
                    "std": round(state.std, 12),
                }
                for name, state in sorted(self.channels.items())
            },
        }


@dataclass(frozen=True)
class NormalizedJournalSample:
    """Standardized induction scan feature vector ready for shard merging or training."""

    record_id: str
    crankshaft_id: str
    throw_id: int
    journal_kind: str
    coil_zone: str
    pass_index: int
    scan_ts_ms: int
    freq_z: float
    spray_z: float
    pyro_z: float
    thermal_weight: float
    raw_pyro_temp_c: float
    raw_thermal_grad: float
    target_depth_mm: float
    sample_weight: float
    spec_version: int

    @property
    def feature_vector(self) -> Tuple[float, float, float, float]:
        return (self.freq_z, self.spray_z, self.pyro_z, self.thermal_weight)


@dataclass(frozen=True)
class NormalizedThrowBundle:
    """Normalized journal samples alongside the exact throw moment snapshot."""

    samples: Tuple[NormalizedJournalSample, ...]
    stats: ThrowStatsSnapshot
    thermal_log_partition: float
