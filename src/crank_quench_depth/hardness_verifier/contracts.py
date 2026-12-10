"""Contracts for numerical parity verification and linear-memory baseline probing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class TopologyRunSummary:
    """Numerical output summary for one execution topology."""

    topology: str
    active_count: int
    total_weight: float
    global_mean_depth_mm: float
    mean_pyro_c: float
    pyro_variance: float
    updated_weights: Tuple[float, float, float, float]
    updated_bias_mm: float
    parity_sha256: str
    max_drift_vs_baseline: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "topology": self.topology,
            "active_count": self.active_count,
            "total_weight": round(self.total_weight, 12),
            "global_mean_depth_mm": round(self.global_mean_depth_mm, 12),
            "mean_pyro_c": round(self.mean_pyro_c, 12),
            "pyro_variance": round(self.pyro_variance, 12),
            "updated_weights": [round(w, 12) for w in self.updated_weights],
            "updated_bias_mm": round(self.updated_bias_mm, 12),
            "parity_sha256": self.parity_sha256,
            "max_drift_vs_baseline": self.max_drift_vs_baseline,
        }


@dataclass(frozen=True)
class ParitySuiteReport:
    """Multi-topology invariance parity verdict across six batching/sharding patterns."""

    passed: bool
    tolerance: float
    max_observed_drift: float
    baseline_sha256: str
    runs: Tuple[TopologyRunSummary, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_observed_drift": self.max_observed_drift,
            "baseline_sha256": self.baseline_sha256,
            "runs": [r.to_dict() for r in self.runs],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Results from late-shard retraction and stale-version rollback isolation checks."""

    passed: bool
    retraction_drift_mm: float
    retraction_digest_match: bool
    stale_shard_rejected: bool
    stale_grad_rejected: bool
    stale_gate_rejected: bool
    wal_optimistic_lock_rejected: bool
    post_rollback_spec_version: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "retraction_drift_mm": self.retraction_drift_mm,
            "retraction_digest_match": self.retraction_digest_match,
            "stale_shard_rejected": self.stale_shard_rejected,
            "stale_grad_rejected": self.stale_grad_rejected,
            "stale_gate_rejected": self.stale_gate_rejected,
            "wal_optimistic_lock_rejected": self.wal_optimistic_lock_rejected,
            "post_rollback_spec_version": self.post_rollback_spec_version,
        }


@dataclass(frozen=True)
class MemoryProbePoint:
    """Single tracemalloc peak memory measurement at a given record scale."""

    record_count: int
    peak_bytes: int
    bytes_per_record: float
    elapsed_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "record_count": self.record_count,
            "peak_bytes": self.peak_bytes,
            "peak_kb": round(self.peak_bytes / 1024.0, 2),
            "bytes_per_record": round(self.bytes_per_record, 2),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class MemoryScalingReport:
    """Linear O(N) memory scaling probe summary."""

    passed: bool
    max_growth_ratio: float
    allowed_growth_ratio: float
    points: Tuple[MemoryProbePoint, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "max_growth_ratio": round(self.max_growth_ratio, 4),
            "allowed_growth_ratio": self.allowed_growth_ratio,
            "points": [p.to_dict() for p in self.points],
        }
