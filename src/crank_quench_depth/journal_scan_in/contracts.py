"""Data contracts for marine crankshaft journal induction scan intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

ALLOWED_JOURNAL_KINDS: Tuple[str, ...] = ("main", "pin")
INACTIVE_SLOT_MODES: Tuple[str, ...] = ("air_cool", "padding", "disabled")
VALID_SLOT_MODES: Tuple[str, ...] = ("active",) + INACTIVE_SLOT_MODES


class ScanIntakeError(ValueError):
    """Raised when incoming crankshaft scan payloads violate schema invariants."""


@dataclass(frozen=True)
class ScanWindowPolicy:
    """Causal window and numeric sanity boundaries for induction scan intake."""

    cycle_cutoff_ms: int
    min_window_ms: int = 0
    min_khz: float = 0.25
    max_khz: float = 40.0
    min_spray_bar: float = 0.0
    max_spray_bar: float = 60.0
    min_pyro_c: float = 200.0
    max_pyro_c: float = 1600.0
    sentinel_value: float = -999.0
    deduplicate_record_ids: bool = True

    def validate(self) -> None:
        if self.cycle_cutoff_ms < self.min_window_ms:
            raise ScanIntakeError("cycle_cutoff_ms must be >= min_window_ms")
        if self.min_khz <= 0.0 or self.max_khz <= self.min_khz:
            raise ScanIntakeError("invalid inductor frequency bounds")
        if self.max_spray_bar <= self.min_spray_bar or self.max_pyro_c <= self.min_pyro_c:
            raise ScanIntakeError("invalid quench pressure or pyrometer bounds")


@dataclass(frozen=True)
class JournalScanRecord:
    """Single induction scan telemetry sample for a crankshaft main or pin journal."""

    record_id: str
    crankshaft_id: str
    throw_id: int
    journal_kind: str
    coil_zone: str
    pass_index: int
    scan_ts_ms: int
    inductor_khz: float
    spray_bar: float
    pyro_temp_c: float
    thermal_grad_c_mm: float
    target_depth_mm: float
    sample_weight: float = 1.0
    slot_mode: str = "active"
    spec_version: int = 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "record_id": self.record_id, "crankshaft_id": self.crankshaft_id, "throw_id": self.throw_id,
            "journal_kind": self.journal_kind, "coil_zone": self.coil_zone, "pass_index": self.pass_index,
            "scan_ts_ms": self.scan_ts_ms, "inductor_khz": self.inductor_khz, "spray_bar": self.spray_bar,
            "pyro_temp_c": self.pyro_temp_c, "thermal_grad_c_mm": self.thermal_grad_c_mm,
            "target_depth_mm": self.target_depth_mm, "sample_weight": self.sample_weight,
            "slot_mode": self.slot_mode, "spec_version": self.spec_version,
        }


@dataclass(frozen=True)
class IntakeDropCounters:
    """Breakdown of excluded non-contributing scan samples."""

    future_causal: int = 0
    before_window: int = 0
    air_cool_slot: int = 0
    padding_slot: int = 0
    disabled_slot: int = 0
    sentinel_or_nan: int = 0
    non_positive_weight: int = 0
    duplicate_id: int = 0

    @property
    def total_excluded(self) -> int:
        return (
            self.future_causal + self.before_window + self.air_cool_slot + self.padding_slot
            + self.disabled_slot + self.sentinel_or_nan + self.non_positive_weight + self.duplicate_id
        )

    def as_dict(self) -> Dict[str, int]:
        return {
            "future_causal": self.future_causal, "before_window": self.before_window,
            "air_cool_slot": self.air_cool_slot, "padding_slot": self.padding_slot,
            "disabled_slot": self.disabled_slot, "sentinel_or_nan": self.sentinel_or_nan,
            "non_positive_weight": self.non_positive_weight, "duplicate_id": self.duplicate_id,
            "total_excluded": self.total_excluded,
        }


@dataclass(frozen=True)
class JournalScanBatch:
    """Canonically ordered active crankshaft scan batch with drop diagnostics."""

    crankshaft_id: str
    cycle_cutoff_ms: int
    active_records: Tuple[JournalScanRecord, ...]
    dropped: IntakeDropCounters = field(default_factory=IntakeDropCounters)
    throw_counts: Dict[int, int] = field(default_factory=dict)
    coil_zone_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def active_count(self) -> int:
        return len(self.active_records)

    @property
    def total_seen(self) -> int:
        return len(self.active_records) + self.dropped.total_excluded
