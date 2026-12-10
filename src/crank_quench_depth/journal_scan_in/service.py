"""Causal window intake, inactive slot masking, and canonical ordering service."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from crank_quench_depth.journal_scan_in.contracts import (
    ALLOWED_JOURNAL_KINDS,
    IntakeDropCounters,
    JournalScanBatch,
    JournalScanRecord,
    ScanIntakeError,
    ScanWindowPolicy,
    VALID_SLOT_MODES,
)


def canonical_sort_key(record: JournalScanRecord) -> Tuple[str, int, str, str, int, int, str]:
    """Deterministic throw-journal ordering independent of telemetry arrival order."""
    return (
        record.crankshaft_id,
        record.throw_id,
        record.journal_kind,
        record.coil_zone,
        record.pass_index,
        record.scan_ts_ms,
        record.record_id,
    )


def _coerce_float(raw: Mapping[str, object], key: str, default: float | None = None) -> float:
    if key not in raw or raw[key] is None:
        return default if default is not None else float("nan")
    value = raw[key]
    if isinstance(value, bool):
        raise ScanIntakeError(f"field '{key}' must be numeric, got bool")
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ScanIntakeError(f"field '{key}' cannot be coerced to float: {value!r}") from exc


def _coerce_int(raw: Mapping[str, object], key: str, default: int | None = None) -> int:
    if key not in raw or raw[key] is None:
        if default is not None:
            return default
        raise ScanIntakeError(f"missing required integer field '{key}'")
    value = raw[key]
    if isinstance(value, bool):
        raise ScanIntakeError(f"field '{key}' must be integer, got bool")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ScanIntakeError(f"field '{key}' cannot be coerced to int: {value!r}") from exc


def parse_scan_records(payloads: Iterable[Mapping[str, object]]) -> Tuple[JournalScanRecord, ...]:
    """Validate and convert raw JSON/dict induction telemetry rows into typed records."""
    parsed: List[JournalScanRecord] = []
    for idx, item in enumerate(payloads):
        if not isinstance(item, Mapping):
            raise ScanIntakeError(f"record at index {idx} must be a mapping")
        record_id = str(item.get("record_id", "")).strip()
        if not record_id:
            raise ScanIntakeError(f"record at index {idx} missing non-empty record_id")
        crankshaft_id = str(item.get("crankshaft_id", "CRANK-UNKNOWN")).strip() or "CRANK-UNKNOWN"
        journal_kind = str(item.get("journal_kind", "main")).strip().lower()
        if journal_kind not in ALLOWED_JOURNAL_KINDS:
            raise ScanIntakeError(f"record '{record_id}' has unsupported journal_kind '{journal_kind}'")
        coil_zone = str(item.get("coil_zone", "Z1")).strip().upper()
        if not coil_zone:
            raise ScanIntakeError(f"record '{record_id}' missing coil_zone")
        slot_mode = str(item.get("slot_mode", "active")).strip().lower()
        if slot_mode not in VALID_SLOT_MODES:
            raise ScanIntakeError(f"record '{record_id}' has unsupported slot_mode '{slot_mode}'")
        throw_id = _coerce_int(item, "throw_id")
        pass_index = _coerce_int(item, "pass_index", 1)
        spec_version = _coerce_int(item, "spec_version", 1)
        if throw_id < 0 or pass_index < 0 or spec_version < 1:
            raise ScanIntakeError(f"record '{record_id}' has out-of-range integer metadata")

        parsed.append(
            JournalScanRecord(
                record_id=record_id, crankshaft_id=crankshaft_id, throw_id=throw_id,
                journal_kind=journal_kind, coil_zone=coil_zone, pass_index=pass_index,
                scan_ts_ms=_coerce_int(item, "scan_ts_ms"),
                inductor_khz=_coerce_float(item, "inductor_khz"),
                spray_bar=_coerce_float(item, "spray_bar"),
                pyro_temp_c=_coerce_float(item, "pyro_temp_c"),
                thermal_grad_c_mm=_coerce_float(item, "thermal_grad_c_mm", 0.0),
                target_depth_mm=_coerce_float(item, "target_depth_mm"),
                sample_weight=_coerce_float(item, "sample_weight", 1.0),
                slot_mode=slot_mode, spec_version=spec_version,
            )
        )
    return tuple(parsed)


class JournalScanIntakeService:
    """Enforces causal heat-cycle cutoff, slot masking, and deterministic ordering."""

    def __init__(self, policy: ScanWindowPolicy) -> None:
        policy.validate()
        self._policy = policy

    @property
    def policy(self) -> ScanWindowPolicy:
        return self._policy

    def _is_sentinel_or_non_finite(self, record: JournalScanRecord) -> bool:
        sentinel = self._policy.sentinel_value
        values = (
            record.inductor_khz, record.spray_bar, record.pyro_temp_c,
            record.thermal_grad_c_mm, record.target_depth_mm, record.sample_weight,
        )
        for val in values:
            if not math.isfinite(val) or math.isclose(val, sentinel, rel_tol=0.0, abs_tol=1e-9):
                return True
        if not (self._policy.min_khz <= record.inductor_khz <= self._policy.max_khz):
            return True
        if not (self._policy.min_spray_bar <= record.spray_bar <= self._policy.max_spray_bar):
            return True
        return not (self._policy.min_pyro_c <= record.pyro_temp_c <= self._policy.max_pyro_c)

    def ingest(self, records: Sequence[JournalScanRecord], crankshaft_id: str | None = None) -> JournalScanBatch:
        """Filter records against causal heat-cycle cutoff and return canonical batch."""
        drops = {
            "future_causal": 0, "before_window": 0, "air_cool_slot": 0, "padding_slot": 0,
            "disabled_slot": 0, "sentinel_or_nan": 0, "non_positive_weight": 0, "duplicate_id": 0,
        }
        ordered = sorted(records, key=canonical_sort_key)
        seen_ids: Set[str] = set()
        accepted: List[JournalScanRecord] = []
        throw_counts: Dict[int, int] = {}
        coil_zone_counts: Dict[str, int] = {}
        resolved_crank = crankshaft_id or ""

        for rec in ordered:
            if not resolved_crank:
                resolved_crank = rec.crankshaft_id
            if rec.slot_mode != "active":
                drops[f"{rec.slot_mode}_slot"] += 1
                continue
            if rec.scan_ts_ms > self._policy.cycle_cutoff_ms:
                drops["future_causal"] += 1
                continue
            if rec.scan_ts_ms < self._policy.min_window_ms:
                drops["before_window"] += 1
                continue
            if self._is_sentinel_or_non_finite(rec):
                drops["sentinel_or_nan"] += 1
                continue
            if rec.sample_weight <= 0.0:
                drops["non_positive_weight"] += 1
                continue
            if self._policy.deduplicate_record_ids:
                if rec.record_id in seen_ids:
                    drops["duplicate_id"] += 1
                    continue
                seen_ids.add(rec.record_id)

            accepted.append(rec)
            throw_counts[rec.throw_id] = throw_counts.get(rec.throw_id, 0) + 1
            coil_zone_counts[rec.coil_zone] = coil_zone_counts.get(rec.coil_zone, 0) + 1

        return JournalScanBatch(
            crankshaft_id=resolved_crank or "CRANK-EMPTY",
            cycle_cutoff_ms=self._policy.cycle_cutoff_ms,
            active_records=tuple(accepted),
            dropped=IntakeDropCounters(**drops),
            throw_counts=dict(sorted(throw_counts.items())),
            coil_zone_counts=dict(sorted(coil_zone_counts.items())),
        )

    def split_by_coil_zone(self, batch: JournalScanBatch) -> Dict[str, Tuple[JournalScanRecord, ...]]:
        """Partition canonically ordered active records by induction coil zone."""
        buckets: Dict[str, List[JournalScanRecord]] = {}
        for rec in batch.active_records:
            buckets.setdefault(rec.coil_zone, []).append(rec)
        return {zone: tuple(rows) for zone, rows in sorted(buckets.items())}

    def split_by_throw(self, batch: JournalScanBatch) -> Dict[int, Tuple[JournalScanRecord, ...]]:
        """Partition canonically ordered active records by crankshaft throw number."""
        buckets: Dict[int, List[JournalScanRecord]] = {}
        for rec in batch.active_records:
            buckets.setdefault(rec.throw_id, []).append(rec)
        return {throw: tuple(rows) for throw, rows in sorted(buckets.items())}
