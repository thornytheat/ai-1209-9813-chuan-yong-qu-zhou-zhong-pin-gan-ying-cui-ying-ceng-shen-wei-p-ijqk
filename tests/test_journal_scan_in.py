"""Tests for journal_scan_in causal window filtering, slot masking, and canonical ordering."""

from __future__ import annotations

import math
import random
import unittest

from crank_quench_depth.journal_scan_in import (
    JournalScanIntakeService,
    JournalScanRecord,
    ScanIntakeError,
    ScanWindowPolicy,
    canonical_sort_key,
    parse_scan_records,
)


def _rec(
    record_id: str,
    throw_id: int = 1,
    journal_kind: str = "main",
    coil_zone: str = "Z1",
    pass_index: int = 1,
    scan_ts_ms: int = 10_000,
    inductor_khz: float = 3.0,
    spray_bar: float = 4.6,
    pyro_temp_c: float = 920.0,
    thermal_grad_c_mm: float = 75.0,
    target_depth_mm: float = 6.2,
    sample_weight: float = 1.0,
    slot_mode: str = "active",
) -> JournalScanRecord:
    return JournalScanRecord(
        record_id=record_id,
        crankshaft_id="CRANK-6S70-01",
        throw_id=throw_id,
        journal_kind=journal_kind,
        coil_zone=coil_zone,
        pass_index=pass_index,
        scan_ts_ms=scan_ts_ms,
        inductor_khz=inductor_khz,
        spray_bar=spray_bar,
        pyro_temp_c=pyro_temp_c,
        thermal_grad_c_mm=thermal_grad_c_mm,
        target_depth_mm=target_depth_mm,
        sample_weight=sample_weight,
        slot_mode=slot_mode,
    )


class TestJournalScanIn(unittest.TestCase):
    def test_causal_cutoff_rejects_future_heat_cycle(self) -> None:
        svc = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=20_000, min_window_ms=5_000))
        batch = svc.ingest(
            [
                _rec("early", scan_ts_ms=4_999),
                _rec("on-cut", scan_ts_ms=20_000),
                _rec("in-win", scan_ts_ms=15_000),
                _rec("future-1", scan_ts_ms=20_001),
                _rec("future-2", scan_ts_ms=29_500),
            ]
        )
        self.assertEqual([r.record_id for r in batch.active_records], ["in-win", "on-cut"])
        self.assertEqual(batch.dropped.future_causal, 2)
        self.assertEqual(batch.dropped.before_window, 1)

    def test_padding_and_air_cool_slots_contribute_zero(self) -> None:
        svc = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=50_000))
        batch = svc.ingest(
            [
                _rec("act-1", scan_ts_ms=10_000, slot_mode="active"),
                _rec("air-1", scan_ts_ms=10_100, slot_mode="air_cool", pyro_temp_c=1500.0, sample_weight=99.0),
                _rec("pad-1", scan_ts_ms=10_200, slot_mode="padding", target_depth_mm=25.0, sample_weight=50.0),
                _rec("dis-1", scan_ts_ms=10_300, slot_mode="disabled", sample_weight=10.0),
                _rec("zero-w", scan_ts_ms=10_400, sample_weight=0.0),
                _rec("neg-w", scan_ts_ms=10_500, sample_weight=-1.5),
            ]
        )
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.active_records[0].record_id, "act-1")
        self.assertEqual(batch.dropped.air_cool_slot, 1)
        self.assertEqual(batch.dropped.padding_slot, 1)
        self.assertEqual(batch.dropped.disabled_slot, 1)
        self.assertEqual(batch.dropped.non_positive_weight, 2)

    def test_sentinel_nan_inf_and_out_of_bounds_excluded(self) -> None:
        svc = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=50_000))
        batch = svc.ingest(
            [
                _rec("ok", pyro_temp_c=915.0),
                _rec("nan-temp", pyro_temp_c=math.nan),
                _rec("inf-grad", thermal_grad_c_mm=math.inf),
                _rec("sentinel-khz", inductor_khz=-999.0),
                _rec("oob-pyro", pyro_temp_c=1950.0),
            ]
        )
        self.assertEqual([r.record_id for r in batch.active_records], ["ok"])
        self.assertEqual(batch.dropped.sentinel_or_nan, 4)

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        svc = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=50_000))
        recs = [
            _rec("r4", throw_id=3, journal_kind="pin", coil_zone="Z2", pass_index=2, scan_ts_ms=12_000),
            _rec("r1", throw_id=1, journal_kind="main", coil_zone="Z1", pass_index=1, scan_ts_ms=10_000),
            _rec("r3", throw_id=2, journal_kind="pin", coil_zone="Z2", pass_index=1, scan_ts_ms=11_000),
            _rec("r2", throw_id=1, journal_kind="pin", coil_zone="Z1", pass_index=1, scan_ts_ms=10_500),
        ]
        base_ids = [r.record_id for r in svc.ingest(recs).active_records]
        shuffled = list(recs)
        random.Random(77).shuffle(shuffled)
        shuf_ids = [r.record_id for r in svc.ingest(shuffled).active_records]
        self.assertEqual(base_ids, shuf_ids)
        self.assertEqual(base_ids, ["r1", "r2", "r3", "r4"])
        self.assertLess(canonical_sort_key(recs[1]), canonical_sort_key(recs[0]))

    def test_duplicate_record_ids_deduplicated_deterministically(self) -> None:
        svc = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=50_000))
        batch = svc.ingest(
            [
                _rec("dup-1", throw_id=2, scan_ts_ms=11_000),
                _rec("dup-1", throw_id=1, scan_ts_ms=10_000),
                _rec("uniq-2", throw_id=2, scan_ts_ms=12_000),
            ]
        )
        self.assertEqual(batch.active_count, 2)
        self.assertEqual(batch.dropped.duplicate_id, 1)
        self.assertEqual(batch.active_records[0].throw_id, 1)

    def test_parse_scan_records_validates_schema_and_buckets(self) -> None:
        parsed = parse_scan_records(
            [
                {
                    "record_id": "P-1",
                    "crankshaft_id": "MAN-6S70",
                    "throw_id": 2,
                    "journal_kind": "pin",
                    "coil_zone": "z2",
                    "scan_ts_ms": 15_000,
                    "inductor_khz": 3.1,
                    "spray_bar": 4.5,
                    "pyro_temp_c": 925.0,
                    "target_depth_mm": 6.3,
                }
            ]
        )
        self.assertEqual(parsed[0].coil_zone, "Z2")
        svc = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=20_000))
        batch = svc.ingest(parsed)
        self.assertEqual(list(svc.split_by_coil_zone(batch).keys()), ["Z2"])
        self.assertEqual(list(svc.split_by_throw(batch).keys()), [2])
        with self.assertRaises(ScanIntakeError):
            parse_scan_records([{"record_id": "bad", "journal_kind": "cam", "throw_id": 1, "scan_ts_ms": 1}])


if __name__ == "__main__":
    unittest.main()
