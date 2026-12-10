"""Tests for coil_shard_merge compensated pair arithmetic and canonical shard reduction."""

from __future__ import annotations

import random
import unittest

from crank_quench_depth.coil_shard_merge import (
    CoilShardMergeService,
    CompensatedPair,
    ShardFenceError,
    pair_add,
    pair_from_float,
    pair_sub,
    two_sum,
)
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord


def _rec(rid: str, zone: str, depth: float, pyro: float = 920.0, weight: float = 1.0, spec: int = 1) -> JournalScanRecord:
    return JournalScanRecord(
        record_id=rid,
        crankshaft_id="CRANK-MERGE",
        throw_id=1,
        journal_kind="main",
        coil_zone=zone,
        pass_index=1,
        scan_ts_ms=10_000,
        inductor_khz=3.0,
        spray_bar=4.5,
        pyro_temp_c=pyro,
        thermal_grad_c_mm=70.0,
        target_depth_mm=depth,
        sample_weight=weight,
        slot_mode="active",
        spec_version=spec,
    )


class TestCoilShardMerge(unittest.TestCase):
    def test_compensated_pair_preserves_tiny_terms_across_large_magnitude(self) -> None:
        s, err = two_sum(1e16, 1.0)
        self.assertEqual(s, 1e16)
        self.assertEqual(err, 1.0)

        acc = pair_from_float(1e16)
        for _ in range(1000):
            acc = pair_add(acc, pair_from_float(0.25))
        acc = pair_sub(acc, pair_from_float(1e16))
        self.assertAlmostEqual(acc.value, 250.0, places=12)

    def test_exact_parity_across_partitions_and_shuffles(self) -> None:
        zones = ("Z1-FORE", "Z2-PORT", "Z3-MID", "Z4-STBD")
        recs = [
            _rec(
                f"R{i:03d}",
                zone=zones[i % len(zones)],
                depth=6.0 + 0.031 * i + 1e-7 * (i * i),
                pyro=910.0 + 0.73 * i,
                weight=0.7 + 0.19 * (i % 5),
            )
            for i in range(28)
        ]

        full_svc = CoilShardMergeService(active_spec_version=1)
        full_state = full_svc.merge_fragment(full_svc.build_fragment_from_records("full", recs))

        single_svc = CoilShardMergeService(active_spec_version=1)
        shuffled = list(recs)
        random.Random(321).shuffle(shuffled)
        for idx, rec in enumerate(shuffled):
            single_svc.merge_fragment(single_svc.build_fragment_from_records(f"s-{idx}", [rec]))
        single_state = single_svc.snapshot()

        zone_svc = CoilShardMergeService(active_spec_version=1)
        frags = [
            zone_svc.build_fragment_from_records(f"zone-{z}", [r for r in recs if r.coil_zone == z])
            for z in reversed(zones)
        ]
        zone_state = zone_svc.merge_many(frags)

        self.assertEqual(full_state.digest.parity_sha256, single_state.digest.parity_sha256)
        self.assertEqual(full_state.digest.parity_sha256, zone_state.digest.parity_sha256)
        self.assertAlmostEqual(
            full_state.digest.global_mean_depth_mm,
            single_state.digest.global_mean_depth_mm,
            places=14,
        )

    def test_retraction_cancels_late_shard_contribution_exactly(self) -> None:
        lot_a = [_rec(f"A{i}", "Z1", 6.1 + 0.05 * i, weight=1.2) for i in range(6)]
        lot_b = [_rec(f"B{i}", "Z1", 8.9 + 0.11 * i, weight=2.5) for i in range(5)]

        ref = CoilShardMergeService(active_spec_version=1)
        ref_state = ref.merge_fragment(ref.build_fragment_from_records("lot-a", lot_a))

        live = CoilShardMergeService(active_spec_version=1)
        live.merge_fragment(live.build_fragment_from_records("lot-a", lot_a))
        live.merge_fragment(live.build_fragment_from_records("lot-b", lot_b))
        after_retract = live.retract_fragment("lot-b")

        self.assertEqual(after_retract.total_active, ref_state.total_active)
        self.assertAlmostEqual(
            after_retract.digest.global_mean_depth_mm,
            ref_state.digest.global_mean_depth_mm,
            places=14,
        )
        self.assertEqual(after_retract.digest.parity_sha256, ref_state.digest.parity_sha256)

    def test_duplicate_fragment_id_is_idempotent(self) -> None:
        svc = CoilShardMergeService(active_spec_version=1)
        frag = svc.build_fragment_from_records("batch-01", [_rec("R1", "Z1", 6.25, weight=1.5)])
        s1 = svc.merge_fragment(frag)
        s2 = svc.merge_fragment(frag)
        self.assertEqual(s1.total_active, 1)
        self.assertEqual(s2.total_active, 1)
        self.assertEqual(s1.digest.parity_sha256, s2.digest.parity_sha256)

    def test_stale_spec_fragment_rejected_after_fence_advance(self) -> None:
        svc = CoilShardMergeService(active_spec_version=1)
        old_frag = svc.build_fragment_from_records("old", [_rec("R1", "Z1", 6.2, spec=1)], spec_version=1)
        svc.advance_spec_version(3, reset_state=True)
        with self.assertRaises(ShardFenceError):
            svc.merge_fragment(old_frag)

    def test_zero_weight_overrides_exclude_quarantined_records(self) -> None:
        svc = CoilShardMergeService(active_spec_version=1)
        recs = [_rec("ok", "Z1", 6.0, weight=1.0), _rec("hold", "Z1", 12.0, weight=1.0)]
        frag = svc.build_fragment_from_records("f1", recs, weight_overrides={"ok": 1.0, "hold": 0.0})
        state = svc.merge_fragment(frag)
        self.assertEqual(state.total_active, 1)
        self.assertAlmostEqual(state.digest.global_mean_depth_mm, 6.0, places=12)
        self.assertEqual(CompensatedPair(1.5, 0.25).to_tuple(), (1.5, 0.25))


if __name__ == "__main__":
    unittest.main()
