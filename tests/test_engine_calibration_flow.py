"""End-to-end engine tests for hold-aware calibration, topology invariance, late holds, rollback."""

from __future__ import annotations

import random
import time
import tracemalloc
import unittest
from dataclasses import replace

from crank_quench_depth.crack_risk_gate.contracts import GateSpecVersionError
from crank_quench_depth.coil_shard_merge.contracts import ShardFenceError
from crank_quench_depth.hardness_verifier.service import generate_synthetic_crank_scans
from crank_quench_depth.inductor_grad_acc.contracts import StaleSpecVersionError
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord
from crank_quench_depth.pipeline import QuenchAlignmentEngine
from crank_quench_depth.quench_wal_store.contracts import LedgerError

CUTOFF = 1_700_000_500_000


def _content(cp: dict):
    model = dict(cp["model_state"])
    model.pop("spec_version")
    digest = dict(cp["shard_digest"])
    digest.pop("spec_version")
    calibration = dict(cp["calibration"])
    calibration.pop("spec_version")
    return (
        tuple(model["weights"]),
        model["bias_mm"],
        model["step_count"],
        digest["parity_sha256"],
        digest["global_mean_depth_mm"],
        digest["zone_means_mm"],
        calibration,
    )


def _run(parts):
    engine = QuenchAlignmentEngine(":memory:")
    ver = 1
    try:
        for index, part in enumerate(parts):
            tagged = [replace(r, spec_version=ver) for r in part]
            receipt = engine.commit_batch(f"batch-{index}", tagged, CUTOFF, expected_spec_version=ver)
            ver = int(receipt["spec_version"])
        return _content(engine.get_specs_overview()["active_checkpoint"])
    finally:
        engine.close()


class TestCalibrationIsolationAndTopology(unittest.TestCase):
    def test_overheated_journal_excluded_before_calibration(self) -> None:
        good = generate_synthetic_crank_scans(20, cycle_cutoff_ms=CUTOFF, seed=11)
        hot = JournalScanRecord(
            "HOT-X", "C", 1, "main", "Z1-MAIN-FORE", 1, CUTOFF - 100,
            3.1, 4.7, 1090.0, 480.0, 6.3, 1.0, "active", 1,
        )

        clean_engine = QuenchAlignmentEngine(":memory:")
        clean_engine.commit_batch("clean", good, CUTOFF, expected_spec_version=1)
        clean_cal = dict(clean_engine.get_specs_overview()["active_checkpoint"]["calibration"])
        clean_engine.close()

        dirty_engine = QuenchAlignmentEngine(":memory:")
        dirty_engine.commit_batch("dirty", list(good) + [hot], CUTOFF, expected_spec_version=1)
        overview = dirty_engine.get_specs_overview()
        dirty_cal = dict(overview["active_checkpoint"]["calibration"])
        holds = overview["active_crack_holds"]
        dirty_engine.close()

        self.assertEqual([h["record_id"] for h in holds], ["HOT-X"])
        self.assertIn("overheat_pyro_limit", holds[0]["reason"])
        self.assertEqual(clean_cal["active_count"], dirty_cal["active_count"])
        clean_cal.pop("spec_version")
        dirty_cal.pop("spec_version")
        self.assertEqual(clean_cal, dirty_cal)

    def test_split_shard_shuffle_single_match_full_batch(self) -> None:
        records = generate_synthetic_crank_scans(30, cycle_cutoff_ms=CUTOFF, seed=7)
        baseline = _run([records])

        split = _run([records[:15], records[15:]])
        self.assertEqual(split, baseline)

        shuffled = list(records)
        random.Random(123).shuffle(shuffled)
        chunks = [shuffled[i : i + 4] for i in range(0, len(shuffled), 4)]
        self.assertEqual(_run(chunks), baseline)

        zones: dict = {}
        for rec in records:
            zones.setdefault(rec.coil_zone, []).append(rec)
        zone_parts = [zones[z] for z in sorted(zones, reverse=True)]
        self.assertEqual(_run(zone_parts), baseline)

        self.assertEqual(_run([[rec] for rec in records]), baseline)

    def test_late_hold_invalidates_old_calibration_but_keeps_unrelated_results(self) -> None:
        records = list(generate_synthetic_crank_scans(20, cycle_cutoff_ms=CUTOFF, seed=11))
        target = records[5]
        engine = QuenchAlignmentEngine(":memory:")
        try:
            commit = engine.commit_batch("lot", records, CUTOFF, expected_spec_version=1)
            ver = int(commit["spec_version"])
            before_count = engine.get_specs_overview()["active_checkpoint"]["calibration"]["active_count"]

            result = engine.apply_late_holds("lot", [target.record_id], expected_spec_version=ver)
            self.assertEqual(result["new_spec_version"], ver + 1)
            self.assertEqual(result["affected_record_count"], 1)
            self.assertEqual(result["unaffected_active_count"], before_count - 1)

            overview = engine.get_specs_overview()
            self.assertEqual([h["record_id"] for h in overview["active_crack_holds"]], [target.record_id])
            self.assertEqual(overview["active_crack_holds"][0]["origin"], "late_hold")
            self.assertEqual(
                overview["active_checkpoint"]["calibration"]["active_count"], before_count - 1
            )
            total_active = sum(z["active_count"] for z in overview["live_shard_zones"].values())
            self.assertEqual(total_active, before_count - 1)

            # Idempotent re-application does not create duplicate holds or advance state.
            replay = engine.apply_late_holds("lot", [target.record_id], expected_spec_version=ver + 1)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(list(replay["newly_held_record_ids"]), [])

            # Stale shards carrying the old fence version are rejected.
            stale = engine.merger_service.build_fragment_from_records("stale", [target], spec_version=ver)
            with self.assertRaises(ShardFenceError):
                engine.merger_service.merge_fragment(stale)
        finally:
            engine.close()

    def test_rollback_restores_calibration_and_holds_to_same_historical_state(self) -> None:
        lot1 = generate_synthetic_crank_scans(8, "C1", CUTOFF, seed=1, spec_version=1)
        lot2 = generate_synthetic_crank_scans(8, "C2", CUTOFF, seed=2, spec_version=1)
        engine = QuenchAlignmentEngine(":memory:")
        try:
            r1 = engine.commit_batch("b1", lot1, CUTOFF, expected_spec_version=1)
            v2 = int(r1["spec_version"])
            hold = engine.apply_late_holds("b1", [lot1[3].record_id], expected_spec_version=v2)
            v3 = int(hold["new_spec_version"])
            r2 = engine.commit_batch("b2", lot2, CUTOFF, expected_spec_version=v3)
            v4 = int(r2["spec_version"])

            target_cp = engine.wal_store.get_checkpoint(v3)
            target_cal = dict(target_cp.calibration)
            target_cal.pop("spec_version")

            rollback = engine.rollback_spec(target_version=v3, expected_spec_version=v4)
            self.assertEqual(rollback["invalidated_batch_keys"], ["b2"])
            overview = engine.get_specs_overview()
            restored_cal = dict(overview["active_checkpoint"]["calibration"])
            restored_cal.pop("spec_version")
            self.assertEqual(restored_cal, target_cal)
            self.assertEqual(
                sorted(h["record_id"] for h in overview["active_crack_holds"]),
                [lot1[3].record_id],
            )
            self.assertEqual(
                [c["status"] for c in overview["commits"] if c["batch_key"] == "b2"], ["retracted"]
            )

            # Rolling back across the hold event supersedes that hold and restores pre-hold cal.
            pre_hold_cp = engine.wal_store.get_checkpoint(v2)
            pre_hold_cal = dict(pre_hold_cp.calibration)
            pre_hold_cal.pop("spec_version")
            engine.rollback_spec(target_version=v2, expected_spec_version=rollback["new_spec_version"])
            overview2 = engine.get_specs_overview()
            self.assertEqual(overview2["active_crack_holds"], [])
            cal2 = dict(overview2["active_checkpoint"]["calibration"])
            cal2.pop("spec_version")
            self.assertEqual(cal2, pre_hold_cal)
        finally:
            engine.close()

    def test_unknown_late_hold_batch_or_record_rejected(self) -> None:
        records = generate_synthetic_crank_scans(6, cycle_cutoff_ms=CUTOFF, seed=3)
        engine = QuenchAlignmentEngine(":memory:")
        try:
            engine.commit_batch("lot", records, CUTOFF, expected_spec_version=1)
            with self.assertRaises(LedgerError):
                engine.apply_late_holds("missing-batch", [records[0].record_id], expected_spec_version=2)
            with self.assertRaises(LedgerError):
                engine.apply_late_holds("lot", ["UNKNOWN-ID"], expected_spec_version=2)
        finally:
            engine.close()

    def test_ten_thousand_scan_commit_meets_latency_and_memory_budget(self) -> None:
        records = generate_synthetic_crank_scans(10_000, cycle_cutoff_ms=CUTOFF, seed=3)
        tracemalloc.start()
        engine = QuenchAlignmentEngine(":memory:")
        start = time.perf_counter()
        try:
            engine.commit_batch("bulk", records, CUTOFF, expected_spec_version=1)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            engine.close()
        self.assertLess(elapsed_ms, 15_000.0)
        self.assertLess(peak_bytes, 64 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
