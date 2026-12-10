"""Tests for hardness_verifier multi-topology parity suite, fault replay, and memory scaling."""

from __future__ import annotations

import unittest

from crank_quench_depth.hardness_verifier import (
    HardnessVerifierService,
    generate_synthetic_crank_scans,
)


class TestHardnessVerifier(unittest.TestCase):
    def test_six_topology_parity_suite_passes_within_tolerance(self) -> None:
        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(count=30, cycle_cutoff_ms=cutoff, seed=9813)
        verifier = HardnessVerifierService()
        report = verifier.verify_topology_parity(records, cycle_cutoff_ms=cutoff, tolerance=1e-12)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.runs), 6)
        self.assertLessEqual(report.max_observed_drift, 1e-12)
        shas = {r.parity_sha256 for r in report.runs}
        self.assertEqual(len(shas), 1)

    def test_fault_replay_verifies_retraction_and_rollback_fencing(self) -> None:
        verifier = HardnessVerifierService()
        report = verifier.run_fault_replay()
        self.assertTrue(report.passed)
        self.assertLessEqual(report.retraction_drift_mm, 1e-12)
        self.assertTrue(report.retraction_digest_match)
        self.assertTrue(report.stale_shard_rejected)
        self.assertTrue(report.stale_grad_rejected)
        self.assertTrue(report.stale_gate_rejected)
        self.assertTrue(report.wal_optimistic_lock_rejected)
        self.assertEqual(report.post_rollback_spec_version, 3)

    def test_linear_memory_probe_bounded_growth(self) -> None:
        verifier = HardnessVerifierService()
        report = verifier.probe_linear_memory(sizes=(40, 120, 360), allowed_growth_ratio=2.5)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.points), 3)
        self.assertLessEqual(report.max_growth_ratio, 2.5)
        self.assertTrue(all(pt.peak_bytes > 0 for pt in report.points))

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        r1 = generate_synthetic_crank_scans(count=12, seed=1234)
        r2 = generate_synthetic_crank_scans(count=12, seed=1234)
        self.assertEqual(r1, r2)

    def test_parity_report_serialization_contains_all_topologies(self) -> None:
        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(count=12, cycle_cutoff_ms=cutoff, seed=55)
        report = HardnessVerifierService().verify_topology_parity(records, cycle_cutoff_ms=cutoff)
        as_dict = report.to_dict()
        names = [r["topology"] for r in as_dict["runs"]]
        self.assertEqual(
            names,
            ["full_batch", "single_item", "micro_batch", "shuffled", "multi_coil_sharded", "padded_with_noise"],
        )

    def test_memory_probe_single_point_ratio_is_unity(self) -> None:
        report = HardnessVerifierService().probe_linear_memory(sizes=(40,))
        self.assertTrue(report.passed)
        self.assertEqual(report.max_growth_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()
