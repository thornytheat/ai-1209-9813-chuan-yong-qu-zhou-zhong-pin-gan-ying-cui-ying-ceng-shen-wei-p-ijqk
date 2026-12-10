"""Tests for the global calibration registry: order-independent moments and thermal partition."""

from __future__ import annotations

import random
import unittest

from crank_quench_depth.calibration_ledger import (
    CalibrationConfig,
    CalibrationRegistry,
    CalibrationState,
)
from crank_quench_depth.hardness_verifier.service import generate_synthetic_crank_scans


class TestCalibrationLedger(unittest.TestCase):
    def test_incremental_fold_matches_full_rebuild(self) -> None:
        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(96, cycle_cutoff_ms=cutoff, seed=21)

        full = CalibrationRegistry(CalibrationConfig(), spec_version=1)
        full.rebuild(records, spec_version=1)
        full_state = full.snapshot()

        incremental = CalibrationRegistry(CalibrationConfig(), spec_version=1)
        shuffled = list(records)
        random.Random(7).shuffle(shuffled)
        sizes = (2, 5, 3, 7)
        idx, s_idx = 0, 0
        while idx < len(shuffled):
            step = sizes[s_idx % len(sizes)]
            incremental.fold_records(shuffled[idx : idx + step])
            idx += step
            s_idx += 1
        inc_state = incremental.snapshot()

        self.assertEqual(full_state.active_count, inc_state.active_count)
        self.assertEqual(full_state.thermal_count, inc_state.thermal_count)
        for channel, moment in full_state.moments.items():
            other = inc_state.moments[channel]
            self.assertEqual(moment.weight_sum, other.weight_sum)
            self.assertEqual(moment.weighted_mean, other.weighted_mean)
            self.assertEqual(moment.weighted_m2, other.weighted_m2)
        self.assertEqual(full_state.thermal_log_weight_sum, inc_state.thermal_log_weight_sum)

        # Standardized features must be identical regardless of fold order.
        full_feat = {f.record_id: f for f in full.standardize(records)}
        inc_feat = {f.record_id: f for f in incremental.standardize(records)}
        self.assertEqual(set(full_feat), set(inc_feat))
        for rid, feat in full_feat.items():
            other = inc_feat[rid]
            self.assertEqual(feat.freq_z, other.freq_z)
            self.assertEqual(feat.spray_z, other.spray_z)
            self.assertEqual(feat.pyro_z, other.pyro_z)
            self.assertEqual(feat.thermal_weight, other.thermal_weight)

    def test_thermal_partition_survives_extreme_gradients(self) -> None:
        import math

        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(4, cycle_cutoff_ms=cutoff, seed=2)
        # Force one extreme gradient to exercise the rebase-on-max path without overflow.
        records = list(records)
        records[0] = _with_grad(records[0], 25_000.0)
        registry = CalibrationRegistry(spec_version=1)
        registry.rebuild(records, spec_version=1)
        features = registry.standardize(records)
        self.assertTrue(all(math.isfinite(f.thermal_weight) and f.thermal_weight >= 0.0 for f in features))
        # Mirrors safe_thermal_weights: gradient softmax normalizes to 1 regardless of sample weight.
        self.assertAlmostEqual(sum(f.thermal_weight for f in features), 1.0, places=12)

    def test_state_round_trip_preserves_moments(self) -> None:
        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(20, cycle_cutoff_ms=cutoff, seed=9)
        registry = CalibrationRegistry(spec_version=1)
        registry.rebuild(records, spec_version=1)
        payload = registry.snapshot().to_dict()

        restored = CalibrationRegistry(spec_version=1)
        state = restored.load_state_dict(payload)
        self.assertEqual(state.active_count, registry.snapshot().active_count)
        features_a = {f.record_id: f for f in registry.standardize(records)}
        features_b = {f.record_id: f for f in restored.standardize(records)}
        for rid, feat in features_a.items():
            self.assertEqual(feat.pyro_z, features_b[rid].pyro_z)
            self.assertEqual(feat.thermal_weight, features_b[rid].thermal_weight)

    def test_empty_registry_is_safe(self) -> None:
        registry = CalibrationRegistry(spec_version=1)
        state = registry.rebuild((), spec_version=1)
        self.assertTrue(state.is_empty())
        self.assertEqual(registry.standardize(()), ())
        self.assertEqual(CalibrationState.empty(3).active_count, 0)

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            CalibrationConfig(variance_floor=0.0).validate()
        with self.assertRaises(ValueError):
            CalibrationConfig(thermal_scale_beta=-1.0).validate()


def _with_grad(record, gradient: float):
    from dataclasses import replace

    return replace(record, thermal_grad_c_mm=gradient)


if __name__ == "__main__":
    unittest.main()
