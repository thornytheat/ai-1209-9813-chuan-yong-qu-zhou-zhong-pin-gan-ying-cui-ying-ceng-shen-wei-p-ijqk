"""Tests for case_depth_norm shifted centered standardization and thermal weighting."""

from __future__ import annotations

import math
import random
import unittest

from crank_quench_depth.case_depth_norm import (
    CaseDepthNormalizerService,
    NormConfig,
    merge_channel_moments,
    safe_thermal_weights,
)
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord


def _sample(
    rid: str,
    khz: float = 3.0,
    bar: float = 4.5,
    pyro: float = 920.0,
    grad: float = 80.0,
    weight: float = 1.0,
    slot_mode: str = "active",
) -> JournalScanRecord:
    return JournalScanRecord(
        record_id=rid,
        crankshaft_id="CRANK-NORM",
        throw_id=1,
        journal_kind="main",
        coil_zone="Z1",
        pass_index=1,
        scan_ts_ms=10_000,
        inductor_khz=khz,
        spray_bar=bar,
        pyro_temp_c=pyro,
        thermal_grad_c_mm=grad,
        target_depth_mm=6.2,
        sample_weight=weight,
        slot_mode=slot_mode,
    )


class TestCaseDepthNorm(unittest.TestCase):
    def test_large_offset_cancellation_and_zero_variance_guard(self) -> None:
        svc = CaseDepthNormalizerService(NormConfig(variance_floor=1e-18))
        # Large baseline offset (1e9) with exact unit steps where naive sum(x^2)/n - mean^2 loses all precision
        base = 1e9
        records = [
            _sample("a", khz=3.0, bar=4.5, pyro=base + 1.0),
            _sample("b", khz=3.0, bar=4.5, pyro=base + 2.0),
            _sample("c", khz=3.0, bar=4.5, pyro=base + 3.0),
            _sample("d", khz=3.0, bar=4.5, pyro=base + 4.0),
        ]
        bundle = svc.transform(records)
        pyro_state = bundle.stats.channels["pyro_temp_c"]
        # True population variance of {1, 2, 3, 4} is exact 1.25
        self.assertAlmostEqual(pyro_state.variance, 1.25, places=12)
        # Constant channels (khz, bar) must trigger zero-variance guard and return 0.0 z-score
        self.assertIn("inductor_khz", bundle.stats.zero_variance_channels)
        self.assertIn("spray_bar", bundle.stats.zero_variance_channels)
        for smp in bundle.samples:
            self.assertEqual(smp.freq_z, 0.0)
            self.assertEqual(smp.spray_z, 0.0)
            self.assertTrue(math.isfinite(smp.pyro_z))

    def test_empty_throw_and_inactive_only_guard(self) -> None:
        svc = CaseDepthNormalizerService()
        empty_bundle = svc.transform([])
        self.assertTrue(empty_bundle.stats.is_empty)
        self.assertEqual(empty_bundle.samples, ())
        self.assertEqual(empty_bundle.stats.active_count, 0)

        inactive_only = svc.transform([_sample("pad", slot_mode="padding"), _sample("air", slot_mode="air_cool")])
        self.assertTrue(inactive_only.stats.is_empty)
        self.assertEqual(inactive_only.samples, ())

    def test_parallel_moment_merge_matches_full_batch_exactly(self) -> None:
        svc = CaseDepthNormalizerService()
        recs = [
            _sample(f"r{i}", khz=2.8 + 0.07 * i, bar=4.1 + 0.13 * (i % 5), pyro=905.0 + 3.7 * i, weight=0.5 + 0.2 * (i % 4))
            for i in range(18)
        ]
        full_snap = svc.fit_snapshot(recs)

        # Merge single-item snapshots in shuffled order
        shuffled = list(recs)
        random.Random(19).shuffle(shuffled)
        single_snaps = [svc.fit_snapshot([r]) for r in shuffled]
        merged_single = svc.merge_snapshots(single_snaps)

        # Merge uneven micro-batch snapshots
        micro_snaps = [svc.fit_snapshot(recs[0:4]), svc.fit_snapshot(recs[4:11]), svc.fit_snapshot(recs[11:18])]
        merged_micro = svc.merge_snapshots(micro_snaps)

        for ch in ("inductor_khz", "spray_bar", "pyro_temp_c"):
            self.assertAlmostEqual(full_snap.channels[ch].mean, merged_single.channels[ch].mean, places=12)
            self.assertAlmostEqual(full_snap.channels[ch].variance, merged_single.channels[ch].variance, places=12)
            self.assertAlmostEqual(full_snap.channels[ch].mean, merged_micro.channels[ch].mean, places=12)
            self.assertAlmostEqual(full_snap.channels[ch].variance, merged_micro.channels[ch].variance, places=12)

    def test_extreme_thermal_gradients_never_overflow_or_underflow(self) -> None:
        high_w, high_lp = safe_thermal_weights([25_000.0, 25_010.0, 25_020.0], beta=0.05)
        self.assertAlmostEqual(sum(high_w), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in high_w))
        self.assertTrue(math.isfinite(high_lp))

        low_w, low_lp = safe_thermal_weights([-25_020.0, -25_010.0, -25_000.0], beta=0.05)
        self.assertAlmostEqual(sum(low_w), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in low_w))
        self.assertTrue(math.isfinite(low_lp))

    def test_zscore_clipping_bounds_extreme_outliers(self) -> None:
        svc = CaseDepthNormalizerService(NormConfig(zscore_clip=4.0))
        recs = [_sample(f"n{i}", pyro=915.0 + (i % 2) * 0.1) for i in range(40)]
        recs.append(_sample("spike", pyro=1550.0))
        bundle = svc.transform(recs)
        spike_sample = next(s for s in bundle.samples if s.record_id == "spike")
        self.assertLessEqual(abs(spike_sample.pyro_z), 4.0)

    def test_merge_mismatched_channel_raises(self) -> None:
        svc = CaseDepthNormalizerService()
        m1 = svc.compute_channel_moments([_sample("a")], "inductor_khz")
        m2 = svc.compute_channel_moments([_sample("b")], "spray_bar")
        with self.assertRaises(ValueError):
            merge_channel_moments(m1, m2)


if __name__ == "__main__":
    unittest.main()
