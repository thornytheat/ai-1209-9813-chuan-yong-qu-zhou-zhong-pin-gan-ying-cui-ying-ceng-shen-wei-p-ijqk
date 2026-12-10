"""Tests for crack_risk_gate overheat quarantine, outlier attenuation, and extreme stress normalization."""

from __future__ import annotations

import math
import unittest

from crank_quench_depth.case_depth_norm.contracts import NormalizedJournalSample
from crank_quench_depth.crack_risk_gate import (
    CrackGateConfig,
    CrackRiskGateService,
    GateSpecVersionError,
    normalize_stress_distribution,
    safe_logistic_prob,
)


def _sample(
    rid: str,
    pyro: float = 920.0,
    grad: float = 75.0,
    pyro_z: float = 0.2,
    weight: float = 1.0,
    spec: int = 1,
) -> NormalizedJournalSample:
    return NormalizedJournalSample(
        record_id=rid,
        crankshaft_id="CRANK-GATE",
        throw_id=2,
        journal_kind="pin",
        coil_zone="Z2-PIN",
        pass_index=1,
        scan_ts_ms=10_000,
        freq_z=0.1,
        spray_z=-0.1,
        pyro_z=pyro_z,
        thermal_weight=0.25,
        raw_pyro_temp_c=pyro,
        raw_thermal_grad=grad,
        target_depth_mm=6.25,
        sample_weight=weight,
        spec_version=spec,
    )


class TestCrackRiskGate(unittest.TestCase):
    def test_extreme_stress_scores_avoid_overflow_and_underflow(self) -> None:
        self.assertEqual(safe_logistic_prob(10_000.0), 1.0)
        self.assertEqual(safe_logistic_prob(-10_000.0), 0.0)
        self.assertAlmostEqual(safe_logistic_prob(0.0), 0.5, places=12)

        high_probs, high_logs, high_lp = normalize_stress_distribution([5000.0, 5002.0, 5001.0])
        self.assertAlmostEqual(sum(high_probs), 1.0, places=12)
        self.assertTrue(all(math.isfinite(p) and p > 0.0 for p in high_probs))
        self.assertTrue(all(math.isfinite(lp) for lp in high_logs))
        self.assertTrue(math.isfinite(high_lp))

        low_probs, low_logs, low_lp = normalize_stress_distribution([-5000.0, -5002.0, -5001.0])
        self.assertAlmostEqual(sum(low_probs), 1.0, places=12)
        self.assertTrue(all(math.isfinite(p) and p > 0.0 for p in low_probs))
        self.assertTrue(all(math.isfinite(lp) for lp in low_logs))
        self.assertTrue(math.isfinite(low_lp))

    def test_overheat_quarantine_and_stale_spec_rejection(self) -> None:
        gate = CrackRiskGateService(CrackGateConfig(), active_spec_version=2)
        outcome = gate.evaluate(
            [
                _sample("norm-1", pyro=918.0, grad=72.0, pyro_z=0.1, weight=1.0, spec=2),
                _sample("overheat-2", pyro=1080.0, grad=140.0, pyro_z=3.8, weight=1.0, spec=2),
                _sample("gradshock-3", pyro=935.0, grad=460.0, pyro_z=1.2, weight=1.0, spec=2),
            ],
            batch_spec_version=2,
        )
        self.assertEqual(outcome.admitted_count, 1)
        self.assertEqual(outcome.quarantined_count, 2)
        self.assertEqual(outcome.weight_overrides["norm-1"], 1.0)
        self.assertEqual(outcome.weight_overrides["overheat-2"], 0.0)
        self.assertEqual(outcome.weight_overrides["gradshock-3"], 0.0)
        self.assertEqual(len(outcome.holds), 2)

        with self.assertRaises(GateSpecVersionError):
            gate.evaluate([_sample("stale-batch", spec=1)], batch_spec_version=1)
        with self.assertRaises(GateSpecVersionError):
            gate.evaluate([_sample("stale-item", spec=1)], batch_spec_version=2)

    def test_moderate_outlier_attenuates_weight_without_full_quarantine(self) -> None:
        gate = CrackRiskGateService(CrackGateConfig(), active_spec_version=1)
        outcome = gate.evaluate(
            [
                _sample("normal", pyro=918.0, grad=70.0, pyro_z=0.3, weight=1.5, spec=1),
                _sample("mild-outlier", pyro=995.0, grad=140.0, pyro_z=3.6, weight=1.5, spec=1),
            ],
            batch_spec_version=1,
        )
        self.assertEqual(outcome.admitted_count, 1)
        self.assertEqual(outcome.attenuated_count, 1)
        self.assertEqual(outcome.quarantined_count, 0)
        att_w = outcome.weight_overrides["mild-outlier"]
        self.assertGreater(att_w, 0.0)
        self.assertLess(att_w, 1.5)

    def test_sync_spec_version_fences_previously_valid_samples(self) -> None:
        gate = CrackRiskGateService(active_spec_version=1)
        ok = gate.evaluate([_sample("s1", spec=1)], batch_spec_version=1)
        self.assertEqual(ok.admitted_count, 1)
        gate.sync_spec_version(4)
        with self.assertRaises(GateSpecVersionError):
            gate.evaluate([_sample("s1", spec=1)], batch_spec_version=1)

    def test_empty_sample_list_returns_clean_outcome(self) -> None:
        gate = CrackRiskGateService(active_spec_version=1)
        outcome = gate.evaluate([], batch_spec_version=1)
        self.assertEqual(outcome.decisions, ())
        self.assertEqual(outcome.holds, ())
        self.assertEqual(outcome.summary_dict()["admitted_count"], 0)

    def test_non_finite_stress_score_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            safe_logistic_prob(math.nan)
        with self.assertRaises(ValueError):
            normalize_stress_distribution([1.0, math.inf])


if __name__ == "__main__":
    unittest.main()
