"""Tests for inductor_grad_acc micro-batch accumulation, global L2 clip, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from crank_quench_depth.case_depth_norm.contracts import NormalizedJournalSample
from crank_quench_depth.inductor_grad_acc import (
    AccumulatorConfig,
    InductorGradAccumulatorService,
    InductorModelState,
    StaleSpecVersionError,
    clip_gradient_l2,
    effective_pass_lr,
)


def _norm_sample(
    rid: str,
    freq_z: float,
    spray_z: float,
    pyro_z: float,
    t_weight: float,
    target: float,
    weight: float = 1.0,
    spec: int = 1,
) -> NormalizedJournalSample:
    return NormalizedJournalSample(
        record_id=rid,
        crankshaft_id="CRANK-GRAD",
        throw_id=1,
        journal_kind="main",
        coil_zone="Z1",
        pass_index=1,
        scan_ts_ms=10_000,
        freq_z=freq_z,
        spray_z=spray_z,
        pyro_z=pyro_z,
        thermal_weight=t_weight,
        raw_pyro_temp_c=920.0,
        raw_thermal_grad=80.0,
        target_depth_mm=target,
        sample_weight=weight,
        spec_version=spec,
    )


class TestInductorGradAcc(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_with_norm_clip(self) -> None:
        # Tight max_grad_norm ensures clipping triggers; naive per-micro-batch clipping would diverge!
        cfg = AccumulatorConfig(base_lr=0.05, pass_decay=0.9, max_grad_norm=0.8, l2_penalty=1e-3)
        samples = [
            _norm_sample("s1", 1.8, -0.9, 2.2, 0.20, target=9.5, weight=1.3),
            _norm_sample("s2", -1.4, 1.5, -1.7, 0.15, target=3.8, weight=0.7),
            _norm_sample("s3", 0.6, 0.4, 1.1, 0.30, target=8.2, weight=1.1),
            _norm_sample("s4", -0.5, -1.2, 0.9, 0.25, target=5.1, weight=1.6),
            _norm_sample("s5", 2.1, -0.3, -0.8, 0.10, target=7.9, weight=0.9),
        ]

        full_acc = InductorGradAccumulatorService(config=cfg, initial_model=InductorModelState(spec_version=1))
        full_acc.accumulate_samples(samples)
        full_res = full_acc.apply_step(expected_spec_version=1)
        self.assertTrue(full_res.was_clipped)

        single_acc = InductorGradAccumulatorService(config=cfg, initial_model=InductorModelState(spec_version=1))
        for smp in samples:
            single_acc.accumulate_samples([smp])
        single_res = single_acc.apply_step(expected_spec_version=1)

        micro_acc = InductorGradAccumulatorService(config=cfg, initial_model=InductorModelState(spec_version=1))
        micro_acc.accumulate_samples(samples[0:2])
        micro_acc.accumulate_samples(samples[2:5])
        micro_res = micro_acc.apply_step(expected_spec_version=1)

        for idx in range(4):
            self.assertAlmostEqual(full_res.updated_model.weights[idx], single_res.updated_model.weights[idx], places=14)
            self.assertAlmostEqual(full_res.updated_model.weights[idx], micro_res.updated_model.weights[idx], places=14)
        self.assertAlmostEqual(full_res.updated_model.bias_mm, single_res.updated_model.bias_mm, places=14)
        self.assertAlmostEqual(full_res.updated_model.bias_mm, micro_res.updated_model.bias_mm, places=14)

    def test_pass_decay_schedule_reduces_lr_with_floor(self) -> None:
        cfg = AccumulatorConfig(base_lr=0.1, pass_decay=0.5, min_lr=0.02)
        self.assertAlmostEqual(effective_pass_lr(cfg, 0), 0.1, places=12)
        self.assertAlmostEqual(effective_pass_lr(cfg, 1), 0.05, places=12)
        self.assertAlmostEqual(effective_pass_lr(cfg, 2), 0.025, places=12)
        self.assertAlmostEqual(effective_pass_lr(cfg, 3), 0.02, places=12)

    def test_clip_gradient_l2_enforces_exact_norm_bound(self) -> None:
        cw, cb, raw_n, clip_n, clipped = clip_gradient_l2((3.0, 4.0, 0.0, 0.0), 0.0, max_norm=2.5)
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_n, 5.0, places=12)
        self.assertAlmostEqual(clip_n, 2.5, places=12)
        self.assertAlmostEqual(math.hypot(cw[0], cw[1]), 2.5, places=12)
        self.assertEqual(cb, 0.0)

    def test_stale_spec_version_rejected_on_accumulate_and_step(self) -> None:
        acc = InductorGradAccumulatorService(initial_model=InductorModelState(spec_version=2))
        stale = _norm_sample("stale", 0.5, 0.1, 0.2, 0.25, target=6.5, spec=1)
        with self.assertRaises(StaleSpecVersionError):
            acc.accumulate_samples([stale], spec_version=1)
        with self.assertRaises(StaleSpecVersionError):
            acc.accumulate_samples([stale], spec_version=2)  # Sample itself carries spec=1
        with self.assertRaises(StaleSpecVersionError):
            acc.apply_step(expected_spec_version=1)

    def test_sync_spec_version_clears_pending_buffer_on_rollback(self) -> None:
        acc = InductorGradAccumulatorService(initial_model=InductorModelState(spec_version=2))
        s = _norm_sample("ok", 0.3, -0.2, 0.4, 0.5, target=6.5, spec=2)
        acc.accumulate_samples([s], spec_version=2)
        self.assertEqual(acc.pending_sample_count, 1)

        base_state = InductorModelState(spec_version=1, step_count=0, weights=(0.1, 0.2, 0.3, 0.4), bias_mm=6.0)
        acc.sync_spec_version(3, restored_model=base_state, reset_buffer=True)
        self.assertEqual(acc.active_spec_version, 3)
        self.assertEqual(acc.pending_sample_count, 0)
        self.assertEqual(acc.model_state.weights, (0.1, 0.2, 0.3, 0.4))

    def test_empty_buffer_step_is_safe_noop(self) -> None:
        acc = InductorGradAccumulatorService(initial_model=InductorModelState(spec_version=1))
        res = acc.apply_step(expected_spec_version=1)
        self.assertEqual(res.effective_samples, 0)
        self.assertEqual(res.step_count, 0)
        self.assertEqual(acc.pending_summary()["pending_samples"], 0)


if __name__ == "__main__":
    unittest.main()
