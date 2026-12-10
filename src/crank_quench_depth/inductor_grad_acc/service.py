"""Micro-batch gradient accumulator with global L2 norm clip and spec-version fencing."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple

from crank_quench_depth.case_depth_norm.contracts import NormalizedJournalSample
from crank_quench_depth.coil_shard_merge.contracts import CompensatedPair
from crank_quench_depth.coil_shard_merge.service import pair_add, pair_from_float
from crank_quench_depth.inductor_grad_acc.contracts import (
    FEATURE_COUNT,
    AccumulatorConfig,
    GradientStepResult,
    InductorModelState,
    MicroBatchGradientSlice,
    StaleSpecVersionError,
)


def effective_pass_lr(config: AccumulatorConfig, pass_step: int) -> float:
    """Compute scan-pass decayed learning rate bounded by min_lr."""
    if pass_step < 0:
        raise ValueError("pass_step must be non-negative")
    return max(config.min_lr, config.base_lr * (config.pass_decay ** pass_step))


def clip_gradient_l2(
    grad_weights: Tuple[float, float, float, float],
    grad_bias: float,
    max_norm: float,
) -> Tuple[Tuple[float, float, float, float], float, float, float, bool]:
    """Scale combined weight+bias gradient vector when its L2 norm exceeds max_norm."""
    raw_norm = math.sqrt(math.fsum([g * g for g in grad_weights] + [grad_bias * grad_bias]))
    if raw_norm <= max_norm or raw_norm <= 0.0:
        return grad_weights, grad_bias, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped_w = (grad_weights[0] * scale, grad_weights[1] * scale, grad_weights[2] * scale, grad_weights[3] * scale)
    clipped_b = grad_bias * scale
    clipped_norm = math.sqrt(math.fsum([g * g for g in clipped_w] + [clipped_b * clipped_b]))
    return clipped_w, clipped_b, raw_norm, clipped_norm, True


class InductorGradAccumulatorService:
    """Accumulates compensated gradients across micro-batches with exact batch-size parity."""

    def __init__(self, config: AccumulatorConfig | None = None, initial_model: InductorModelState | None = None) -> None:
        self._config = config or AccumulatorConfig()
        self._config.validate()
        self._model = initial_model or InductorModelState()
        self.reset_buffer()

    @property
    def config(self) -> AccumulatorConfig:
        return self._config

    @property
    def model_state(self) -> InductorModelState:
        return self._model

    @property
    def active_spec_version(self) -> int:
        return self._model.spec_version

    @property
    def pending_sample_count(self) -> int:
        return self._pending_count

    def predict_depth_mm(self, sample: NormalizedJournalSample) -> float:
        """Predict hardened case depth in millimeters for one standardized journal sample."""
        f = sample.feature_vector
        w = self._model.weights
        return self._model.bias_mm + math.fsum((w[0] * f[0], w[1] * f[1], w[2] * f[2], w[3] * f[3]))

    def reset_buffer(self) -> None:
        """Clear pending accumulated micro-batch gradient buffers without touching weights."""
        self._pending_count: int = 0
        self._pending_weight: CompensatedPair = CompensatedPair()
        self._pending_grad_w: Tuple[CompensatedPair, ...] = tuple(CompensatedPair() for _ in range(FEATURE_COUNT))
        self._pending_grad_b: CompensatedPair = CompensatedPair()
        self._pending_sq_err: CompensatedPair = CompensatedPair()

    def sync_spec_version(
        self,
        new_spec_version: int,
        restored_model: InductorModelState | None = None,
        reset_buffer: bool = True,
    ) -> InductorModelState:
        """Fence accumulator to a new spec generation and isolate stale pending buffers."""
        if new_spec_version < 1:
            raise ValueError("new_spec_version must be >= 1")
        src = restored_model if restored_model is not None else self._model
        self._model = InductorModelState(new_spec_version, src.step_count, src.weights, src.bias_mm)
        if reset_buffer:
            self.reset_buffer()
        return self._model

    def compute_micro_slice(
        self,
        samples: Sequence[NormalizedJournalSample],
        spec_version: int | None = None,
        weight_overrides: Mapping[str, float] | None = None,
    ) -> MicroBatchGradientSlice:
        """Compute un-normalized compensated gradient sums for one micro-batch."""
        ver = self._model.spec_version if spec_version is None else spec_version
        if ver != self._model.spec_version:
            raise StaleSpecVersionError(f"micro-batch spec_version {ver} != active {self._model.spec_version}")

        ordered = sorted(
            samples,
            key=lambda s: (s.coil_zone, s.throw_id, s.journal_kind, s.pass_index, s.scan_ts_ms, s.record_id),
        )
        count = 0
        w_sum, g_b, sq_err = CompensatedPair(), CompensatedPair(), CompensatedPair()
        g_w = [CompensatedPair() for _ in range(FEATURE_COUNT)]

        for smp in ordered:
            if smp.spec_version != self._model.spec_version:
                raise StaleSpecVersionError(f"sample '{smp.record_id}' stale spec {smp.spec_version} != {self._model.spec_version}")
            eff_w = weight_overrides.get(smp.record_id, smp.sample_weight) if weight_overrides else smp.sample_weight
            if eff_w <= 0.0:
                continue
            residual = self.predict_depth_mm(smp) - smp.target_depth_mm
            feats = smp.feature_vector
            count += 1
            w_sum = pair_add(w_sum, pair_from_float(eff_w))
            for i in range(FEATURE_COUNT):
                g_w[i] = pair_add(g_w[i], pair_from_float(eff_w * residual * feats[i]))
            g_b = pair_add(g_b, pair_from_float(eff_w * residual))
            sq_err = pair_add(sq_err, pair_from_float(0.5 * eff_w * residual * residual))
        return MicroBatchGradientSlice(ver, count, w_sum, tuple(g_w), g_b, sq_err)

    def accumulate_slice(self, grad_slice: MicroBatchGradientSlice) -> int:
        """Fold a precomputed gradient slice into the compensated pending buffer."""
        if grad_slice.spec_version != self._model.spec_version:
            raise StaleSpecVersionError(f"stale gradient slice spec {grad_slice.spec_version} != active {self._model.spec_version}")
        if grad_slice.sample_count <= 0 or grad_slice.weight_sum.value <= 0.0:
            return self._pending_count
        self._pending_count += grad_slice.sample_count
        self._pending_weight = pair_add(self._pending_weight, grad_slice.weight_sum)
        self._pending_grad_w = tuple(pair_add(self._pending_grad_w[i], grad_slice.grad_weights[i]) for i in range(FEATURE_COUNT))
        self._pending_grad_b = pair_add(self._pending_grad_b, grad_slice.grad_bias)
        self._pending_sq_err = pair_add(self._pending_sq_err, grad_slice.weighted_sq_err)
        return self._pending_count

    def accumulate_samples(
        self,
        samples: Sequence[NormalizedJournalSample],
        spec_version: int | None = None,
        weight_overrides: Mapping[str, float] | None = None,
    ) -> MicroBatchGradientSlice:
        """Compute and fold one micro-batch slice into the pending accumulator."""
        grad_slice = self.compute_micro_slice(samples, spec_version, weight_overrides)
        self.accumulate_slice(grad_slice)
        return grad_slice

    def apply_step(self, expected_spec_version: int | None = None) -> GradientStepResult:
        """Finalize accumulated gradients, clip L2 norm globally, and update model weights."""
        if expected_spec_version is not None and expected_spec_version != self._model.spec_version:
            raise StaleSpecVersionError(f"step expected spec {expected_spec_version} != active {self._model.spec_version}")

        eff_weight, eff_count = self._pending_weight.value, self._pending_count
        lr = effective_pass_lr(self._config, self._model.step_count)
        if eff_count <= 0 or eff_weight <= 0.0:
            return GradientStepResult(
                self._model.spec_version, self._model.step_count, 0, 0.0, 0.0, 0.0, 0.0,
                False, lr, (0.0, 0.0, 0.0, 0.0), 0.0, self._model,
            )

        l2 = self._config.l2_penalty
        avg_gw = tuple((self._pending_grad_w[i].value / eff_weight) + l2 * self._model.weights[i] for i in range(FEATURE_COUNT))
        avg_gb = self._pending_grad_b.value / eff_weight
        mean_loss = self._pending_sq_err.value / eff_weight
        clipped_gw, clipped_gb, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(
            (avg_gw[0], avg_gw[1], avg_gw[2], avg_gw[3]), avg_gb, self._config.max_grad_norm
        )
        new_weights = (
            self._model.weights[0] - lr * clipped_gw[0], self._model.weights[1] - lr * clipped_gw[1],
            self._model.weights[2] - lr * clipped_gw[2], self._model.weights[3] - lr * clipped_gw[3],
        )
        updated = InductorModelState(self._model.spec_version, self._model.step_count + 1, new_weights, self._model.bias_mm - lr * clipped_gb)
        self._model = updated
        self.reset_buffer()
        return GradientStepResult(
            updated.spec_version, updated.step_count, eff_count, eff_weight, mean_loss,
            raw_norm, clipped_norm, was_clipped, lr, clipped_gw, clipped_gb, updated,
        )

    def pending_summary(self) -> Dict[str, object]:
        return {
            "spec_version": self._model.spec_version,
            "pending_samples": self._pending_count,
            "pending_weight": round(self._pending_weight.value, 12),
        }
