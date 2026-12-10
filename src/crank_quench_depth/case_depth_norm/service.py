"""Cancellation-safe shifted moment standardization and thermal weighting service."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Dict, Iterable, List, Sequence, Tuple

from crank_quench_depth.case_depth_norm.contracts import (
    CHANNEL_NAMES,
    ChannelMomentState,
    NormConfig,
    NormalizedJournalSample,
    NormalizedThrowBundle,
    ThrowStatsSnapshot,
)
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord


def _to_dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def merge_channel_moments(
    left: ChannelMomentState,
    right: ChannelMomentState,
    decimal_digits: int = 34,
) -> ChannelMomentState:
    """Associative, commutative parallel merge of two shifted centered moment states."""
    if left.channel != right.channel:
        raise ValueError(f"cannot merge mismatched channels: {left.channel} vs {right.channel}")
    if left.count == 0 or left.weight_sum <= 0:
        return right
    if right.count == 0 or right.weight_sum <= 0:
        return left

    with localcontext() as ctx:
        ctx.prec = decimal_digits
        w_left, w_right = left.weight_sum, right.weight_sum
        w_total = w_left + w_right
        mean_left = left.anchor + (left.shifted_sum / w_left)
        mean_right = right.anchor + (right.shifted_sum / w_right)
        delta = mean_right - mean_left

        new_anchor = left.anchor if left.anchor <= right.anchor else right.anchor
        new_mean = mean_left + delta * (w_right / w_total)
        new_shifted_sum = (new_mean - new_anchor) * w_total
        new_m2 = left.centered_m2 + right.centered_m2 + (delta * delta) * (w_left * w_right) / w_total
        if new_m2 < 0:
            new_m2 = Decimal("0")
        return ChannelMomentState(left.channel, left.count + right.count, w_total, new_anchor, new_shifted_sum, new_m2)


def safe_thermal_weights(thermal_gradients: Sequence[float], beta: float = 0.05) -> Tuple[Tuple[float, ...], float]:
    """Compute overflow/underflow-safe normalized thermal weights using max-shift scaling."""
    if not thermal_gradients:
        return (), 0.0
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    scaled = [float(g) * beta for g in thermal_gradients]
    pivot = max(scaled)
    if not math.isfinite(pivot):
        raise ValueError("thermal gradients must be finite")

    exp_terms = [0.0 if (s - pivot) < -745.0 else math.exp(s - pivot) for s in scaled]
    denom = math.fsum(exp_terms)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(thermal_gradients)
        return tuple(uniform for _ in thermal_gradients), pivot
    return tuple(term / denom for term in exp_terms), pivot + math.log(denom)


class CaseDepthNormalizerService:
    """Computes cancellation-safe shifted moments and standardized journal samples."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._config.validate()

    @property
    def config(self) -> NormConfig:
        return self._config

    def _extract_channel(self, record: JournalScanRecord, channel: str) -> float:
        if channel == "inductor_khz":
            return record.inductor_khz
        if channel == "spray_bar":
            return record.spray_bar
        if channel == "pyro_temp_c":
            return record.pyro_temp_c
        raise ValueError(f"unsupported channel '{channel}'")

    def compute_channel_moments(self, records: Sequence[JournalScanRecord], channel: str) -> ChannelMomentState:
        """Build an offset-shifted centered moment state for one channel."""
        active = [r for r in records if r.slot_mode == "active" and r.sample_weight > 0.0]
        if not active:
            return ChannelMomentState(channel=channel)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_digits
            pairs = [(_to_dec(self._extract_channel(r, channel)), _to_dec(r.sample_weight)) for r in active]
            anchor = min(val for val, _ in pairs)
            w_sum, shifted_sum = Decimal("0"), Decimal("0")
            for val, w in pairs:
                w_sum += w
                shifted_sum += w * (val - anchor)
            mean_shifted = shifted_sum / w_sum
            centered_m2 = Decimal("0")
            for val, w in pairs:
                diff = (val - anchor) - mean_shifted
                centered_m2 += w * diff * diff
            return ChannelMomentState(channel, len(active), w_sum, anchor, shifted_sum, centered_m2)

    def _empty_snapshot(self) -> ThrowStatsSnapshot:
        return ThrowStatsSnapshot(
            active_count=0, total_weight=0.0,
            channels={name: ChannelMomentState(channel=name) for name in CHANNEL_NAMES},
            zero_variance_channels=CHANNEL_NAMES, is_empty=True,
        )

    def fit_snapshot(self, records: Sequence[JournalScanRecord]) -> ThrowStatsSnapshot:
        """Compute exact multi-channel statistics with empty-throw and zero-variance guards."""
        active = [r for r in records if r.slot_mode == "active" and r.sample_weight > 0.0]
        if not active:
            return self._empty_snapshot()

        channel_states: Dict[str, ChannelMomentState] = {}
        zero_var: List[str] = []
        for name in CHANNEL_NAMES:
            state = self.compute_channel_moments(active, name)
            channel_states[name] = state
            if state.variance <= self._config.variance_floor:
                zero_var.append(name)
        total_weight = float(channel_states[CHANNEL_NAMES[0]].weight_sum)
        return ThrowStatsSnapshot(len(active), total_weight, channel_states, tuple(zero_var), is_empty=False)

    def merge_snapshots(self, snapshots: Iterable[ThrowStatsSnapshot]) -> ThrowStatsSnapshot:
        """Merge shard/micro-batch moment snapshots into an exact global snapshot."""
        non_empty = [snap for snap in snapshots if not snap.is_empty and snap.active_count > 0]
        if not non_empty:
            return self._empty_snapshot()

        merged_channels: Dict[str, ChannelMomentState] = {}
        zero_var: List[str] = []
        for name in CHANNEL_NAMES:
            acc = ChannelMomentState(channel=name)
            for snap in non_empty:
                acc = merge_channel_moments(acc, snap.channels[name], self._config.decimal_digits)
            merged_channels[name] = acc
            if acc.variance <= self._config.variance_floor:
                zero_var.append(name)
        first = merged_channels[CHANNEL_NAMES[0]]
        return ThrowStatsSnapshot(first.count, float(first.weight_sum), merged_channels, tuple(zero_var), is_empty=False)

    def _standardize_scalar(self, raw_val: float, state: ChannelMomentState) -> float:
        if state.count == 0 or state.variance <= self._config.variance_floor:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_digits
            std_dec = state.variance_decimal.sqrt()
            if std_dec <= 0:
                return 0.0
            z_val = float((_to_dec(raw_val) - state.mean_decimal) / std_dec)
        return max(-self._config.zscore_clip, min(self._config.zscore_clip, z_val))

    def transform(
        self,
        records: Sequence[JournalScanRecord],
        stats: ThrowStatsSnapshot | None = None,
    ) -> NormalizedThrowBundle:
        """Standardize active scan records against provided or locally fitted moments."""
        active = [r for r in records if r.slot_mode == "active" and r.sample_weight > 0.0]
        resolved_stats = stats if stats is not None else self.fit_snapshot(active)
        if not active or resolved_stats.is_empty:
            return NormalizedThrowBundle(samples=(), stats=resolved_stats, thermal_log_partition=0.0)

        weights, log_part = safe_thermal_weights([r.thermal_grad_c_mm for r in active], self._config.thermal_scale_beta)
        ch = resolved_stats.channels
        normalized = tuple(
            NormalizedJournalSample(
                rec.record_id, rec.crankshaft_id, rec.throw_id, rec.journal_kind, rec.coil_zone,
                rec.pass_index, rec.scan_ts_ms,
                self._standardize_scalar(rec.inductor_khz, ch["inductor_khz"]),
                self._standardize_scalar(rec.spray_bar, ch["spray_bar"]),
                self._standardize_scalar(rec.pyro_temp_c, ch["pyro_temp_c"]),
                t_weight, rec.pyro_temp_c, rec.thermal_grad_c_mm,
                rec.target_depth_mm, rec.sample_weight, rec.spec_version,
            )
            for rec, t_weight in zip(active, weights)
        )
        return NormalizedThrowBundle(samples=normalized, stats=resolved_stats, thermal_log_partition=log_part)
