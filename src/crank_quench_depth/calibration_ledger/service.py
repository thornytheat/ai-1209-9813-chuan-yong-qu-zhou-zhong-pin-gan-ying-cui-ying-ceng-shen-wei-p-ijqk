"""Global calibration registry: order-independent weighted moments and thermal partition.

The registry stores, per process channel, the three sufficient statistics needed for a
weighted mean/variance (weight sum, weighted value sum, weighted squared-value sum) using
Kahan compensated pairs. Compensated addition is associative and commutative up to floating
point round-off, and supports exact cancellation via negated pairs, so:

* full-batch, micro-batch, per-coil shard, single-item, and out-of-order submissions all
  converge to the identical calibration baseline;
* retracting a batch or applying a late hold removes exactly that record's contribution;
* the thermal softmax partition is kept as a shift-invariant log-sum-exp accumulator so
  extreme gradients never overflow or underflow.

Only admitted (active, non-quarantined) records are ever folded in, therefore overheated
journals cannot bias the standardized features of good journals.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple

from crank_quench_depth.calibration_ledger.contracts import (
    CALIBRATION_CHANNELS,
    CalibratedFeatures,
    CalibrationConfig,
    CalibrationState,
    WeightedMoment,
)
from crank_quench_depth.coil_shard_merge.service import CompensatedPair, pair_add, pair_from_float, pair_sub
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord


def _channel_value(record: JournalScanRecord, channel: str) -> float:
    if channel == "inductor_khz":
        return record.inductor_khz
    if channel == "spray_bar":
        return record.spray_bar
    if channel == "pyro_temp_c":
        return record.pyro_temp_c
    raise ValueError(f"unsupported calibration channel '{channel}'")


class _ChannelAccumulator:
    """Compensated sufficient statistics for the weighted mean/variance of one channel."""

    __slots__ = ("channel", "count", "_w", "_wx", "_wxx")

    def __init__(self, channel: str) -> None:
        self.channel = channel
        self.count = 0
        self._w = CompensatedPair()
        self._wx = CompensatedPair()
        self._wxx = CompensatedPair()

    def add_record(self, value: float, weight: float, sign: float = 1.0) -> None:
        self.count += 1 if sign > 0.0 else -1
        sw = pair_from_float(sign * weight)
        self._w = pair_add(self._w, sw)
        self._wx = pair_add(self._wx, pair_from_float(sign * weight * value))
        self._wxx = pair_add(self._wxx, pair_from_float(sign * weight * value * value))

    def merge(self, other: "_ChannelAccumulator") -> None:
        self.count += other.count
        self._w = pair_add(self._w, other._w)
        self._wx = pair_add(self._wx, other._wx)
        self._wxx = pair_add(self._wxx, other._wxx)

    def subtract(self, other: "_ChannelAccumulator") -> None:
        self.count -= other.count
        self._w = pair_sub(self._w, other._w)
        self._wx = pair_sub(self._wx, other._wx)
        self._wxx = pair_sub(self._wxx, other._wxx)

    def snapshot(self) -> WeightedMoment:
        w_sum = self._w.value
        if self.count <= 0 or w_sum <= 0.0:
            return WeightedMoment(channel=self.channel)
        mean = self._wx.value / w_sum
        # E[x^2] - E[x]^2, clamped against tiny negative round-off.
        variance = self._wxx.value / w_sum - mean * mean
        if variance < 0.0:
            variance = 0.0
        return WeightedMoment(
            channel=self.channel, count=self.count, weight_sum=w_sum,
            weighted_mean=mean, weighted_m2=variance * w_sum,
        )


class CalibrationRegistry:
    """Mutable global calibration baseline with fold/remove and deterministic standardization."""

    def __init__(self, config: CalibrationConfig | None = None, spec_version: int = 1) -> None:
        self._config = config or CalibrationConfig()
        self._config.validate()
        if spec_version < 1:
            raise ValueError("spec_version must be >= 1")
        self._spec_version = spec_version
        self._channels: Dict[str, _ChannelAccumulator] = {name: _ChannelAccumulator(name) for name in CALIBRATION_CHANNELS}
        self._active_count = 0
        # Shift-invariant log-sum-exp accumulator for thermal softmax weights.
        self._thermal_shift = 0.0
        self._thermal_shifted_lse = CompensatedPair()  # sum(exp(beta*g - shift))
        self._thermal_count = 0

    @property
    def spec_version(self) -> int:
        return self._spec_version

    @property
    def active_count(self) -> int:
        return self._active_count

    def sync_spec_version(self, spec_version: int) -> None:
        if spec_version < 1:
            raise ValueError("spec_version must be >= 1")
        self._spec_version = spec_version

    # ------------------------------------------------------------------ folding
    def _fold_thermal(self, gradient: float) -> None:
        beta = self._config.thermal_scale_beta
        scaled = gradient * beta
        if self._thermal_count == 0:
            self._thermal_shift = scaled
            self._thermal_shifted_lse = pair_from_float(1.0)
            self._thermal_count = 1
            return
        if scaled > self._thermal_shift:
            rebase = math.exp(self._thermal_shift - scaled)
            self._thermal_shifted_lse = pair_add(
                pair_from_float(self._thermal_shifted_lse.value * rebase), pair_from_float(1.0)
            )
            self._thermal_shift = scaled
        else:
            term = 0.0 if (scaled - self._thermal_shift) < -745.0 else math.exp(scaled - self._thermal_shift)
            self._thermal_shifted_lse = pair_add(self._thermal_shifted_lse, pair_from_float(term))
        self._thermal_count += 1

    def fold_records(self, records: Sequence[JournalScanRecord]) -> None:
        """Fold admitted active records into the global baseline (additive)."""
        ordered = sorted(records, key=lambda r: (r.coil_zone, r.throw_id, r.journal_kind, r.pass_index, r.scan_ts_ms, r.record_id))
        for rec in ordered:
            if rec.slot_mode != "active" or rec.sample_weight <= 0.0:
                continue
            w = rec.sample_weight
            self._active_count += 1
            for name in CALIBRATION_CHANNELS:
                self._channels[name].add_record(_channel_value(rec, name), w, sign=1.0)
            self._fold_thermal(rec.thermal_grad_c_mm)

    def rebuild(self, records: Sequence[JournalScanRecord], spec_version: int | None = None) -> CalibrationState:
        """Reset and reconstruct the baseline from a full admitted record set (used after holds/rollback)."""
        self._channels = {name: _ChannelAccumulator(name) for name in CALIBRATION_CHANNELS}
        self._active_count = 0
        self._thermal_shift = 0.0
        self._thermal_shifted_lse = CompensatedPair()
        self._thermal_count = 0
        if spec_version is not None:
            self.sync_spec_version(spec_version)
        ordered = sorted(records, key=lambda r: (r.coil_zone, r.throw_id, r.journal_kind, r.pass_index, r.scan_ts_ms, r.record_id))
        beta = self._config.thermal_scale_beta
        active: list[JournalScanRecord] = []
        for rec in ordered:
            if rec.slot_mode != "active" or rec.sample_weight <= 0.0:
                continue
            active.append(rec)
            w = rec.sample_weight
            self._active_count += 1
            for name in CALIBRATION_CHANNELS:
                self._channels[name].add_record(_channel_value(rec, name), w, sign=1.0)
        if active:
            self._thermal_shift = beta * max(r.thermal_grad_c_mm for r in active)
            total = CompensatedPair()
            for rec in active:
                scaled = beta * rec.thermal_grad_c_mm
                term = 0.0 if (scaled - self._thermal_shift) < -745.0 else math.exp(scaled - self._thermal_shift)
                total = pair_add(total, pair_from_float(term))
            self._thermal_shifted_lse = total
            self._thermal_count = len(active)
        return self.snapshot()

    # --------------------------------------------------------------- snapshots
    def snapshot(self) -> CalibrationState:
        return CalibrationState(
            spec_version=self._spec_version,
            active_count=self._active_count,
            moments={name: self._channels[name].snapshot() for name in CALIBRATION_CHANNELS},
            thermal_log_weight_sum=self._thermal_log_partition(),
            thermal_count=self._thermal_count,
        )

    def _thermal_log_partition(self) -> float:
        if self._thermal_count <= 0:
            return 0.0
        base = self._thermal_shifted_lse.value
        if base <= 0.0 or not math.isfinite(base):
            return self._thermal_shift
        return self._thermal_shift + math.log(base)

    def restore(self, state: CalibrationState) -> None:
        """Load a previously snapshotted baseline (e.g. after a WAL rollback)."""
        self._spec_version = state.spec_version
        self._active_count = state.active_count
        self._thermal_count = state.thermal_count
        self._channels = {}
        for name in CALIBRATION_CHANNELS:
            acc = _ChannelAccumulator(name)
            moment = state.moments.get(name)
            if moment is not None and moment.count > 0 and moment.weight_sum > 0.0:
                acc.count = moment.count
                w = moment.weight_sum
                acc._w = pair_from_float(w)
                acc._wx = pair_from_float(moment.weighted_mean * w)
                acc._wxx = pair_from_float((moment.weighted_m2 / w + moment.weighted_mean ** 2) * w)
            self._channels[name] = acc
        # Rebase thermal partition so standardization can derive per-record weights.
        self._thermal_shift = state.thermal_log_weight_sum
        self._thermal_shifted_lse = pair_from_float(1.0)

    # ------------------------------------------------------------ standardize
    def standardize(self, records: Sequence[JournalScanRecord]) -> Tuple[CalibratedFeatures, ...]:
        """Standardize records against the current global baseline with zero-variance guards."""
        state = self.snapshot()
        beta = self._config.thermal_scale_beta
        log_partition = state.thermal_log_weight_sum
        out: list[CalibratedFeatures] = []
        for rec in sorted(records, key=lambda r: (r.coil_zone, r.throw_id, r.journal_kind, r.pass_index, r.scan_ts_ms, r.record_id)):
            if rec.slot_mode != "active" or rec.sample_weight <= 0.0:
                continue
            z_values = []
            for name in CALIBRATION_CHANNELS:
                moment = state.moments.get(name)
                if moment is None or moment.count == 0 or moment.variance <= self._config.variance_floor:
                    z_values.append(0.0)
                    continue
                z = (_channel_value(rec, name) - moment.mean) / moment.std
                z_values.append(max(-self._config.zscore_clip, min(self._config.zscore_clip, z)))
            scaled = rec.thermal_grad_c_mm * beta
            if state.thermal_count <= 0:
                thermal_weight = 0.0
            else:
                lw = scaled - log_partition
                thermal_weight = 0.0 if lw < -745.0 else math.exp(lw)
            out.append(
                CalibratedFeatures(
                    record_id=rec.record_id, freq_z=z_values[0], spray_z=z_values[1],
                    pyro_z=z_values[2], thermal_weight=thermal_weight,
                )
            )
        return tuple(out)

    def thermal_weight(self, record: JournalScanRecord) -> float:
        state = self.snapshot()
        if state.thermal_count <= 0:
            return 0.0
        lw = record.thermal_grad_c_mm * self._config.thermal_scale_beta - state.thermal_log_weight_sum
        return 0.0 if lw < -745.0 else math.exp(lw)

    def load_state_dict(self, payload: Mapping[str, object]) -> CalibrationState:
        state = CalibrationState.from_dict(dict(payload))
        self.restore(state)
        return state
