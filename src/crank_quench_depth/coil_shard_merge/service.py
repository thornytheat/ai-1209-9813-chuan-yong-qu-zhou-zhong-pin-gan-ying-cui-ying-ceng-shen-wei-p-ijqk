"""Compensated pair arithmetic and sorted coil-zone canonical shard reducer."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from crank_quench_depth.case_depth_norm.contracts import NormalizedJournalSample
from crank_quench_depth.coil_shard_merge.contracts import (
    CoilShardDigest,
    CoilZoneBucket,
    CompensatedPair,
    MergedShardState,
    ShardFenceError,
    ShardFragment,
)
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord


def two_sum(a: float, b: float) -> Tuple[float, float]:
    """Error-free floating-point sum returning (rounded_sum, exact_residual)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def pair_from_float(value: float) -> CompensatedPair:
    """Lift a finite scalar into a compensated pair."""
    if not math.isfinite(value):
        raise ValueError(f"non-finite scalar in compensated reduction: {value!r}")
    return CompensatedPair(hi=float(value), lo=0.0)


def pair_add(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Double-double addition retaining ~106 bits of precision across arbitrary orderings."""
    s_hi, s_err = two_sum(left.hi, right.hi)
    t_hi, t_err = two_sum(left.lo, right.lo)
    v_hi, v_lo = two_sum(s_hi, s_err + t_hi)
    final_hi, final_lo = two_sum(v_hi, v_lo + t_err)
    return CompensatedPair(hi=final_hi, lo=final_lo)


def pair_sub(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Exact compensated subtraction used for late-shard retraction cancellation."""
    return pair_add(left, CompensatedPair(hi=-right.hi, lo=-right.lo))


def _merge_buckets(left: CoilZoneBucket, right: CoilZoneBucket) -> CoilZoneBucket:
    if left.coil_zone != right.coil_zone:
        raise ValueError(f"zone mismatch: {left.coil_zone} vs {right.coil_zone}")
    return CoilZoneBucket(
        coil_zone=left.coil_zone,
        active_count=left.active_count + right.active_count,
        weight_sum=pair_add(left.weight_sum, right.weight_sum),
        weighted_depth_sum=pair_add(left.weighted_depth_sum, right.weighted_depth_sum),
        weighted_pyro_sum=pair_add(left.weighted_pyro_sum, right.weighted_pyro_sum),
        weighted_grad_sum=pair_add(left.weighted_grad_sum, right.weighted_grad_sum),
    )


def _subtract_buckets(base: CoilZoneBucket, retract: CoilZoneBucket) -> CoilZoneBucket:
    if base.coil_zone != retract.coil_zone:
        raise ValueError(f"zone mismatch: {base.coil_zone} vs {retract.coil_zone}")
    remaining = max(0, base.active_count - retract.active_count)
    if remaining == 0:
        return CoilZoneBucket(coil_zone=base.coil_zone)
    return CoilZoneBucket(
        coil_zone=base.coil_zone,
        active_count=remaining,
        weight_sum=pair_sub(base.weight_sum, retract.weight_sum),
        weighted_depth_sum=pair_sub(base.weighted_depth_sum, retract.weighted_depth_sum),
        weighted_pyro_sum=pair_sub(base.weighted_pyro_sum, retract.weighted_pyro_sum),
        weighted_grad_sum=pair_sub(base.weighted_grad_sum, retract.weighted_grad_sum),
    )


def _build_digest(
    spec_version: int,
    zones: Mapping[str, CoilZoneBucket],
) -> Tuple[int, CompensatedPair, CompensatedPair, CompensatedPair, CoilShardDigest]:
    total_active = 0
    total_w, total_depth, total_pyro = CompensatedPair(), CompensatedPair(), CompensatedPair()
    zone_means: Dict[str, float] = {}
    for zone_name in sorted(zones.keys()):
        bucket = zones[zone_name]
        if bucket.active_count <= 0 or bucket.weight_sum.value <= 0.0:
            continue
        total_active += bucket.active_count
        total_w = pair_add(total_w, bucket.weight_sum)
        total_depth = pair_add(total_depth, bucket.weighted_depth_sum)
        total_pyro = pair_add(total_pyro, bucket.weighted_pyro_sum)
        zone_means[zone_name] = round(bucket.mean_case_depth_mm, 12)

    denom = total_w.value
    global_depth = (total_depth.value / denom) if (total_active > 0 and denom > 0.0) else 0.0
    global_pyro = (total_pyro.value / denom) if (total_active > 0 and denom > 0.0) else 0.0
    # The parity fingerprint covers only numerical content, deliberately excluding the monotonic
    # spec_version fence label so that the same admitted record set reduced under different fence
    # generations (full batch vs split/shard/out-of-order submissions) yields the same parity.
    payload = {
        "total_active": total_active, "total_weight": round(denom, 12),
        "global_mean_depth_mm": round(global_depth, 12), "global_mean_pyro_c": round(global_pyro, 12),
        "zone_means_mm": zone_means,
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return total_active, total_w, total_depth, total_pyro, CoilShardDigest(
        spec_version, total_active, denom, global_depth, global_pyro, zone_means, sha
    )


class CoilShardMergeService:
    """Canonical sorted coil-zone shard accumulator with exact retraction cancellation."""

    def __init__(self, active_spec_version: int = 1) -> None:
        if active_spec_version < 1:
            raise ValueError("active_spec_version must be >= 1")
        self._active_spec_version = active_spec_version
        self._zones: Dict[str, CoilZoneBucket] = {}
        self._applied_fragments: Dict[str, ShardFragment] = {}

    @property
    def active_spec_version(self) -> int:
        return self._active_spec_version

    def advance_spec_version(self, new_spec_version: int, reset_state: bool = False) -> None:
        """Update fence generation (optionally clearing stale accumulated buckets on rollback)."""
        if new_spec_version < 1:
            raise ValueError("new_spec_version must be >= 1")
        self._active_spec_version = new_spec_version
        if reset_state:
            self._zones.clear()
            self._applied_fragments.clear()

    def adopt_state(
        self,
        new_spec_version: int,
        zones: Mapping[str, CoilZoneBucket],
        applied_fragments: Mapping[str, "ShardFragment"],
    ) -> None:
        """Adopt precomputed canonical buckets under a new fence version without recomputing them.

        Used on the commit path where a throwaway reducer already produced the exact canonical
        zone state, avoiding a second O(N) reduction when syncing the live merger's fence version.
        """
        if new_spec_version < 1:
            raise ValueError("new_spec_version must be >= 1")
        self._active_spec_version = new_spec_version
        self._zones = dict(zones)
        self._applied_fragments = dict(applied_fragments)

    def _build_fragment_items(
        self,
        fragment_id: str,
        items: Sequence[Tuple[str, str, float, float, float, float]],
        ver: int,
        weight_overrides: Mapping[str, float] | None,
    ) -> ShardFragment:
        buckets: Dict[str, CoilZoneBucket] = {}
        rec_ids: List[str] = []
        for rec_id, zone, raw_w, depth, pyro, grad in items:
            eff_w = weight_overrides.get(rec_id, raw_w) if weight_overrides else raw_w
            if eff_w <= 0.0:
                continue
            current = buckets.get(zone, CoilZoneBucket(coil_zone=zone))
            delta = CoilZoneBucket(
                zone, 1, pair_from_float(eff_w), pair_from_float(eff_w * depth),
                pair_from_float(eff_w * pyro), pair_from_float(eff_w * grad),
            )
            buckets[zone] = _merge_buckets(current, delta)
            rec_ids.append(rec_id)
        return ShardFragment(fragment_id, ver, dict(sorted(buckets.items())), tuple(rec_ids))

    def build_fragment_from_records(
        self,
        fragment_id: str,
        records: Sequence[JournalScanRecord],
        spec_version: int | None = None,
        weight_overrides: Mapping[str, float] | None = None,
    ) -> ShardFragment:
        """Reduce active raw scan records into an immutable sorted-zone shard fragment."""
        ver = self._active_spec_version if spec_version is None else spec_version
        ordered = sorted(
            (r for r in records if r.slot_mode == "active"),
            key=lambda r: (r.coil_zone, r.throw_id, r.journal_kind, r.pass_index, r.scan_ts_ms, r.record_id),
        )
        items = [(r.record_id, r.coil_zone, r.sample_weight, r.target_depth_mm, r.pyro_temp_c, r.thermal_grad_c_mm) for r in ordered]
        return self._build_fragment_items(fragment_id, items, ver, weight_overrides)

    def build_fragment_from_samples(
        self,
        fragment_id: str,
        samples: Sequence[NormalizedJournalSample],
        spec_version: int | None = None,
        weight_overrides: Mapping[str, float] | None = None,
    ) -> ShardFragment:
        """Reduce normalized journal samples into an immutable sorted-zone shard fragment."""
        ver = self._active_spec_version if spec_version is None else spec_version
        ordered = sorted(
            samples,
            key=lambda s: (s.coil_zone, s.throw_id, s.journal_kind, s.pass_index, s.scan_ts_ms, s.record_id),
        )
        items = [(s.record_id, s.coil_zone, s.sample_weight, s.target_depth_mm, s.raw_pyro_temp_c, s.raw_thermal_grad) for s in ordered]
        return self._build_fragment_items(fragment_id, items, ver, weight_overrides)

    def merge_fragment(self, fragment: ShardFragment) -> MergedShardState:
        """Fold a shard fragment into the canonical coil-zone state with spec-version fencing."""
        if fragment.spec_version != self._active_spec_version:
            raise ShardFenceError(
                f"stale shard fragment '{fragment.fragment_id}' version {fragment.spec_version} != active {self._active_spec_version}"
            )
        if fragment.fragment_id in self._applied_fragments:
            return self.snapshot()
        for zone_name in sorted(fragment.zones.keys()):
            existing = self._zones.get(zone_name, CoilZoneBucket(coil_zone=zone_name))
            self._zones[zone_name] = _merge_buckets(existing, fragment.zones[zone_name])
        self._applied_fragments[fragment.fragment_id] = fragment
        return self.snapshot()

    def merge_many(self, fragments: Iterable[ShardFragment]) -> MergedShardState:
        """Deterministically merge an iterable of shard fragments ordered by fragment_id."""
        for frag in sorted(fragments, key=lambda f: f.fragment_id):
            self.merge_fragment(frag)
        return self.snapshot()

    def retract_fragment(self, fragment_id: str) -> MergedShardState:
        """Cancel a previously merged shard fragment using exact compensated subtraction."""
        frag = self._applied_fragments.pop(fragment_id, None)
        if frag is None:
            return self.snapshot()
        for zone_name in sorted(frag.zones.keys()):
            if zone_name not in self._zones:
                continue
            updated = _subtract_buckets(self._zones[zone_name], frag.zones[zone_name])
            if updated.active_count <= 0:
                self._zones.pop(zone_name, None)
            else:
                self._zones[zone_name] = updated
        return self.snapshot()

    def snapshot(self) -> MergedShardState:
        """Return immutable canonical merged shard state and SHA-256 parity digest."""
        sorted_zones = dict(sorted(self._zones.items()))
        total_active, total_w, total_depth, total_pyro, digest = _build_digest(self._active_spec_version, sorted_zones)
        return MergedShardState(self._active_spec_version, sorted_zones, total_active, total_w, total_depth, total_pyro, digest)
