"""Invariance parity suite, fault replay, and tracemalloc linear-memory probe service."""

from __future__ import annotations

import gc
import hashlib
import random
import time
import tracemalloc
from typing import Dict, List, Sequence, Tuple

from crank_quench_depth.case_depth_norm.contracts import NormConfig, ThrowStatsSnapshot
from crank_quench_depth.case_depth_norm.service import CaseDepthNormalizerService
from crank_quench_depth.coil_shard_merge.contracts import ShardFenceError
from crank_quench_depth.coil_shard_merge.service import CoilShardMergeService
from crank_quench_depth.crack_risk_gate.contracts import CrackGateConfig, GateSpecVersionError
from crank_quench_depth.crack_risk_gate.service import CrackRiskGateService
from crank_quench_depth.hardness_verifier.contracts import (
    FaultReplayReport,
    MemoryProbePoint,
    MemoryScalingReport,
    ParitySuiteReport,
    TopologyRunSummary,
)
from crank_quench_depth.inductor_grad_acc.contracts import (
    AccumulatorConfig,
    InductorModelState,
    StaleSpecVersionError,
)
from crank_quench_depth.inductor_grad_acc.service import InductorGradAccumulatorService
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord, ScanWindowPolicy
from crank_quench_depth.journal_scan_in.service import JournalScanIntakeService
from crank_quench_depth.quench_wal_store.contracts import OptimisticLockError
from crank_quench_depth.quench_wal_store.service import QuenchWalStoreService


def generate_synthetic_crank_scans(
    count: int = 36,
    crankshaft_id: str = "MAN-6S70MC-01",
    cycle_cutoff_ms: int = 1_700_000_500_000,
    seed: int = 9813,
    spec_version: int = 1,
) -> Tuple[JournalScanRecord, ...]:
    """Generate deterministic marine crankshaft journal induction scan telemetry."""
    rng = random.Random(seed)
    zones = ("Z1-MAIN-FORE", "Z2-PIN-PORT", "Z3-MAIN-MID", "Z4-PIN-STBD")
    records: List[JournalScanRecord] = []
    for idx in range(count):
        pyro = 918.0 + rng.uniform(-22.0, 26.0)
        bar = 4.65 + rng.uniform(-0.40, 0.45)
        grad = 75.0 + rng.uniform(-18.0, 28.0)
        depth = 6.15 + 0.012 * (pyro - 915.0) - 0.14 * (bar - 4.6) + 0.004 * grad + rng.uniform(-0.08, 0.08)
        records.append(
            JournalScanRecord(
                record_id=f"{crankshaft_id}-R{idx:04d}", crankshaft_id=crankshaft_id,
                throw_id=(idx % 6) + 1, journal_kind="main" if idx % 2 == 0 else "pin",
                coil_zone=zones[idx % len(zones)], pass_index=(idx // len(zones)) + 1,
                scan_ts_ms=cycle_cutoff_ms - (count - idx) * 250,
                inductor_khz=round(3.05 + rng.uniform(-0.18, 0.22), 6),
                spray_bar=round(bar, 6), pyro_temp_c=round(pyro, 6),
                thermal_grad_c_mm=round(grad, 6), target_depth_mm=round(depth, 6),
                sample_weight=round(rng.uniform(0.65, 1.55), 4), slot_mode="active", spec_version=spec_version,
            )
        )
    return tuple(records)


def _inject_inactive_and_future_noise(
    records: Sequence[JournalScanRecord],
    cycle_cutoff_ms: int,
) -> Tuple[JournalScanRecord, ...]:
    mixed: List[JournalScanRecord] = []
    noise_modes = ("air_cool", "padding", "disabled")
    for idx, rec in enumerate(records):
        mixed.append(rec)
        if idx % 3 == 0:
            mode = noise_modes[idx % len(noise_modes)]
            mixed.append(
                JournalScanRecord(
                    f"NOISE-{mode}-{idx:04d}", rec.crankshaft_id, rec.throw_id, rec.journal_kind,
                    rec.coil_zone, rec.pass_index, rec.scan_ts_ms, 14.5, 28.0, 1390.0, 980.0, 19.9,
                    50.0, mode, rec.spec_version,
                )
            )
        if idx % 5 == 0:
            mixed.append(
                JournalScanRecord(
                    f"FUTURE-{idx:04d}", rec.crankshaft_id, rec.throw_id, rec.journal_kind,
                    rec.coil_zone, rec.pass_index + 1, cycle_cutoff_ms + 5000 + idx, 11.0, 2.0,
                    1250.0, 500.0, 15.0, 20.0, "active", rec.spec_version,
                )
            )
    return tuple(mixed)


class HardnessVerifierService:
    """Runs invariance parity checks, fault-replay audits, and linear-memory probes."""

    def __init__(
        self,
        norm_config: NormConfig | None = None,
        acc_config: AccumulatorConfig | None = None,
        gate_config: CrackGateConfig | None = None,
    ) -> None:
        self._norm_cfg = norm_config or NormConfig()
        self._acc_cfg = acc_config or AccumulatorConfig()
        self._gate_cfg = gate_config or CrackGateConfig()

    def _run_partitioned_topology(
        self,
        topology_name: str,
        partitions: Sequence[Sequence[JournalScanRecord]],
        cycle_cutoff_ms: int,
        spec_version: int = 1,
    ) -> TopologyRunSummary:
        intake = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=cycle_cutoff_ms))
        normalizer = CaseDepthNormalizerService(self._norm_cfg)
        merger = CoilShardMergeService(active_spec_version=spec_version)
        gate = CrackRiskGateService(self._gate_cfg, active_spec_version=spec_version)
        acc = InductorGradAccumulatorService(self._acc_cfg, InductorModelState(spec_version=spec_version))

        active_parts: List[Tuple[JournalScanRecord, ...]] = []
        local_snaps: List[ThrowStatsSnapshot] = []
        for part in partitions:
            batch = intake.ingest(part)
            active_parts.append(batch.active_records)
            local_snaps.append(normalizer.fit_snapshot(batch.active_records))

        global_stats = normalizer.merge_snapshots(local_snaps)
        all_active = sorted(
            (rec for part in active_parts for rec in part),
            key=lambda r: (r.crankshaft_id, r.throw_id, r.journal_kind, r.coil_zone, r.pass_index, r.scan_ts_ms, r.record_id),
        )
        full_bundle = normalizer.transform(all_active, stats=global_stats)
        sample_by_id = {smp.record_id: smp for smp in full_bundle.samples}
        gate_out = gate.evaluate(full_bundle.samples, batch_spec_version=spec_version)

        for p_idx, part in enumerate(active_parts):
            part_samples = [sample_by_id[r.record_id] for r in part if r.record_id in sample_by_id]
            frag = merger.build_fragment_from_samples(f"{topology_name}-P{p_idx:04d}", part_samples, spec_version, gate_out.weight_overrides)
            merger.merge_fragment(frag)
            acc.accumulate_samples(part_samples, spec_version=spec_version, weight_overrides=gate_out.weight_overrides)

        merged = merger.snapshot()
        step_res = acc.apply_step(expected_spec_version=spec_version)
        return TopologyRunSummary(
            topology=topology_name, active_count=merged.total_active, total_weight=merged.total_weight.value,
            global_mean_depth_mm=merged.digest.global_mean_depth_mm,
            mean_pyro_c=global_stats.channels["pyro_temp_c"].mean,
            pyro_variance=global_stats.channels["pyro_temp_c"].variance,
            updated_weights=step_res.updated_model.weights, updated_bias_mm=step_res.updated_model.bias_mm,
            parity_sha256=merged.digest.parity_sha256,
        )

    def _compute_drift(self, base: TopologyRunSummary, cand: TopologyRunSummary) -> float:
        diffs = [
            abs(base.total_weight - cand.total_weight), abs(base.global_mean_depth_mm - cand.global_mean_depth_mm),
            abs(base.mean_pyro_c - cand.mean_pyro_c), abs(base.pyro_variance - cand.pyro_variance),
            abs(base.updated_bias_mm - cand.updated_bias_mm),
            *(abs(bw - cw) for bw, cw in zip(base.updated_weights, cand.updated_weights)),
        ]
        return max(diffs)

    def verify_topology_parity(
        self,
        records: Sequence[JournalScanRecord],
        cycle_cutoff_ms: int,
        tolerance: float = 1e-12,
        seed: int = 42,
    ) -> ParitySuiteReport:
        """Verify invariance across full, single-item, micro-batch, shuffled, sharded, and padded runs."""
        rec_list = list(records)
        spec_ver = rec_list[0].spec_version if rec_list else 1
        base = self._run_partitioned_topology("full_batch", [rec_list], cycle_cutoff_ms, spec_ver)
        single = self._run_partitioned_topology("single_item", [[r] for r in rec_list], cycle_cutoff_ms, spec_ver)

        micro_parts: List[List[JournalScanRecord]] = []
        cursor, sizes, s_idx = 0, (2, 3, 5), 0
        while cursor < len(rec_list):
            step = sizes[s_idx % len(sizes)]
            micro_parts.append(rec_list[cursor : cursor + step])
            cursor += step
            s_idx += 1
        micro = self._run_partitioned_topology("micro_batch", micro_parts, cycle_cutoff_ms, spec_ver)

        shuffled_list = list(rec_list)
        random.Random(seed).shuffle(shuffled_list)
        shuffled = self._run_partitioned_topology(
            "shuffled", [shuffled_list[i : i + 4] for i in range(0, len(shuffled_list), 4)], cycle_cutoff_ms, spec_ver
        )

        by_zone: Dict[str, List[JournalScanRecord]] = {}
        for r in rec_list:
            by_zone.setdefault(r.coil_zone, []).append(r)
        sharded = self._run_partitioned_topology(
            "multi_coil_sharded", [by_zone[z] for z in sorted(by_zone.keys(), reverse=True)], cycle_cutoff_ms, spec_ver
        )

        noisy = _inject_inactive_and_future_noise(rec_list, cycle_cutoff_ms)
        padded = self._run_partitioned_topology(
            "padded_with_noise", [list(noisy[i : i + 5]) for i in range(0, len(noisy), 5)], cycle_cutoff_ms, spec_ver
        )

        annotated: List[TopologyRunSummary] = []
        max_drift = 0.0
        all_sha_match = True
        for run in (base, single, micro, shuffled, sharded, padded):
            drift = self._compute_drift(base, run)
            max_drift = max(max_drift, drift)
            all_sha_match = all_sha_match and (run.parity_sha256 == base.parity_sha256)
            annotated.append(
                TopologyRunSummary(
                    run.topology, run.active_count, run.total_weight, run.global_mean_depth_mm,
                    run.mean_pyro_c, run.pyro_variance, run.updated_weights, run.updated_bias_mm,
                    run.parity_sha256, drift,
                )
            )
        return ParitySuiteReport(max_drift <= tolerance and all_sha_match, tolerance, max_drift, base.parity_sha256, tuple(annotated))

    def run_fault_replay(self) -> FaultReplayReport:
        """Replay late-shard retraction cancellation and rollback version-fencing isolation."""
        cutoff = 1_700_000_500_000
        lot_a = generate_synthetic_crank_scans(12, "CRANK-FAULT-A", cutoff, seed=101)
        lot_b = generate_synthetic_crank_scans(8, "CRANK-FAULT-B", cutoff, seed=202)

        ref_merger = CoilShardMergeService(active_spec_version=1)
        ref_state = ref_merger.merge_fragment(ref_merger.build_fragment_from_records("frag-a", lot_a, spec_version=1))

        live_merger = CoilShardMergeService(active_spec_version=1)
        frag_a = live_merger.build_fragment_from_records("frag-a", lot_a, spec_version=1)
        live_merger.merge_fragment(frag_a)
        live_merger.merge_fragment(live_merger.build_fragment_from_records("frag-b", lot_b, spec_version=1))
        retracted_state = live_merger.retract_fragment("frag-b")
        retraction_drift = abs(retracted_state.digest.global_mean_depth_mm - ref_state.digest.global_mean_depth_mm)
        retraction_match = retracted_state.digest.parity_sha256 == ref_state.digest.parity_sha256

        store = QuenchWalStoreService(":memory:")
        try:
            receipt = store.commit_batch(
                "fault-batch-1", hashlib.sha256(b"fault-lot-a").hexdigest(), 1, "CRANK-FAULT-A",
                len(lot_a), InductorModelState(1, 1), ref_state.digest, {"batch": "fault-batch-1"},
            )
            wal_lock_rejected = False
            try:
                store.commit_batch(
                    "fault-batch-stale", hashlib.sha256(b"stale").hexdigest(), 1, "CRANK-FAULT-B",
                    len(lot_b), InductorModelState(1), ref_state.digest, {"batch": "stale"},
                )
            except OptimisticLockError:
                wal_lock_rejected = True

            rb = store.rollback_to_version(target_version=1, expected_spec_version=receipt.spec_version)
            new_ver = rb.new_spec_version
            live_merger.advance_spec_version(new_ver, reset_state=True)
            acc = InductorGradAccumulatorService(self._acc_cfg, InductorModelState(spec_version=1))
            acc.sync_spec_version(new_ver, restored_model=rb.checkpoint.model_state if rb.checkpoint else None)
            gate = CrackRiskGateService(self._gate_cfg, active_spec_version=1)
            gate.sync_spec_version(new_ver)

            stale_shard = self._raises(ShardFenceError, lambda: live_merger.merge_fragment(frag_a))
            stale_bundle = CaseDepthNormalizerService(self._norm_cfg).transform(lot_a)
            stale_grad = self._raises(StaleSpecVersionError, lambda: acc.accumulate_samples(stale_bundle.samples, spec_version=1))
            stale_gate = self._raises(GateSpecVersionError, lambda: gate.evaluate(stale_bundle.samples, batch_spec_version=1))
        finally:
            store.close()

        passed = (
            retraction_drift <= 1e-12 and retraction_match and stale_shard
            and stale_grad and stale_gate and wal_lock_rejected and new_ver == 3
        )
        return FaultReplayReport(passed, retraction_drift, retraction_match, stale_shard, stale_grad, stale_gate, wal_lock_rejected, new_ver)

    def _raises(self, exc_type: type[BaseException], fn: object) -> bool:
        try:
            fn()  # type: ignore[operator]
        except exc_type:
            return True
        return False

    def probe_linear_memory(
        self,
        sizes: Sequence[int] = (80, 240, 720),
        allowed_growth_ratio: float = 2.5,
    ) -> MemoryScalingReport:
        """Verify O(N) bounded memory usage via tracemalloc across increasing batch sizes."""
        points: List[MemoryProbePoint] = []
        cutoff = 1_700_000_500_000
        gc.collect()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            for n in sizes:
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                recs = generate_synthetic_crank_scans(count=n, cycle_cutoff_ms=cutoff, seed=n + 7)
                batch = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=cutoff)).ingest(recs)
                bundle = CaseDepthNormalizerService(self._norm_cfg).transform(batch.active_records)
                outcome = CrackRiskGateService(self._gate_cfg, 1).evaluate(bundle.samples, batch_spec_version=1)
                merger = CoilShardMergeService(1)
                merger.merge_fragment(merger.build_fragment_from_samples(f"mem-{n}", bundle.samples, 1, outcome.weight_overrides))
                acc = InductorGradAccumulatorService(self._acc_cfg)
                acc.accumulate_samples(bundle.samples, 1, outcome.weight_overrides)
                acc.apply_step(expected_spec_version=1)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _, peak = tracemalloc.get_traced_memory()
                points.append(MemoryProbePoint(n, peak, peak / max(1, n), elapsed_ms))
        finally:
            if not was_tracing:
                tracemalloc.stop()

        max_ratio = (
            max(p.bytes_per_record / max(1.0, points[0].bytes_per_record) for p in points[1:])
            if len(points) >= 2
            else 1.0
        )
        return MemoryScalingReport(max_ratio <= allowed_growth_ratio, max_ratio, allowed_growth_ratio, tuple(points))
