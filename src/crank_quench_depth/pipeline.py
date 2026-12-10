"""End-to-end orchestration engine coordinating intake, global calibration, gating, merge,
gradient accumulation, late-hold isolation, and the SQLite WAL ledger.

Design invariants enforced here:

1. **Global, hold-aware calibration.** Normalization moments and the thermal softmax partition
   are maintained over the *entire admitted record set* (active, non-quarantined, non-retracted),
   never over a single batch. Overheated journals are removed before moments are fitted, so they
   cannot skew the standardized features of the good journals.
2. **Topology invariance.** Every derived state (calibration, shard digest, model weights, holds)
   is a pure deterministic function of the committed-admitted record set. Submitting one lot as a
   single batch, as micro-batches, per coil zone, or out of order yields identical results.
3. **Late-hold correctness.** A quarantine record arriving after commit invalidates only the
   affected calibration; unrelated journals keep their results, and a new monotonic spec version
   fences all stale downstream state.
4. **Historical rollback.** Calibration, model, shard digest, and the active hold set are all
   checkpointed together, so a rollback restores layer-depth stats and isolation records to the
   same historical state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List, Mapping, Sequence, Tuple

from crank_quench_depth.calibration_ledger.contracts import CalibrationConfig, CalibrationState
from crank_quench_depth.calibration_ledger.service import CalibrationRegistry
from crank_quench_depth.case_depth_norm.contracts import NormalizedJournalSample
from crank_quench_depth.coil_shard_merge.service import CoilShardMergeService
from crank_quench_depth.crack_risk_gate.contracts import (
    CrackGateConfig,
    CrackHoldRecord,
)
from crank_quench_depth.crack_risk_gate.service import CrackRiskGateService, safe_logistic_prob
from crank_quench_depth.inductor_grad_acc.contracts import AccumulatorConfig, InductorModelState
from crank_quench_depth.inductor_grad_acc.service import InductorGradAccumulatorService
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord, ScanWindowPolicy
from crank_quench_depth.journal_scan_in.service import JournalScanIntakeService, parse_scan_records
from crank_quench_depth.quench_wal_store.contracts import LedgerError, OptimisticLockError
from crank_quench_depth.quench_wal_store.service import QuenchWalStoreService


def _canonical_payload_digest(batch_key: str, cycle_cutoff_ms: int, records: Sequence[JournalScanRecord]) -> str:
    payload = {"batch_key": batch_key, "cycle_cutoff_ms": cycle_cutoff_ms, "records": [r.to_dict() for r in records]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _record_sort_key(record: JournalScanRecord):
    return (
        record.crankshaft_id, record.throw_id, record.journal_kind, record.coil_zone,
        record.pass_index, record.scan_ts_ms, record.record_id,
    )


class QuenchAlignmentEngine:
    """Stateful marine crankshaft quench alignment service backed by SQLite WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        norm_config: CalibrationConfig | None = None,
        acc_config: AccumulatorConfig | None = None,
        gate_config: CrackGateConfig | None = None,
    ) -> None:
        self._store = QuenchWalStoreService(db_path=db_path)
        active_cp = self._store.get_active_checkpoint()
        self._calibration_config = norm_config or CalibrationConfig()
        self._calibration_config.validate()
        self._gate = CrackRiskGateService(gate_config or CrackGateConfig(), active_spec_version=active_cp.spec_version)
        self._merger = CoilShardMergeService(active_spec_version=active_cp.spec_version)
        self._accumulator = InductorGradAccumulatorService(acc_config or AccumulatorConfig(), active_cp.model_state)
        self._registry = CalibrationRegistry(self._calibration_config, spec_version=active_cp.spec_version)
        # In-memory canonical cache of committed active records keyed by batch_key, avoiding
        # repeated JSON parsing of the ledger on the hot commit path. Invalidated on any structural
        # change (retract / late hold / rollback) and lazily rebuilt from the WAL.
        self._record_cache: Dict[str, Tuple[JournalScanRecord, ...]] | None = None
        self._rebuild_all_from_ledger()

    def close(self) -> None:
        self._store.close()

    @property
    def active_spec_version(self) -> int:
        return self._store.get_active_checkpoint().spec_version

    @property
    def gate_service(self) -> CrackRiskGateService:
        return self._gate

    @property
    def merger_service(self) -> CoilShardMergeService:
        return self._merger

    @property
    def accumulator_service(self) -> InductorGradAccumulatorService:
        return self._accumulator

    @property
    def calibration_registry(self) -> CalibrationRegistry:
        return self._registry

    @property
    def _normalizer(self):
        """Backward-compatible Decimal normalizer used by diagnostic/legacy call paths."""
        from crank_quench_depth.case_depth_norm.service import CaseDepthNormalizerService

        if getattr(self, "_legacy_normalizer", None) is None:
            self._legacy_normalizer = CaseDepthNormalizerService()
        return self._legacy_normalizer

    @property
    def wal_store(self) -> QuenchWalStoreService:
        return self._store

    # ============================================================== ledger views
    def _active_commits(self) -> List[object]:
        return list(self._store.list_commits(include_retracted=False))

    def _committed_record_cache(self) -> Dict[str, Tuple[JournalScanRecord, ...]]:
        """Return the batch_key -> parsed active records cache, rebuilding it from the WAL on miss."""
        if self._record_cache is None:
            cache: Dict[str, Tuple[JournalScanRecord, ...]] = {}
            for commit in self._active_commits():
                raw_rows = commit.fragment_payload.get("active_records", [])
                if isinstance(raw_rows, list):
                    cache[commit.batch_key] = parse_scan_records(raw_rows)
            self._record_cache = cache
        return self._record_cache

    def _invalidate_record_cache(self) -> None:
        self._record_cache = None

    def _all_active_records(self) -> Tuple[JournalScanRecord, ...]:
        records: List[JournalScanRecord] = []
        for batch_records in self._committed_record_cache().values():
            records.extend(batch_records)
        return tuple(sorted(records, key=_record_sort_key))

    def _held_record_ids(self) -> frozenset[str]:
        return frozenset(self._store.active_hold_record_ids())

    def _admitted_records(self, held: frozenset[str] | None = None) -> Tuple[JournalScanRecord, ...]:
        active_held = self._held_record_ids() if held is None else held
        return tuple(r for r in self._all_active_records() if r.record_id not in active_held)

    # ============================================================== state rebuild
    def _sync_fence_versions(self, new_ver: int, restored_model: InductorModelState | None = None) -> None:
        self._gate.sync_spec_version(new_ver)
        self._merger.advance_spec_version(new_ver, reset_state=True)
        self._accumulator.sync_spec_version(new_ver, restored_model=restored_model, reset_buffer=True)
        self._registry.sync_spec_version(new_ver)

    def _standardize_admitted(
        self, admitted: Sequence[JournalScanRecord], ver: int
    ) -> Tuple[NormalizedJournalSample, ...]:
        features = {f.record_id: f for f in self._registry.standardize(admitted)}
        return tuple(
            NormalizedJournalSample(
                rec.record_id, rec.crankshaft_id, rec.throw_id, rec.journal_kind, rec.coil_zone,
                rec.pass_index, rec.scan_ts_ms, features[rec.record_id].freq_z,
                features[rec.record_id].spray_z, features[rec.record_id].pyro_z,
                features[rec.record_id].thermal_weight, rec.pyro_temp_c, rec.thermal_grad_c_mm,
                rec.target_depth_mm, rec.sample_weight, ver,
            )
            for rec in admitted
        )

    def _global_weight_overrides(
        self, samples: Sequence[NormalizedJournalSample], ver: int, extra_held: frozenset[str] = frozenset()
    ) -> Dict[str, float]:
        """Deterministically derive the effective weight of every admitted record.

        This is a pure function of the current global admitted population, so it yields identical
        results whether the lot arrived as one batch, micro-batches, coil shards, or out of order.
        Held records (hard-quarantined at intake or isolated later) are forced to zero.
        """
        gate_out = self._gate.evaluate(samples, batch_spec_version=ver) if samples else None
        overrides = dict(gate_out.weight_overrides) if gate_out else {}
        for smp in samples:
            overrides.setdefault(smp.record_id, smp.sample_weight)
        for rid in extra_held:
            overrides[rid] = 0.0
        return overrides

    def _rebuild_all_from_ledger(self) -> None:
        """Recompute calibration, gate, shard state, and model purely from committed ledger rows.

        The result depends only on the canonical admitted record set, making this the single
        source of truth shared by commit, retract, late-hold, and rollback paths. This is what
        guarantees batching/order invariance and historical consistency.
        """
        cp = self._store.get_active_checkpoint()
        ver = cp.spec_version
        self._invalidate_record_cache()
        self._sync_fence_versions(ver, restored_model=cp.model_state)
        held = self._held_record_ids()
        admitted = self._admitted_records(held)

        self._registry.rebuild(admitted, spec_version=ver)
        samples = self._standardize_admitted(admitted, ver)
        weight_overrides = self._global_weight_overrides(samples, ver, held)

        for commit in self._active_commits():
            raw_rows = commit.fragment_payload.get("active_records", [])
            if isinstance(raw_rows, list) and raw_rows:
                frag = self._merger.build_fragment_from_records(
                    commit.batch_key, parse_scan_records(raw_rows), ver, weight_overrides,
                )
                self._merger.merge_fragment(frag)

        # One deterministic global optimizer step over the whole admitted population, always
        # starting from the fixed base model. This makes the fitted model a pure function of the
        # admitted record set, so it is identical across every submission topology.
        canonical_model = self._recompute_model(samples, ver, weight_overrides)
        self._accumulator.sync_spec_version(ver, restored_model=canonical_model, reset_buffer=True)

    # ============================================================== derived math
    def _placeholder_sample(self, rec: JournalScanRecord, ver: int) -> NormalizedJournalSample:
        """Normalized sample used for raw-value hard-gate decisions only (z values zeroed)."""
        return NormalizedJournalSample(
            rec.record_id, rec.crankshaft_id, rec.throw_id, rec.journal_kind, rec.coil_zone,
            rec.pass_index, rec.scan_ts_ms, 0.0, 0.0, 0.0, 0.0,
            rec.pyro_temp_c, rec.thermal_grad_c_mm, rec.target_depth_mm, rec.sample_weight, ver,
        )

    def _detect_hard_holds(self, records: Sequence[JournalScanRecord], ver: int) -> Tuple[CrackHoldRecord, ...]:
        """Hard physical-limit quarantine; independent of any cross-record statistics."""
        holds: List[CrackHoldRecord] = []
        for rec in sorted(records, key=_record_sort_key):
            smp = self._placeholder_sample(rec, ver)
            reason = self._gate.hard_quarantine_reasons(smp)
            if reason:
                score = self._gate.compute_stress_score(smp)
                holds.append(
                    CrackHoldRecord(
                        rec.record_id, rec.crankshaft_id, rec.throw_id, rec.coil_zone, ver,
                        rec.pyro_temp_c, rec.thermal_grad_c_mm, score, safe_logistic_prob(score), reason,
                    )
                )
        return tuple(holds)

    def _build_merged_state(self, commits: Sequence[object], ver: int, weight_overrides: Mapping[str, float]):
        merger = CoilShardMergeService(active_spec_version=ver)
        cache = self._committed_record_cache()
        for commit in commits:
            batch_records = cache.get(commit.batch_key)
            if batch_records is None:
                raw_rows = commit.fragment_payload.get("active_records", [])
                batch_records = parse_scan_records(raw_rows) if isinstance(raw_rows, list) else ()
            if batch_records:
                frag = merger.build_fragment_from_records(commit.batch_key, batch_records, ver, weight_overrides)
                merger.merge_fragment(frag)
        return merger.snapshot()

    def _staged_commits(self, batch_key: str, incoming: Sequence[JournalScanRecord]):
        """Commit-like view including the not-yet-persisted incoming batch for staged reduction."""
        return list(self._active_commits()) + [
            SimpleNamespace(
                batch_key=batch_key,
                fragment_payload={"active_records": [r.to_dict() for r in incoming]},
            )
        ]

    def _recompute_model(
        self, samples: Sequence[NormalizedJournalSample], ver: int, weight_overrides: Mapping[str, float]
    ) -> InductorModelState:
        """Deterministically retrain from a clean initial model over the full admitted set."""
        acc = InductorGradAccumulatorService(self._accumulator.config, InductorModelState(spec_version=ver))
        if samples:
            acc.accumulate_samples(samples, ver, weight_overrides)
            acc.apply_step(expected_spec_version=ver)
        return acc.model_state

    @staticmethod
    def _retag_records(records: Sequence[JournalScanRecord], ver: int) -> Tuple[JournalScanRecord, ...]:
        return tuple(replace(rec, spec_version=ver) for rec in records)

    @staticmethod
    def _calibration_summary(state: CalibrationState) -> Dict[str, object]:
        return {
            "active_count": state.active_count,
            "is_empty": state.is_empty(),
            "thermal_log_partition": round(state.thermal_log_weight_sum, 12),
            "channels": {
                name: {
                    "mean": round(moment.mean, 12),
                    "variance": round(moment.variance, 12),
                    "std": round(moment.std, 12),
                }
                for name, moment in sorted(state.moments.items())
            },
        }

    # ============================================================== commit
    def commit_raw_batch(
        self,
        batch_key: str,
        raw_records: Sequence[Mapping[str, object]],
        cycle_cutoff_ms: int,
        expected_spec_version: int | None = None,
        micro_batch_size: int | None = None,
        note: str = "",
    ) -> Dict[str, object]:
        return self.commit_batch(
            batch_key, parse_scan_records(raw_records), cycle_cutoff_ms,
            expected_spec_version, micro_batch_size, note,
        )

    def commit_batch(
        self,
        batch_key: str,
        records: Sequence[JournalScanRecord],
        cycle_cutoff_ms: int,
        expected_spec_version: int | None = None,
        micro_batch_size: int | None = None,
        note: str = "",
    ) -> Dict[str, object]:
        """Causal intake -> global calibration -> gating -> shard merge -> model step -> WAL commit."""
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        payload_digest = _canonical_payload_digest(batch_key, cycle_cutoff_ms, records)

        for existing in self._store.list_commits(include_retracted=True):
            if existing.batch_key == batch_key:
                receipt = self._store.commit_batch(
                    batch_key, payload_digest, expected_ver, existing.crankshaft_id,
                    existing.active_count, current_cp.model_state, current_cp.shard_digest,
                    existing.fragment_payload, calibration=current_cp.calibration,
                )
                return {
                    "batch_key": receipt.batch_key, "spec_version": receipt.spec_version,
                    "idempotent_replay": receipt.idempotent_replay, "active_count": receipt.active_count,
                    "holds_recorded": receipt.holds_recorded, "checkpoint": receipt.checkpoint.to_dict(),
                }

        if expected_ver != current_cp.spec_version:
            raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

        scan_batch = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=cycle_cutoff_ms)).ingest(records)
        incoming = self._retag_records(scan_batch.active_records, expected_ver)

        # Phase 1: hard physical-limit quarantine on raw values (z-score independent).
        hard_holds = self._detect_hard_holds(incoming, expected_ver)
        hard_hold_ids = frozenset(h.record_id for h in hard_holds)
        admitted_incoming = tuple(r for r in incoming if r.record_id not in hard_hold_ids)

        # Phase 2: fold the new admitted records into the GLOBAL calibration baseline. The
        # compensated accumulators and rebase-on-max thermal partition are associative, so this is
        # numerically identical to a full rebuild while costing only O(batch size).
        prior_held = self._held_record_ids()
        prior_admitted = self._admitted_records(prior_held)
        self._registry.fold_records(admitted_incoming)
        # The incoming batch is not persisted yet, so build the full admitted set explicitly.
        admitted = tuple(sorted(prior_admitted + admitted_incoming, key=_record_sort_key))
        samples = self._standardize_admitted(admitted, expected_ver)

        # Phase 3: global soft gate (probability/z attenuation) over the whole admitted population.
        gate_out = self._gate.evaluate(samples, batch_spec_version=expected_ver) if samples else None
        weight_overrides = self._global_weight_overrides(samples, expected_ver, hard_hold_ids)
        soft_holds = gate_out.holds if gate_out else ()
        all_holds = list(hard_holds) + list(soft_holds)

        # Reduce the shard digest from the full admitted set in one canonical linear pass and fit
        # one deterministic global optimizer step. Both are pure functions of the admitted set, so
        # the result is independent of how the lot was split or ordered.
        staged_merger = CoilShardMergeService(active_spec_version=expected_ver)
        cache = self._committed_record_cache()
        for commit in self._staged_commits(batch_key, incoming):
            batch_records = cache.get(commit.batch_key)
            if batch_records is None:
                raw_rows = commit.fragment_payload.get("active_records", [])
                batch_records = parse_scan_records(raw_rows) if isinstance(raw_rows, list) else ()
            if batch_records:
                staged_merger.merge_fragment(
                    staged_merger.build_fragment_from_records(commit.batch_key, batch_records, expected_ver, weight_overrides)
                )
        merged_state = staged_merger.snapshot()
        model_state = self._recompute_model(samples, expected_ver, weight_overrides)
        calibration_state = self._registry.snapshot()

        frag_payload = {
            "active_records": [r.to_dict() for r in incoming],
            "weight_overrides": weight_overrides,
            "cycle_cutoff_ms": cycle_cutoff_ms,
        }
        receipt = self._store.commit_batch(
            batch_key, payload_digest, expected_ver, scan_batch.crankshaft_id, scan_batch.active_count,
            model_state, merged_state.digest, frag_payload, all_holds, note,
            calibration=calibration_state.to_dict(),
        )
        # Cache the parsed incoming records so subsequent commits avoid re-parsing ledger JSON.
        if self._record_cache is not None:
            self._record_cache[batch_key] = incoming
        # Advance the in-memory read models to the freshly minted fence version without an O(N)
        # re-reduction; adopt the already-computed canonical shard state. Derived state is a pure
        # function of the committed admitted set, so split/shard/out-of-order commits equal a full
        # batch.
        new_ver = receipt.spec_version
        self._gate.sync_spec_version(new_ver)
        self._merger.adopt_state(new_ver, staged_merger._zones, staged_merger._applied_fragments)
        self._registry.sync_spec_version(new_ver)
        self._accumulator.sync_spec_version(new_ver, restored_model=model_state, reset_buffer=True)

        return {
            "batch_key": receipt.batch_key, "spec_version": receipt.spec_version,
            "idempotent_replay": receipt.idempotent_replay, "active_count": scan_batch.active_count,
            "dropped": scan_batch.dropped.as_dict(),
            "stats": self._calibration_summary(calibration_state),
            "crack_gate": gate_out.summary_dict() if gate_out else {
                "spec_version": expected_ver, "admitted_count": 0, "attenuated_count": 0,
                "quarantined_count": len(all_holds), "stress_log_partition": 0.0,
                "holds": [h.to_dict() for h in all_holds],
            },
            "checkpoint": self._store.get_active_checkpoint().to_dict(),
        }

    # ============================================================== retract
    def retract_batch(self, batch_key: str, expected_spec_version: int | None = None, note: str = "") -> Dict[str, object]:
        """Retract a committed late journal batch and cancel its shard/calibration contribution."""
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        if expected_ver != current_cp.spec_version:
            raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

        target_commit = next((c for c in self._store.list_commits(include_retracted=True) if c.batch_key == batch_key), None)
        if target_commit is None:
            raise LedgerError(f"cannot retract unknown batch_key '{batch_key}'")
        already = target_commit.status == "retracted"

        if not already:
            # Compute the post-retraction derived state from the ledger view minus this batch.
            remaining_commits = [c for c in self._active_commits() if c.batch_key != batch_key]
            remaining_records: List[JournalScanRecord] = []
            for commit in remaining_commits:
                raw_rows = commit.fragment_payload.get("active_records", [])
                if isinstance(raw_rows, list):
                    remaining_records.extend(parse_scan_records(raw_rows))
            remaining_held = frozenset(
                rid for rid in self._held_record_ids()
                if any(r.record_id == rid for r in remaining_records)
            )
            admitted = tuple(r for r in sorted(remaining_records, key=_record_sort_key) if r.record_id not in remaining_held)
            self._registry.rebuild(admitted, spec_version=expected_ver)
            samples = self._standardize_admitted(admitted, expected_ver)
            weight_overrides = self._global_weight_overrides(samples, expected_ver, remaining_held)
            merged_state = self._build_merged_state(remaining_commits, expected_ver, weight_overrides)
            model_state = self._recompute_model(samples, expected_ver, weight_overrides)
            calibration_state = self._registry.snapshot()
        else:
            merged_state = self._merger.snapshot()
            model_state = current_cp.model_state
            calibration_state = CalibrationState.from_dict(current_cp.calibration) if current_cp.calibration else self._registry.snapshot()

        receipt = self._store.retract_commit(
            batch_key, expected_ver, model_state, merged_state.digest, note,
            calibration=calibration_state.to_dict(),
        )
        self._rebuild_all_from_ledger()
        return {
            "batch_key": receipt.batch_key, "previous_spec_version": receipt.previous_spec_version,
            "new_spec_version": receipt.new_spec_version, "already_retracted": receipt.already_retracted,
            "checkpoint": receipt.checkpoint.to_dict(),
        }

    # ============================================================== late hold
    def apply_late_holds(
        self,
        batch_key: str,
        record_ids: Sequence[str],
        expected_spec_version: int | None = None,
        note: str = "late quarantine hold",
    ) -> Dict[str, object]:
        """Apply late-arriving overheat/crack isolation records to an already committed batch.

        The affected historical calibration is invalidated and recomputed without the held
        journals, while every unrelated journal keeps its result. A fresh monotonic spec version
        fences stale shards, gradients, and gate requests.
        """
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        if expected_ver != current_cp.spec_version:
            raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

        target_commit = next((c for c in self._active_commits() if c.batch_key == batch_key), None)
        if target_commit is None:
            raise LedgerError(f"cannot apply hold to unknown or retracted batch_key '{batch_key}'")
        batch_record_ids = {
            row["record_id"]
            for row in target_commit.fragment_payload.get("active_records", [])
            if isinstance(row, dict)
        }
        wanted = tuple(dict.fromkeys(str(r) for r in record_ids))
        not_in_batch = [rid for rid in wanted if rid not in batch_record_ids]
        if not_in_batch:
            raise LedgerError(f"record ids {not_in_batch} not found in committed batch '{batch_key}'")

        already = self._held_record_ids()
        new_ids = tuple(rid for rid in wanted if rid not in already)
        record_by_id = {r.record_id: r for r in self._all_active_records()}

        expanded_held = already.union(new_ids)
        admitted = self._admitted_records(expanded_held)
        self._registry.rebuild(admitted, spec_version=expected_ver)
        samples = self._standardize_admitted(admitted, expected_ver)
        weight_overrides = self._global_weight_overrides(samples, expected_ver, expanded_held)
        merged_state = self._build_merged_state(self._active_commits(), expected_ver, weight_overrides)
        model_state = self._recompute_model(samples, expected_ver, weight_overrides)

        sample_by_id = {s.record_id: s for s in samples}
        detailed_holds: List[CrackHoldRecord] = []
        for rid in new_ids:
            rec = record_by_id[rid]
            smp = sample_by_id.get(rid) or self._placeholder_sample(rec, expected_ver)
            score = self._gate.compute_stress_score(smp)
            detailed_holds.append(
                CrackHoldRecord(
                    rid, rec.crankshaft_id, rec.throw_id, rec.coil_zone, expected_ver,
                    rec.pyro_temp_c, rec.thermal_grad_c_mm, score, safe_logistic_prob(score),
                    "late_overheat_isolation",
                )
            )

        receipt = self._store.apply_late_holds(
            batch_key, expected_ver, wanted, model_state, merged_state.digest,
            self._registry.snapshot().to_dict(), detailed_holds, note,
        )
        self._rebuild_all_from_ledger()
        result = receipt.to_dict()
        result["affected_record_count"] = len(receipt.newly_held_record_ids)
        result["unaffected_active_count"] = merged_state.digest.total_active
        return result

    # ============================================================== rollback
    def rollback_spec(self, target_version: int, expected_spec_version: int | None = None, reason: str = "operator spec rollback") -> Dict[str, object]:
        """Roll back to a prior checkpoint and fence out stale downstream accumulators."""
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        target_cp = self._store.get_checkpoint(target_version)
        if target_cp is None:
            raise LedgerError(f"target rollback spec_version {target_version} does not exist")
        receipt = self._store.rollback_to_version(
            target_version, expected_ver, reason, calibration=target_cp.calibration or None,
        )
        self._rebuild_all_from_ledger()
        return {
            "rolled_back_from": receipt.rolled_back_from, "restored_from_version": receipt.restored_from_version,
            "new_spec_version": receipt.new_spec_version, "invalidated_batch_keys": list(receipt.invalidated_batch_keys),
            "restored_active_hold_ids": list(self._store.active_hold_record_ids()),
            "checkpoint": receipt.checkpoint.to_dict() if receipt.checkpoint else None,
        }

    def get_specs_overview(self) -> Dict[str, object]:
        """Return active checkpoint, history, commits, calibration, and active holds."""
        active = self._store.get_active_checkpoint()
        merged = self._merger.snapshot()
        return {
            "active_spec_version": active.spec_version, "journal_mode": self._store.journal_mode,
            "active_checkpoint": active.to_dict(),
            "calibration": active.calibration,
            "live_shard_zones": {z: b.to_dict() for z, b in sorted(merged.zones.items())},
            "checkpoints": [cp.to_dict() for cp in self._store.list_checkpoints()],
            "commits": [c.to_dict() for c in self._store.list_commits(include_retracted=True)],
            "active_crack_holds": list(self._store.list_crack_holds(active_only=True)),
        }
