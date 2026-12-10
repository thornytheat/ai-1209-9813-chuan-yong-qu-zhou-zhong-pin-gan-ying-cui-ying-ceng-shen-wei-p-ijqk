"""Contracts for SQLite WAL quench checkpoint ledger and optimistic concurrency."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from crank_quench_depth.inductor_grad_acc.contracts import InductorModelState


class LedgerError(RuntimeError):
    """Base error for quench WAL ledger persistence operations."""


class OptimisticLockError(LedgerError):
    """Raised when BEGIN IMMEDIATE detects a spec_version mismatch under concurrent writes."""


class IdempotencyConflictError(LedgerError):
    """Raised when an existing batch_key is re-submitted with a different payload digest."""


@dataclass(frozen=True)
class QuenchSpecCheckpoint:
    """Versioned checkpoint row in quench_specs capturing model, shard, and calibration state."""

    spec_version: int
    parent_version: int
    event_kind: str
    target_rollback_version: int | None
    model_state: InductorModelState
    shard_digest: Dict[str, object]
    calibration: Dict[str, object] = field(default_factory=dict)
    created_at_ms: int = 0
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "parent_version": self.parent_version,
            "event_kind": self.event_kind,
            "target_rollback_version": self.target_rollback_version,
            "model_state": self.model_state.to_dict(),
            "shard_digest": self.shard_digest,
            "calibration": self.calibration,
            "created_at_ms": self.created_at_ms,
            "note": self.note,
        }


@dataclass(frozen=True)
class CommitRecord:
    """Stored batch commit metadata from journal_commits."""

    batch_key: str
    payload_sha256: str
    spec_version: int
    crankshaft_id: str
    active_count: int
    global_mean_depth_mm: float
    status: str
    fragment_payload: Dict[str, object]
    created_at_ms: int
    retracted_at_ms: int | None = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "payload_sha256": self.payload_sha256,
            "spec_version": self.spec_version,
            "crankshaft_id": self.crankshaft_id,
            "active_count": self.active_count,
            "global_mean_depth_mm": round(self.global_mean_depth_mm, 12),
            "status": self.status,
            "created_at_ms": self.created_at_ms,
            "retracted_at_ms": self.retracted_at_ms,
        }


@dataclass(frozen=True)
class WalCommitReceipt:
    """Receipt returned after an idempotent optimistic-locked batch commit."""

    batch_key: str
    spec_version: int
    idempotent_replay: bool
    active_count: int
    holds_recorded: int
    checkpoint: QuenchSpecCheckpoint


@dataclass(frozen=True)
class RetractionReceipt:
    """Receipt returned after retracting a previously committed late journal shard."""

    batch_key: str
    previous_spec_version: int
    new_spec_version: int
    already_retracted: bool
    checkpoint: QuenchSpecCheckpoint


@dataclass(frozen=True)
class RollbackReceipt:
    """Receipt returned after rolling back to a prior spec checkpoint with fresh fence epoch."""

    rolled_back_from: int
    restored_from_version: int
    new_spec_version: int
    invalidated_batch_keys: Tuple[str, ...] = field(default_factory=tuple)
    checkpoint: QuenchSpecCheckpoint | None = None


@dataclass(frozen=True)
class LateHoldReceipt:
    """Receipt returned when late-arriving quarantine holds invalidate an old calibration."""

    batch_key: str
    previous_spec_version: int
    new_spec_version: int
    newly_held_record_ids: Tuple[str, ...]
    already_held_record_ids: Tuple[str, ...]
    checkpoint: QuenchSpecCheckpoint

    def to_dict(self) -> Dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "previous_spec_version": self.previous_spec_version,
            "new_spec_version": self.new_spec_version,
            "newly_held_record_ids": list(self.newly_held_record_ids),
            "already_held_record_ids": list(self.already_held_record_ids),
            "idempotent_replay": not bool(self.newly_held_record_ids),
            "checkpoint": self.checkpoint.to_dict(),
        }
