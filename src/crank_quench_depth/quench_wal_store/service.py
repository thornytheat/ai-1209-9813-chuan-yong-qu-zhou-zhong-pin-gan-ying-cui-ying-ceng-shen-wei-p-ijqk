"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Dict, Mapping, Sequence, Tuple

from crank_quench_depth.calibration_ledger.contracts import CalibrationState
from crank_quench_depth.coil_shard_merge.contracts import CoilShardDigest
from crank_quench_depth.crack_risk_gate.contracts import CrackHoldRecord
from crank_quench_depth.inductor_grad_acc.contracts import InductorModelState
from crank_quench_depth.quench_wal_store.contracts import (
    CommitRecord,
    IdempotencyConflictError,
    LateHoldReceipt,
    LedgerError,
    OptimisticLockError,
    QuenchSpecCheckpoint,
    RetractionReceipt,
    RollbackReceipt,
    WalCommitReceipt,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS quench_specs (
    spec_version INTEGER PRIMARY KEY, parent_version INTEGER NOT NULL,
    event_kind TEXT NOT NULL, target_rollback_version INTEGER,
    model_json TEXT NOT NULL, shard_digest_json TEXT NOT NULL,
    calibration_json TEXT NOT NULL DEFAULT '{}',
    is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL, note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS journal_commits (
    batch_key TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, spec_version INTEGER NOT NULL,
    crankshaft_id TEXT NOT NULL, active_count INTEGER NOT NULL, global_mean_depth_mm REAL NOT NULL,
    status TEXT NOT NULL, fragment_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER,
    FOREIGN KEY (spec_version) REFERENCES quench_specs(spec_version)
);
CREATE TABLE IF NOT EXISTS crack_holds (
    hold_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, record_id TEXT NOT NULL,
    crankshaft_id TEXT NOT NULL, throw_id INTEGER NOT NULL, coil_zone TEXT NOT NULL,
    spec_version INTEGER NOT NULL, pyro_temp_c REAL NOT NULL, thermal_grad_c_mm REAL NOT NULL,
    stress_score REAL NOT NULL, stress_prob REAL NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
    origin TEXT NOT NULL DEFAULT 'commit',
    FOREIGN KEY (spec_version) REFERENCES quench_specs(spec_version)
);
"""

_EMPTY_CALIBRATION_JSON = json.dumps(
    {"spec_version": 1, "active_count": 0, "moments": {}, "thermal_log_weight_sum": 0.0, "thermal_count": 0},
    sort_keys=True,
)


def _calibration_to_dict(calibration: Mapping[str, object] | None) -> Dict[str, object]:
    if calibration is None:
        return json.loads(_EMPTY_CALIBRATION_JSON)
    return dict(calibration)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _digest_to_dict(digest: CoilShardDigest | Mapping[str, object]) -> Dict[str, object]:
    if isinstance(digest, CoilShardDigest):
        return {
            "spec_version": digest.spec_version,
            "total_active": digest.total_active,
            "total_weight": round(digest.total_weight, 12),
            "global_mean_depth_mm": round(digest.global_mean_depth_mm, 12),
            "global_mean_pyro_c": round(digest.global_mean_pyro_c, 12),
            "zone_means_mm": dict(sorted(digest.zone_means_mm.items())),
            "parity_sha256": digest.parity_sha256,
        }
    return dict(digest)


class QuenchWalStoreService:
    """Manages quench_specs, journal_commits, and crack_holds in SQLite WAL mode."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA busy_timeout = 5000;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("PRAGMA journal_mode = WAL;")
        row = cur.fetchone()
        self._journal_mode = str(row[0]).lower() if row else "memory"
        self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(SCHEMA_SQL)
        # Lightweight additive migration for ledgers created before calibration/hold-origin columns.
        spec_cols = {row["name"] for row in cur.execute("PRAGMA table_info(quench_specs);").fetchall()}
        if "calibration_json" not in spec_cols:
            cur.execute("ALTER TABLE quench_specs ADD COLUMN calibration_json TEXT NOT NULL DEFAULT '{}';")
        hold_cols = {row["name"] for row in cur.execute("PRAGMA table_info(crack_holds);").fetchall()}
        if "origin" not in hold_cols:
            cur.execute("ALTER TABLE crack_holds ADD COLUMN origin TEXT NOT NULL DEFAULT 'commit';")
        if int(cur.execute("SELECT COUNT(*) FROM quench_specs;").fetchone()[0]) > 0:
            return
        base_model = InductorModelState(spec_version=1, step_count=0)
        empty_digest = {
            "spec_version": 1, "total_active": 0, "total_weight": 0.0,
            "global_mean_depth_mm": 0.0, "global_mean_pyro_c": 0.0,
            "zone_means_mm": {}, "parity_sha256": "",
        }
        empty_calibration = CalibrationState.empty(1).to_dict()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            self._insert_spec(cur, 1, 0, "init", None, base_model, empty_digest, empty_calibration, _now_ms(), "initial spec")
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def _insert_spec(
        self,
        cur: sqlite3.Cursor,
        spec_ver: int,
        parent_ver: int,
        kind: str,
        rollback_target: int | None,
        model: InductorModelState,
        digest: Mapping[str, object],
        calibration: Mapping[str, object],
        ts_ms: int,
        note: str,
    ) -> QuenchSpecCheckpoint:
        cur.execute("UPDATE quench_specs SET is_active = 0 WHERE is_active = 1;")
        cur.execute(
            "INSERT INTO quench_specs (spec_version, parent_version, event_kind, target_rollback_version, "
            "model_json, shard_digest_json, calibration_json, is_active, created_at_ms, note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
            (
                spec_ver, parent_ver, kind, rollback_target,
                json.dumps(model.to_dict(), sort_keys=True),
                json.dumps(dict(digest), sort_keys=True),
                json.dumps(dict(calibration), sort_keys=True), ts_ms, note,
            ),
        )
        row = cur.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (spec_ver,)).fetchone()
        return self._row_to_checkpoint(row)

    def _row_to_checkpoint(self, row: sqlite3.Row) -> QuenchSpecCheckpoint:
        raw_calibration = row.keys() and ("calibration_json" in row.keys()) and row["calibration_json"]
        try:
            calibration = json.loads(raw_calibration) if raw_calibration else {}
        except (TypeError, json.JSONDecodeError):
            calibration = {}
        return QuenchSpecCheckpoint(
            spec_version=int(row["spec_version"]),
            parent_version=int(row["parent_version"]),
            event_kind=str(row["event_kind"]),
            target_rollback_version=(
                int(row["target_rollback_version"]) if row["target_rollback_version"] is not None else None
            ),
            model_state=InductorModelState.from_dict(json.loads(row["model_json"])),
            shard_digest=json.loads(row["shard_digest_json"]),
            calibration=calibration if isinstance(calibration, dict) else {},
            created_at_ms=int(row["created_at_ms"]),
            note=str(row["note"]),
        )

    def _row_to_commit(self, row: sqlite3.Row) -> CommitRecord:
        return CommitRecord(
            batch_key=str(row["batch_key"]),
            payload_sha256=str(row["payload_sha256"]),
            spec_version=int(row["spec_version"]),
            crankshaft_id=str(row["crankshaft_id"]),
            active_count=int(row["active_count"]),
            global_mean_depth_mm=float(row["global_mean_depth_mm"]),
            status=str(row["status"]),
            fragment_payload=json.loads(row["fragment_json"]),
            created_at_ms=int(row["created_at_ms"]),
            retracted_at_ms=int(row["retracted_at_ms"]) if row["retracted_at_ms"] is not None else None,
        )

    def get_active_checkpoint(self) -> QuenchSpecCheckpoint:
        row = self._conn.execute("SELECT * FROM quench_specs WHERE is_active = 1 ORDER BY spec_version DESC LIMIT 1;").fetchone()
        if row is None:
            raise LedgerError("no active quench spec checkpoint found")
        return self._row_to_checkpoint(row)

    def get_checkpoint(self, spec_version: int) -> QuenchSpecCheckpoint | None:
        row = self._conn.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (spec_version,)).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def update_checkpoint_derived_state(
        self,
        spec_version: int,
        model: InductorModelState,
        digest: CoilShardDigest | Mapping[str, object],
        calibration: Mapping[str, object],
    ) -> QuenchSpecCheckpoint:
        """Overwrite the model/digest/calibration payload of an existing fence checkpoint.

        Used when the recomputed derived state is only available after the BEGIN IMMEDIATE
        transaction has minted the monotonic fence version (retract / late-hold flows).
        """
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            row = cur.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (spec_version,)).fetchone()
            if row is None:
                raise LedgerError(f"cannot update unknown checkpoint spec_version {spec_version}")
            digest_dict = _digest_to_dict(digest)
            digest_dict["spec_version"] = spec_version
            calibration_dict = _calibration_to_dict(calibration)
            calibration_dict["spec_version"] = spec_version
            stored_model = InductorModelState(spec_version, model.step_count, model.weights, model.bias_mm)
            cur.execute(
                "UPDATE quench_specs SET model_json = ?, shard_digest_json = ?, calibration_json = ? WHERE spec_version = ?;",
                (
                    json.dumps(stored_model.to_dict(), sort_keys=True),
                    json.dumps(digest_dict, sort_keys=True),
                    json.dumps(calibration_dict, sort_keys=True),
                    spec_version,
                ),
            )
            cur.execute("COMMIT;")
            return self._row_to_checkpoint(
                cur.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (spec_version,)).fetchone()
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def list_checkpoints(self) -> Tuple[QuenchSpecCheckpoint, ...]:
        rows = self._conn.execute("SELECT * FROM quench_specs ORDER BY spec_version ASC;").fetchall()
        return tuple(self._row_to_checkpoint(r) for r in rows)

    def list_commits(self, include_retracted: bool = True) -> Tuple[CommitRecord, ...]:
        sql = (
            "SELECT * FROM journal_commits ORDER BY spec_version ASC, batch_key ASC;"
            if include_retracted
            else "SELECT * FROM journal_commits WHERE status = 'committed' ORDER BY spec_version ASC, batch_key ASC;"
        )
        return tuple(self._row_to_commit(r) for r in self._conn.execute(sql).fetchall())

    def list_crack_holds(self, active_only: bool = True) -> Tuple[Dict[str, object], ...]:
        sql = (
            "SELECT * FROM crack_holds WHERE status = 'active' ORDER BY hold_id ASC;"
            if active_only
            else "SELECT * FROM crack_holds ORDER BY hold_id ASC;"
        )
        return tuple(dict(r) for r in self._conn.execute(sql).fetchall())

    def active_hold_record_ids(self) -> Tuple[str, ...]:
        """Return the de-duplicated set of record ids currently under an active quarantine hold."""
        rows = self._conn.execute(
            "SELECT DISTINCT record_id FROM crack_holds WHERE status = 'active' ORDER BY record_id ASC;"
        ).fetchall()
        return tuple(str(r["record_id"]) for r in rows)

    def _require_expected_version(self, cur: sqlite3.Cursor, expected_ver: int, op: str) -> Tuple[int, int]:
        row = cur.execute("SELECT spec_version FROM quench_specs WHERE is_active = 1 LIMIT 1;").fetchone()
        if row is None:
            raise LedgerError("missing active spec checkpoint")
        active_ver = int(row["spec_version"])
        if active_ver != expected_ver:
            raise OptimisticLockError(f"{op} optimistic lock conflict: expected {expected_ver}, active {active_ver}")
        next_ver = int(cur.execute("SELECT MAX(spec_version) FROM quench_specs;").fetchone()[0]) + 1
        return active_ver, next_ver

    def commit_batch(
        self,
        batch_key: str,
        payload_sha256: str,
        expected_spec_version: int,
        crankshaft_id: str,
        active_count: int,
        model_state: InductorModelState,
        shard_digest: CoilShardDigest | Mapping[str, object],
        fragment_payload: Mapping[str, object],
        holds: Sequence[CrackHoldRecord] = (),
        note: str = "",
        calibration: Mapping[str, object] | None = None,
    ) -> WalCommitReceipt:
        """Atomically commit a batch under BEGIN IMMEDIATE with idempotency and version check."""
        if not batch_key.strip():
            raise LedgerError("batch_key must be non-empty")
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            existing = cur.execute("SELECT * FROM journal_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_sha256"]) != payload_sha256:
                    raise IdempotencyConflictError(f"batch_key '{batch_key}' payload digest conflict")
                cp_row = cur.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (int(existing["spec_version"]),)).fetchone()
                hold_cnt = int(cur.execute("SELECT COUNT(*) FROM crack_holds WHERE batch_key = ?;", (batch_key,)).fetchone()[0])
                cur.execute("COMMIT;")
                return WalCommitReceipt(
                    batch_key=batch_key, spec_version=int(existing["spec_version"]), idempotent_replay=True,
                    active_count=int(existing["active_count"]), holds_recorded=hold_cnt,
                    checkpoint=self._row_to_checkpoint(cp_row),
                )

            current_ver, next_ver = self._require_expected_version(cur, expected_spec_version, "commit")
            now_ms = _now_ms()
            digest_dict = _digest_to_dict(shard_digest)
            digest_dict["spec_version"] = next_ver
            calibration_dict = _calibration_to_dict(calibration)
            calibration_dict["spec_version"] = next_ver
            stored_model = InductorModelState(next_ver, model_state.step_count, model_state.weights, model_state.bias_mm)
            new_cp = self._insert_spec(
                cur, next_ver, current_ver, "commit", None, stored_model, digest_dict, calibration_dict, now_ms,
                note or f"commit {batch_key}",
            )
            cur.execute(
                "INSERT INTO journal_commits (batch_key, payload_sha256, spec_version, crankshaft_id, "
                "active_count, global_mean_depth_mm, status, fragment_json, created_at_ms, retracted_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, 'committed', ?, ?, NULL)",
                (
                    batch_key, payload_sha256, next_ver, crankshaft_id, active_count,
                    float(digest_dict.get("global_mean_depth_mm", 0.0)),
                    json.dumps(dict(fragment_payload), sort_keys=True), now_ms,
                ),
            )
            for h in holds:
                cur.execute(
                    "INSERT INTO crack_holds (batch_key, record_id, crankshaft_id, throw_id, coil_zone, spec_version, "
                    "pyro_temp_c, thermal_grad_c_mm, stress_score, stress_prob, reason, status, origin) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', 'commit')",
                    (batch_key, h.record_id, h.crankshaft_id, h.throw_id, h.coil_zone, next_ver,
                     h.pyro_temp_c, h.thermal_grad_c_mm, h.stress_score, h.stress_prob, h.reason),
                )
            cur.execute("COMMIT;")
            return WalCommitReceipt(batch_key, next_ver, False, active_count, len(holds), new_cp)
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def retract_commit(
        self,
        batch_key: str,
        expected_spec_version: int,
        recomputed_model: InductorModelState,
        recomputed_digest: CoilShardDigest | Mapping[str, object],
        note: str = "",
        calibration: Mapping[str, object] | None = None,
    ) -> RetractionReceipt:
        """Retract a late/corrupted journal batch and advance monotonic spec generation."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            active_ver, next_ver = self._require_expected_version(cur, expected_spec_version, "retract")
            commit_row = cur.execute("SELECT * FROM journal_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            if commit_row is None:
                raise LedgerError(f"cannot retract unknown batch_key '{batch_key}'")
            if str(commit_row["status"]) == "retracted":
                cp = self._row_to_checkpoint(cur.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (active_ver,)).fetchone())
                cur.execute("COMMIT;")
                return RetractionReceipt(batch_key, active_ver, active_ver, True, cp)

            now_ms = _now_ms()
            digest_dict = _digest_to_dict(recomputed_digest)
            digest_dict["spec_version"] = next_ver
            calibration_dict = _calibration_to_dict(calibration)
            calibration_dict["spec_version"] = next_ver
            stored_model = InductorModelState(next_ver, recomputed_model.step_count, recomputed_model.weights, recomputed_model.bias_mm)
            cur.execute("UPDATE journal_commits SET status = 'retracted', retracted_at_ms = ? WHERE batch_key = ?;", (now_ms, batch_key))
            cur.execute("UPDATE crack_holds SET status = 'superseded' WHERE batch_key = ?;", (batch_key,))
            new_cp = self._insert_spec(
                cur, next_ver, active_ver, "retract", None, stored_model, digest_dict, calibration_dict, now_ms,
                note or f"retract {batch_key}",
            )
            cur.execute("COMMIT;")
            return RetractionReceipt(batch_key, active_ver, next_ver, False, new_cp)
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def apply_late_holds(
        self,
        batch_key: str,
        expected_spec_version: int,
        record_ids: Sequence[str],
        recomputed_model: InductorModelState,
        recomputed_digest: CoilShardDigest | Mapping[str, object],
        recomputed_calibration: Mapping[str, object],
        hold_details: Sequence[CrackHoldRecord],
        note: str = "",
    ) -> "LateHoldReceipt":
        """Persist late-arriving quarantine holds and emit a new monotonic calibration generation.

        Already-active holds are idempotently skipped; the affected historical calibration is
        superseded by the recomputed baseline while unrelated journals keep their results.
        """
        if not batch_key.strip():
            raise LedgerError("batch_key must be non-empty")
        requested = tuple(dict.fromkeys(str(rid) for rid in record_ids if str(rid)))
        if not requested:
            raise LedgerError("record_ids must contain at least one record to isolate")
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            active_ver, next_ver = self._require_expected_version(cur, expected_spec_version, "hold")
            commit_row = cur.execute("SELECT * FROM journal_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            if commit_row is None:
                raise LedgerError(f"cannot apply hold to unknown batch_key '{batch_key}'")
            if str(commit_row["status"]) == "retracted":
                raise LedgerError(f"batch_key '{batch_key}' is retracted; holds cannot be applied to it")

            active_ids = {
                str(r["record_id"])
                for r in cur.execute(
                    "SELECT record_id FROM crack_holds WHERE batch_key = ? AND status = 'active';", (batch_key,)
                ).fetchall()
            }
            fragment = json.loads(commit_row["fragment_json"])
            known_ids = {row["record_id"] for row in fragment.get("active_records", []) if isinstance(row, dict)}
            unknown = [rid for rid in requested if rid not in known_ids]
            if unknown:
                raise LedgerError(f"hold record_ids not found in batch '{batch_key}': {unknown}")
            new_ids = tuple(rid for rid in requested if rid not in active_ids)

            now_ms = _now_ms()
            digest_dict = _digest_to_dict(recomputed_digest)
            digest_dict["spec_version"] = next_ver
            calibration_dict = _calibration_to_dict(recomputed_calibration)
            calibration_dict["spec_version"] = next_ver
            stored_model = InductorModelState(next_ver, recomputed_model.step_count, recomputed_model.weights, recomputed_model.bias_mm)
            # Insert the new fence checkpoint first so the hold rows' spec_version FK is valid.
            new_cp = self._insert_spec(
                cur, next_ver, active_ver, "hold", None, stored_model, digest_dict, calibration_dict, now_ms,
                note or f"late hold {batch_key}",
            )
            for h in hold_details:
                if h.record_id in active_ids or h.record_id not in new_ids:
                    continue
                cur.execute(
                    "INSERT INTO crack_holds (batch_key, record_id, crankshaft_id, throw_id, coil_zone, spec_version, "
                    "pyro_temp_c, thermal_grad_c_mm, stress_score, stress_prob, reason, status, origin) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', 'late_hold')",
                    (batch_key, h.record_id, h.crankshaft_id, h.throw_id, h.coil_zone, next_ver,
                     h.pyro_temp_c, h.thermal_grad_c_mm, h.stress_score, h.stress_prob, h.reason),
                )
            cur.execute("COMMIT;")
            return LateHoldReceipt(batch_key, active_ver, next_ver, new_ids, tuple(active_ids), new_cp)
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def rollback_to_version(
        self,
        target_version: int,
        expected_spec_version: int,
        reason: str = "operator spec rollback",
        calibration: Mapping[str, object] | None = None,
    ) -> RollbackReceipt:
        """Roll back active checkpoint to target_version using a fresh monotonic fence version."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            active_ver, next_ver = self._require_expected_version(cur, expected_spec_version, "rollback")
            target_row = cur.execute("SELECT * FROM quench_specs WHERE spec_version = ?;", (target_version,)).fetchone()
            if target_row is None:
                raise LedgerError(f"target rollback spec_version {target_version} does not exist")

            inv_rows = cur.execute(
                "SELECT batch_key FROM journal_commits WHERE spec_version > ? AND status = 'committed' ORDER BY spec_version ASC;",
                (target_version,),
            ).fetchall()
            invalidated = tuple(str(r["batch_key"]) for r in inv_rows)
            now_ms = _now_ms()
            target_model = InductorModelState.from_dict(json.loads(target_row["model_json"]))
            restored_model = InductorModelState(next_ver, target_model.step_count, target_model.weights, target_model.bias_mm)
            restored_digest = json.loads(target_row["shard_digest_json"])
            restored_digest["spec_version"] = next_ver
            # Restore the calibration baseline that was in effect at the target checkpoint so that
            # layer-depth statistics and isolation records return to the same historical state.
            if calibration is not None:
                restored_calibration = _calibration_to_dict(calibration)
            else:
                try:
                    restored_calibration = json.loads(target_row["calibration_json"]) if target_row["calibration_json"] else {}
                except (TypeError, json.JSONDecodeError):
                    restored_calibration = {}
                if not restored_calibration:
                    restored_calibration = CalibrationState.empty(target_version).to_dict()
            restored_calibration["spec_version"] = next_ver
            if invalidated:
                cur.execute(
                    "UPDATE journal_commits SET status = 'retracted', retracted_at_ms = ? WHERE spec_version > ? AND status = 'committed';",
                    (now_ms, target_version),
                )
            # Holds introduced after the target checkpoint are superseded; holds active at the target
            # are restored so the isolation set matches the historical state.
            cur.execute(
                "UPDATE crack_holds SET status = 'superseded' WHERE spec_version > ? AND status = 'active';",
                (target_version,),
            )
            cur.execute(
                "UPDATE crack_holds SET status = 'active' WHERE spec_version <= ? AND status = 'superseded' "
                "AND batch_key IN (SELECT batch_key FROM journal_commits WHERE spec_version <= ? AND status = 'committed');",
                (target_version, target_version),
            )
            new_cp = self._insert_spec(
                cur, next_ver, active_ver, "rollback", target_version, restored_model, restored_digest,
                restored_calibration, now_ms, reason,
            )
            cur.execute("COMMIT;")
            return RollbackReceipt(active_ver, target_version, next_ver, invalidated, new_cp)
        except Exception:
            cur.execute("ROLLBACK;")
            raise
