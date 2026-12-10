"""Pure standard-library HTTP diagnostic and quench-alignment control API."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Dict, Mapping, Tuple
from urllib.parse import urlparse

from crank_quench_depth.coil_shard_merge.contracts import ShardFenceError
from crank_quench_depth.crack_risk_gate.contracts import GateSpecVersionError
from crank_quench_depth.inductor_grad_acc.contracts import StaleSpecVersionError
from crank_quench_depth.journal_scan_in.contracts import ScanIntakeError
from crank_quench_depth.pipeline import QuenchAlignmentEngine
from crank_quench_depth.quench_wal_store.contracts import (
    IdempotencyConflictError,
    LedgerError,
    OptimisticLockError,
)

ROUTE_TABLE: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active spec version"},
    {"method": "GET", "path": "/routes", "summary": "Discoverable HTTP API route catalog"},
    {"method": "GET", "path": "/api/v1/quench/specs", "summary": "Active spec checkpoint, commits, and crack holds"},
    {"method": "POST", "path": "/api/v1/quench/commit", "summary": "Commit crankshaft induction scan batch"},
    {"method": "POST", "path": "/api/v1/quench/retract", "summary": "Retract late or faulty journal shard commit"},
    {"method": "POST", "path": "/api/v1/quench/holds", "summary": "Apply late-arriving overheat isolation holds and invalidate old calibration"},
    {"method": "POST", "path": "/api/v1/quench/rollback", "summary": "Roll back active spec version and fence accumulators"},
)

CONFLICT_ERRORS = (OptimisticLockError, IdempotencyConflictError, StaleSpecVersionError, GateSpecVersionError, ShardFenceError)


class QuenchRequestRouter:
    """Framework-free JSON request dispatcher testable directly without network sockets."""

    def __init__(self, engine: QuenchAlignmentEngine) -> None:
        self._engine = engine

    @property
    def engine(self) -> QuenchAlignmentEngine:
        return self._engine

    def dispatch(self, method: str, raw_path: str, body: Mapping[str, object] | None = None) -> Tuple[int, Dict[str, object]]:
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        payload = body if isinstance(body, Mapping) else {}
        try:
            if verb == "GET" and path == "/healthz":
                return int(HTTPStatus.OK), {"status": "ok", "service": "crank_quench_depth", "active_spec_version": self._engine.active_spec_version}
            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_TABLE)}
            if verb == "GET" and path == "/api/v1/quench/specs":
                return int(HTTPStatus.OK), self._engine.get_specs_overview()
            if verb == "POST" and path == "/api/v1/quench/commit":
                return self._handle_commit(payload)
            if verb == "POST" and path == "/api/v1/quench/retract":
                return self._handle_retract(payload)
            if verb == "POST" and path == "/api/v1/quench/holds":
                return self._handle_late_holds(payload)
            if verb == "POST" and path == "/api/v1/quench/rollback":
                return self._handle_rollback(payload)
            return int(HTTPStatus.NOT_FOUND), {"error": "route_not_found", "method": verb, "path": path}
        except CONFLICT_ERRORS as exc:
            return int(HTTPStatus.CONFLICT), {"error": type(exc).__name__, "message": str(exc)}
        except (ScanIntakeError, ValueError, KeyError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": type(exc).__name__, "message": str(exc)}
        except LedgerError as exc:
            return int(HTTPStatus.UNPROCESSABLE_ENTITY), {"error": type(exc).__name__, "message": str(exc)}

    def _opt_int(self, payload: Mapping[str, object], key: str) -> int | None:
        return int(payload[key]) if payload.get(key) is not None else None  # type: ignore[arg-type]

    def _handle_commit(self, payload: Mapping[str, object]) -> Tuple[int, Dict[str, object]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        raw_records = payload.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("records must be a JSON list")
        if payload.get("cycle_cutoff_ms") is None:
            raise ValueError("cycle_cutoff_ms is required")
        result = self._engine.commit_raw_batch(
            batch_key=batch_key, raw_records=raw_records,
            cycle_cutoff_ms=int(payload["cycle_cutoff_ms"]),  # type: ignore[arg-type]
            expected_spec_version=self._opt_int(payload, "expected_spec_version"),
            micro_batch_size=self._opt_int(payload, "micro_batch_size"),
            note=str(payload.get("note", "")),
        )
        return int(HTTPStatus.OK if result.get("idempotent_replay") else HTTPStatus.CREATED), result

    def _handle_retract(self, payload: Mapping[str, object]) -> Tuple[int, Dict[str, object]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        result = self._engine.retract_batch(batch_key, self._opt_int(payload, "expected_spec_version"), str(payload.get("note", "")))
        return int(HTTPStatus.OK), result

    def _handle_late_holds(self, payload: Mapping[str, object]) -> Tuple[int, Dict[str, object]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        raw_ids = payload.get("record_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise ValueError("record_ids must be a non-empty JSON list")
        record_ids = [str(rid) for rid in raw_ids]
        result = self._engine.apply_late_holds(
            batch_key, record_ids, self._opt_int(payload, "expected_spec_version"), str(payload.get("note", ""))
        )
        # Idempotent replay (all records already held) returns 200; newly applied holds return 201.
        status = HTTPStatus.OK if result.get("idempotent_replay") else HTTPStatus.CREATED
        return int(status), result

    def _handle_rollback(self, payload: Mapping[str, object]) -> Tuple[int, Dict[str, object]]:
        if payload.get("target_version") is None:
            raise ValueError("target_version is required")
        result = self._engine.rollback_spec(
            int(payload["target_version"]),  # type: ignore[arg-type]
            self._opt_int(payload, "expected_spec_version"),
            str(payload.get("reason", "api spec rollback")),
        )
        return int(HTTPStatus.OK), result


class QuenchHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared QuenchRequestRouter."""

    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], router: QuenchRequestRouter) -> None:
        self.router = router
        super().__init__(server_address, _QuenchHTTPHandler)


class _QuenchHTTPHandler(BaseHTTPRequestHandler):
    server: QuenchHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status_code: int, payload: Mapping[str, object]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        status, payload = self.server.router.dispatch("GET", self.path)
        self._send_json(status, payload)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "invalid_json", "message": str(exc)})
            return
        status, payload = self.server.router.dispatch("POST", self.path, body=body)
        self._send_json(status, payload)


def create_server(host: str = "0.0.0.0", port: int = 8080, db_path: str = ":memory:") -> QuenchHTTPServer:
    """Instantiate a ready-to-serve ThreadingHTTPServer backed by SQLite WAL."""
    return QuenchHTTPServer((host, port), QuenchRequestRouter(QuenchAlignmentEngine(db_path=db_path)))
