"""Tests for HTTP router, lightweight localhost smoke server, and CLI subcommands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from crank_quench_depth.cli import (
    main as cli_main,
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from crank_quench_depth.hardness_verifier.service import generate_synthetic_crank_scans
from crank_quench_depth.http_api import QuenchRequestRouter, create_server
from crank_quench_depth.pipeline import QuenchAlignmentEngine


class TestApiAndCli(unittest.TestCase):
    def test_router_healthz_routes_and_specs(self) -> None:
        engine = QuenchAlignmentEngine(db_path=":memory:")
        router = QuenchRequestRouter(engine)
        try:
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_spec_version"], 1)

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertTrue(
                {"/healthz", "/routes", "/api/v1/quench/specs", "/api/v1/quench/commit", "/api/v1/quench/retract", "/api/v1/quench/rollback"}.issubset(paths)
            )

            code, specs = router.dispatch("GET", "/api/v1/quench/specs")
            self.assertEqual(code, 200)
            self.assertEqual(specs["active_spec_version"], 1)
        finally:
            engine.close()

    def test_router_commit_idempotency_retract_and_rollback(self) -> None:
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        router = QuenchRequestRouter(engine)
        try:
            recs = [r.to_dict() for r in generate_synthetic_crank_scans(count=6, cycle_cutoff_ms=cutoff, seed=9)]
            payload = {
                "batch_key": "api-lot-1",
                "cycle_cutoff_ms": cutoff,
                "expected_spec_version": 1,
                "micro_batch_size": 2,
                "records": recs,
            }
            code, body = router.dispatch("POST", "/api/v1/quench/commit", payload)
            self.assertEqual(code, 201)
            self.assertEqual(body["spec_version"], 2)

            # Idempotent replay returns 200
            code_rep, body_rep = router.dispatch("POST", "/api/v1/quench/commit", payload)
            self.assertEqual(code_rep, 200)
            self.assertTrue(body_rep["idempotent_replay"])

            # Retract batch -> spec_version 3
            code_ret, body_ret = router.dispatch(
                "POST",
                "/api/v1/quench/retract",
                {"batch_key": "api-lot-1", "expected_spec_version": 2},
            )
            self.assertEqual(code_ret, 200)
            self.assertEqual(body_ret["new_spec_version"], 3)

            # Rollback to v1 -> spec_version 4
            code_rb, body_rb = router.dispatch(
                "POST",
                "/api/v1/quench/rollback",
                {"target_version": 1, "expected_spec_version": 3, "reason": "test rollback"},
            )
            self.assertEqual(code_rb, 200)
            self.assertEqual(body_rb["new_spec_version"], 4)
        finally:
            engine.close()

    def test_router_conflict_and_validation_errors(self) -> None:
        engine = QuenchAlignmentEngine(db_path=":memory:")
        router = QuenchRequestRouter(engine)
        try:
            code_404, _ = router.dispatch("GET", "/unknown")
            self.assertEqual(code_404, 404)

            code_400, _ = router.dispatch("POST", "/api/v1/quench/commit", {"batch_key": ""})
            self.assertEqual(code_400, 400)

            code_409, _ = router.dispatch(
                "POST",
                "/api/v1/quench/commit",
                {"batch_key": "b-stale", "cycle_cutoff_ms": 1000, "expected_spec_version": 99, "records": []},
            )
            self.assertEqual(code_409, 409)
        finally:
            engine.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.router.engine.close()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_returns_structured_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")
        self.assertTrue(parsed["parity_passed"])

    def test_cli_bench_outputs_throughput_p95_and_memory(self) -> None:
        report = run_bench_command(items=20, batches=2)
        self.assertEqual(report["command"], "bench")
        self.assertGreater(report["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(report["p95_ms"], 0.0)
        self.assertGreater(report["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        report = run_fault_replay_command(items=18)
        self.assertEqual(report["command"], "fault-replay")
        self.assertTrue(report["all_passed"])
        demo_direct = run_demo_command()
        self.assertTrue(demo_direct["parity_passed"])


if __name__ == "__main__":
    unittest.main()
