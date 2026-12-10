"""Command-line interface for demo diagnostics, benchmarking, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Dict, List, Sequence

from crank_quench_depth.hardness_verifier.service import (
    HardnessVerifierService,
    generate_synthetic_crank_scans,
)
from crank_quench_depth.http_api import create_server
from crank_quench_depth.journal_scan_in.service import parse_scan_records
from crank_quench_depth.pipeline import QuenchAlignmentEngine


def _find_sample_file(filename: str) -> Path | None:
    for path in (Path.cwd() / "sample_data" / filename, Path(__file__).resolve().parents[2] / "sample_data" / filename):
        if path.is_file():
            return path
    return None


def run_demo_command(sample_name: str = "crank_6s70_lot1.json") -> Dict[str, object]:
    """Execute an end-to-end commit, parity check, and diagnostics dump."""
    sample_path = _find_sample_file(sample_name)
    if sample_path is not None:
        raw_doc = json.loads(sample_path.read_text(encoding="utf-8"))
        batch_key = str(raw_doc.get("batch_key", "demo-crank-lot1"))
        cutoff_ms = int(raw_doc.get("cycle_cutoff_ms", 1_700_000_500_000))
        records = parse_scan_records(raw_doc.get("records", []))
        source_label = sample_path.name
    else:
        batch_key, cutoff_ms, source_label = "demo-synthetic-6s70", 1_700_000_500_000, "synthetic"
        records = generate_synthetic_crank_scans(count=24, cycle_cutoff_ms=cutoff_ms)

    engine = QuenchAlignmentEngine(db_path=":memory:")
    try:
        commit_res = engine.commit_batch(batch_key, records, cutoff_ms, micro_batch_size=4, note="cli demo commit")
        active_only = [r for r in records if r.slot_mode == "active" and r.scan_ts_ms <= cutoff_ms]
        parity = HardnessVerifierService().verify_topology_parity(active_only, cycle_cutoff_ms=cutoff_ms)
        overview = engine.get_specs_overview()
        return {
            "command": "demo", "source": source_label, "commit": commit_res,
            "parity_passed": parity.passed, "parity_max_drift": parity.max_observed_drift,
            "active_spec_version": overview["active_spec_version"],
            "active_crack_holds_count": len(overview["active_crack_holds"]),  # type: ignore[arg-type]
        }
    finally:
        engine.close()


def run_bench_command(items: int = 240, batches: int = 8) -> Dict[str, object]:
    """Measure end-to-end throughput, p95 latency, and tracemalloc peak memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")

    cutoff_ms = 1_700_000_500_000
    latencies_ms: List[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    engine = QuenchAlignmentEngine(db_path=":memory:")
    t_all_start = time.perf_counter()
    try:
        for b_idx in range(batches):
            ver = engine.active_spec_version
            recs = generate_synthetic_crank_scans(items, f"BENCH-6S70-{b_idx:03d}", cutoff_ms, seed=5000 + b_idx, spec_version=ver)
            t0 = time.perf_counter()
            engine.commit_batch(f"bench-batch-{b_idx:04d}", recs, cutoff_ms, expected_spec_version=ver, micro_batch_size=max(1, items // 4))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_sec = max(1e-9, time.perf_counter() - t_all_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        engine.close()
        if not was_tracing:
            tracemalloc.stop()

    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, max(0, int(0.95 * (len(ordered_lat) - 1))))
    total_items = items * batches
    return {
        "command": "bench", "items_per_batch": items, "batches": batches, "total_items": total_items,
        "elapsed_ms": round(total_sec * 1000.0, 3),
        "throughput_items_per_sec": round(total_items / total_sec, 2),
        "p95_ms": round(ordered_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay_command(items: int = 36) -> Dict[str, object]:
    """Execute multi-topology parity suite, fault replay, and linear-memory probe."""
    cutoff_ms = 1_700_000_500_000
    verifier = HardnessVerifierService()
    parity = verifier.verify_topology_parity(generate_synthetic_crank_scans(items, cycle_cutoff_ms=cutoff_ms, seed=9813), cutoff_ms)
    faults = verifier.run_fault_replay()
    memory = verifier.probe_linear_memory(sizes=(40, 120, 360))
    return {
        "command": "fault-replay", "all_passed": bool(parity.passed and faults.passed and memory.passed),
        "parity": parity.to_dict(), "fault_replay": faults.to_dict(), "memory_probe": memory.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crank_quench_depth", description="Marine crankshaft quench alignment CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    p_demo = sub.add_parser("demo", help="Run sample crankshaft lot alignment and parity check")
    p_demo.add_argument("--sample", default="crank_6s70_lot1.json")
    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=120)
    p_bench.add_argument("--batches", type=int, default=6)
    p_fault = sub.add_parser("fault-replay", help="Replay parity topologies, retraction, and rollback fencing")
    p_fault.add_argument("--items", type=int, default=36)
    p_serve = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer diagnostic API")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--db", default=":memory:")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "demo":
        report = run_demo_command(sample_name=args.sample)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report.get("parity_passed") else 1
    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(args.items, args.batches), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.subcommand == "fault-replay":
        report = run_fault_replay_command(items=args.items)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report.get("all_passed") else 1
    if args.subcommand == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.router.engine.close()
            server.server_close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
