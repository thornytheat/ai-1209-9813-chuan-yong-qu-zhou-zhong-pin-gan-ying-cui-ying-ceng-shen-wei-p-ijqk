"""Batch-invariance parity verifier and tracemalloc linear-memory probe."""

from crank_quench_depth.hardness_verifier.contracts import (
    FaultReplayReport,
    MemoryProbePoint,
    MemoryScalingReport,
    ParitySuiteReport,
    TopologyRunSummary,
)
from crank_quench_depth.hardness_verifier.service import (
    HardnessVerifierService,
    generate_synthetic_crank_scans,
)

__all__ = [
    "FaultReplayReport",
    "HardnessVerifierService",
    "MemoryProbePoint",
    "MemoryScalingReport",
    "ParitySuiteReport",
    "TopologyRunSummary",
    "generate_synthetic_crank_scans",
]
