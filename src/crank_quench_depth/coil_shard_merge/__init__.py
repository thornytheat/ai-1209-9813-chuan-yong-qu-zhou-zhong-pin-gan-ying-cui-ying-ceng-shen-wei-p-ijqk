"""Compensated pair and sorted coil-zone canonical shard reduction."""

from crank_quench_depth.coil_shard_merge.contracts import (
    CoilShardDigest,
    CoilZoneBucket,
    CompensatedPair,
    MergedShardState,
    ShardFenceError,
    ShardFragment,
)
from crank_quench_depth.coil_shard_merge.service import (
    CoilShardMergeService,
    pair_add,
    pair_from_float,
    pair_sub,
    two_sum,
)

__all__ = [
    "CoilShardDigest",
    "CoilShardMergeService",
    "CoilZoneBucket",
    "CompensatedPair",
    "MergedShardState",
    "ShardFenceError",
    "ShardFragment",
    "pair_add",
    "pair_from_float",
    "pair_sub",
    "two_sum",
]
