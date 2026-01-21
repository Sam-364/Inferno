"""Distributed inference module for Inferno.

Provides tensor parallelism and pipeline parallelism for
multi-GPU inference.
"""

from inferno.distributed.parallel_state import (
    ParallelState,
    initialize_parallel_state,
    get_tensor_parallel_rank,
    get_tensor_parallel_world_size,
)
from inferno.distributed.tensor_parallel import (
    TensorParallelLinear,
    TensorParallelEmbedding,
)

__all__ = [
    "ParallelState",
    "initialize_parallel_state",
    "get_tensor_parallel_rank",
    "get_tensor_parallel_world_size",
    "TensorParallelLinear",
    "TensorParallelEmbedding",
]
