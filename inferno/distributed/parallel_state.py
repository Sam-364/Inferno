"""Parallel state management for distributed inference.

Manages process groups and parallel state for tensor and
pipeline parallelism.
"""

from typing import Optional
from dataclasses import dataclass
import os

import torch
import torch.distributed as dist

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ParallelConfig:
    """Configuration for parallelism."""

    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1

    @property
    def world_size(self) -> int:
        return self.tensor_parallel_size * self.pipeline_parallel_size * self.data_parallel_size


class ParallelState:
    """Global parallel state manager.

    Singleton class that manages distributed process groups
    and parallelism configuration.
    """

    _instance: Optional["ParallelState"] = None

    def __init__(self):
        self._initialized = False
        self._tensor_parallel_group = None
        self._pipeline_parallel_group = None
        self._data_parallel_group = None

        self._tensor_parallel_size = 1
        self._pipeline_parallel_size = 1
        self._data_parallel_size = 1

        self._tensor_parallel_rank = 0
        self._pipeline_parallel_rank = 0
        self._data_parallel_rank = 0

    @classmethod
    def get_instance(cls) -> "ParallelState":
        """Get the singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize(
        self,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        backend: str = "nccl",
    ) -> None:
        """Initialize parallel state.

        Args:
            tensor_parallel_size: Tensor parallelism size.
            pipeline_parallel_size: Pipeline parallelism size.
            backend: Distributed backend.
        """
        if self._initialized:
            return

        self._tensor_parallel_size = tensor_parallel_size
        self._pipeline_parallel_size = pipeline_parallel_size

        if tensor_parallel_size == 1 and pipeline_parallel_size == 1:
            # No parallelism needed
            self._initialized = True
            logger.info("Parallel state initialized (single GPU mode)")
            return

        # Initialize process group
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)

        world_size = dist.get_world_size()
        rank = dist.get_rank()

        # Validate world size
        required_size = tensor_parallel_size * pipeline_parallel_size
        if world_size != required_size:
            raise ValueError(
                f"World size {world_size} does not match "
                f"TP={tensor_parallel_size} * PP={pipeline_parallel_size}"
            )

        # Create tensor parallel groups
        # Each group contains ranks that work on the same pipeline stage
        num_tp_groups = pipeline_parallel_size
        for i in range(num_tp_groups):
            ranks = list(range(i * tensor_parallel_size, (i + 1) * tensor_parallel_size))
            group = dist.new_group(ranks)
            if rank in ranks:
                self._tensor_parallel_group = group
                self._tensor_parallel_rank = ranks.index(rank)

        # Create pipeline parallel groups
        # Each group contains ranks that work on different pipeline stages
        num_pp_groups = tensor_parallel_size
        for i in range(num_pp_groups):
            ranks = [i + j * tensor_parallel_size for j in range(pipeline_parallel_size)]
            group = dist.new_group(ranks)
            if rank in ranks:
                self._pipeline_parallel_group = group
                self._pipeline_parallel_rank = ranks.index(rank)

        self._initialized = True
        logger.info(
            f"Parallel state initialized: TP rank {self._tensor_parallel_rank}/{tensor_parallel_size}, "
            f"PP rank {self._pipeline_parallel_rank}/{pipeline_parallel_size}"
        )

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def tensor_parallel_size(self) -> int:
        return self._tensor_parallel_size

    @property
    def pipeline_parallel_size(self) -> int:
        return self._pipeline_parallel_size

    @property
    def tensor_parallel_rank(self) -> int:
        return self._tensor_parallel_rank

    @property
    def pipeline_parallel_rank(self) -> int:
        return self._pipeline_parallel_rank

    @property
    def tensor_parallel_group(self):
        return self._tensor_parallel_group

    @property
    def pipeline_parallel_group(self):
        return self._pipeline_parallel_group

    def destroy(self) -> None:
        """Destroy parallel state."""
        if dist.is_initialized():
            dist.destroy_process_group()
        self._initialized = False
        self._tensor_parallel_group = None
        self._pipeline_parallel_group = None


# Global functions for convenience
def initialize_parallel_state(
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    backend: str = "nccl",
) -> None:
    """Initialize parallel state."""
    ParallelState.get_instance().initialize(
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        backend=backend,
    )


def get_tensor_parallel_rank() -> int:
    """Get tensor parallel rank."""
    return ParallelState.get_instance().tensor_parallel_rank


def get_tensor_parallel_world_size() -> int:
    """Get tensor parallel world size."""
    return ParallelState.get_instance().tensor_parallel_size


def get_pipeline_parallel_rank() -> int:
    """Get pipeline parallel rank."""
    return ParallelState.get_instance().pipeline_parallel_rank


def get_pipeline_parallel_world_size() -> int:
    """Get pipeline parallel world size."""
    return ParallelState.get_instance().pipeline_parallel_size


def get_tensor_parallel_group():
    """Get tensor parallel process group."""
    return ParallelState.get_instance().tensor_parallel_group


def get_pipeline_parallel_group():
    """Get pipeline parallel process group."""
    return ParallelState.get_instance().pipeline_parallel_group
