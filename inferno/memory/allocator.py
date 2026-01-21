"""Block allocators for GPU and CPU memory.

This module implements the block allocation strategy for PagedAttention,
managing pools of physical blocks on both GPU and CPU devices.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Set, Dict, Deque
from collections import deque

from inferno.memory.block import (
    PhysicalBlock,
    BlockStatus,
    DeviceType,
)
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class BlockAllocator(ABC):
    """Abstract base class for block allocators.

    Block allocators manage pools of physical blocks, handling
    allocation, deallocation, and tracking of free blocks.
    """

    @abstractmethod
    def allocate(self) -> Optional[PhysicalBlock]:
        """Allocate a free block.

        Returns:
            PhysicalBlock if available, None otherwise.
        """
        pass

    @abstractmethod
    def free(self, block: PhysicalBlock) -> None:
        """Free a block back to the pool."""
        pass

    @abstractmethod
    def get_num_free_blocks(self) -> int:
        """Get number of free blocks."""
        pass

    @abstractmethod
    def get_num_total_blocks(self) -> int:
        """Get total number of blocks."""
        pass


@dataclass
class GPUBlockAllocator(BlockAllocator):
    """Block allocator for GPU memory.

    Manages a pool of physical blocks on GPU. Uses a simple free list
    for O(1) allocation and deallocation.

    Attributes:
        device_id: CUDA device ID.
        num_blocks: Total number of blocks.
        block_size: Tokens per block.
    """

    device_id: int = 0
    num_blocks: int = 0
    block_size: int = 16
    _blocks: List[PhysicalBlock] = field(default_factory=list, repr=False)
    _free_blocks: Deque[PhysicalBlock] = field(default_factory=deque, repr=False)
    _initialized: bool = field(default=False, repr=False)

    def __post_init__(self):
        if not self._initialized and self.num_blocks > 0:
            self._initialize_blocks()

    def _initialize_blocks(self) -> None:
        """Initialize the block pool."""
        self._blocks = []
        self._free_blocks = deque()

        for i in range(self.num_blocks):
            block = PhysicalBlock(
                block_id=i,
                device=DeviceType.GPU,
                block_size=self.block_size,
                status=BlockStatus.FREE,
            )
            self._blocks.append(block)
            self._free_blocks.append(block)

        self._initialized = True
        logger.info(
            f"Initialized GPU block allocator with {self.num_blocks} blocks "
            f"(device={self.device_id}, block_size={self.block_size})"
        )

    def allocate(self) -> Optional[PhysicalBlock]:
        """Allocate a free block from GPU pool."""
        if not self._free_blocks:
            return None

        block = self._free_blocks.popleft()
        block.status = BlockStatus.ALLOCATED
        block.ref_count = 0  # BlockTable.append_block will increment to 1
        return block

    def free(self, block: PhysicalBlock) -> None:
        """Free a block back to GPU pool."""
        if block.device != DeviceType.GPU:
            raise ValueError("Cannot free non-GPU block to GPU allocator")

        if block.ref_count > 0:
            block.ref_count -= 1

        if block.ref_count == 0:
            block.status = BlockStatus.FREE
            block.computed = False
            block.num_tokens = 0
            block.token_ids = []
            self._free_blocks.append(block)

    def get_num_free_blocks(self) -> int:
        """Get number of free GPU blocks."""
        return len(self._free_blocks)

    def get_num_total_blocks(self) -> int:
        """Get total number of GPU blocks."""
        return self.num_blocks

    def get_block(self, block_id: int) -> Optional[PhysicalBlock]:
        """Get block by ID."""
        if 0 <= block_id < len(self._blocks):
            return self._blocks[block_id]
        return None

    def reset(self) -> None:
        """Reset allocator to initial state."""
        self._free_blocks = deque()
        for block in self._blocks:
            block.status = BlockStatus.FREE
            block.ref_count = 0
            block.computed = False
            block.num_tokens = 0
            block.token_ids = []
            self._free_blocks.append(block)


@dataclass
class CPUBlockAllocator(BlockAllocator):
    """Block allocator for CPU memory (swap space).

    Manages a pool of physical blocks on CPU for swapping when
    GPU memory is under pressure.

    Attributes:
        num_blocks: Total number of blocks.
        block_size: Tokens per block.
    """

    num_blocks: int = 0
    block_size: int = 16
    _blocks: List[PhysicalBlock] = field(default_factory=list, repr=False)
    _free_blocks: Deque[PhysicalBlock] = field(default_factory=deque, repr=False)
    _initialized: bool = field(default=False, repr=False)

    def __post_init__(self):
        if not self._initialized and self.num_blocks > 0:
            self._initialize_blocks()

    def _initialize_blocks(self) -> None:
        """Initialize the block pool."""
        self._blocks = []
        self._free_blocks = deque()

        for i in range(self.num_blocks):
            block = PhysicalBlock(
                block_id=i,
                device=DeviceType.CPU,
                block_size=self.block_size,
                status=BlockStatus.FREE,
            )
            self._blocks.append(block)
            self._free_blocks.append(block)

        self._initialized = True
        logger.info(
            f"Initialized CPU block allocator with {self.num_blocks} blocks "
            f"(block_size={self.block_size})"
        )

    def allocate(self) -> Optional[PhysicalBlock]:
        """Allocate a free block from CPU pool."""
        if not self._free_blocks:
            return None

        block = self._free_blocks.popleft()
        block.status = BlockStatus.ALLOCATED
        block.ref_count = 0  # BlockTable.append_block will increment to 1
        return block

    def free(self, block: PhysicalBlock) -> None:
        """Free a block back to CPU pool."""
        if block.device != DeviceType.CPU:
            raise ValueError("Cannot free non-CPU block to CPU allocator")

        if block.ref_count > 0:
            block.ref_count -= 1

        if block.ref_count == 0:
            block.status = BlockStatus.FREE
            block.computed = False
            block.num_tokens = 0
            block.token_ids = []
            self._free_blocks.append(block)

    def get_num_free_blocks(self) -> int:
        """Get number of free CPU blocks."""
        return len(self._free_blocks)

    def get_num_total_blocks(self) -> int:
        """Get total number of CPU blocks."""
        return self.num_blocks

    def get_block(self, block_id: int) -> Optional[PhysicalBlock]:
        """Get block by ID."""
        if 0 <= block_id < len(self._blocks):
            return self._blocks[block_id]
        return None

    def reset(self) -> None:
        """Reset allocator to initial state."""
        self._free_blocks = deque()
        for block in self._blocks:
            block.status = BlockStatus.FREE
            block.ref_count = 0
            block.computed = False
            block.num_tokens = 0
            block.token_ids = []
            self._free_blocks.append(block)


@dataclass
class UncachedBlockAllocator(BlockAllocator):
    """Simple block allocator without caching.

    Creates new blocks on demand without maintaining a pool.
    Useful for testing and simple use cases.
    """

    device: DeviceType = DeviceType.GPU
    block_size: int = 16
    _next_block_id: int = field(default=0, repr=False)
    _allocated: Dict[int, PhysicalBlock] = field(default_factory=dict, repr=False)

    def allocate(self) -> PhysicalBlock:
        """Allocate a new block."""
        block = PhysicalBlock(
            block_id=self._next_block_id,
            device=self.device,
            block_size=self.block_size,
            status=BlockStatus.ALLOCATED,
            ref_count=1,
        )
        self._allocated[block.block_id] = block
        self._next_block_id += 1
        return block

    def free(self, block: PhysicalBlock) -> None:
        """Free a block."""
        if block.ref_count > 0:
            block.ref_count -= 1

        if block.ref_count == 0:
            block.status = BlockStatus.FREE
            self._allocated.pop(block.block_id, None)

    def get_num_free_blocks(self) -> int:
        """Unlimited free blocks in uncached allocator."""
        return float("inf")

    def get_num_total_blocks(self) -> int:
        """Return number of allocated blocks."""
        return len(self._allocated)
