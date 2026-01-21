"""Block manager for PagedAttention.

This module implements the core PagedAttention memory management,
coordinating block allocation, copy-on-write, and swapping between
GPU and CPU memory.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Set, Tuple, Deque
from collections import deque
from enum import Enum, auto

from inferno.memory.block import (
    PhysicalBlock,
    BlockTable,
    DeviceType,
    BlockStatus,
)
from inferno.memory.allocator import (
    GPUBlockAllocator,
    CPUBlockAllocator,
)
from inferno.core.request import Sequence, SequenceGroup, SequenceStatus
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class AllocStatus(Enum):
    """Status of memory allocation attempt."""

    OK = auto()  # Allocation successful
    LATER = auto()  # Not enough memory now, may be available later
    NEVER = auto()  # Request can never be satisfied
    NOTHING = auto()  # Nothing to allocate


@dataclass
class BlockSpaceManagerConfig:
    """Configuration for BlockSpaceManager."""

    block_size: int = 16
    num_gpu_blocks: int = 0
    num_cpu_blocks: int = 0
    watermark: float = 0.01  # Minimum free blocks ratio
    sliding_window: Optional[int] = None
    enable_caching: bool = True


class BlockSpaceManager:
    """Manages block allocation for PagedAttention.

    This is the core component that implements PagedAttention memory
    management. It handles:
    - Allocation of physical blocks for sequences
    - Copy-on-write for beam search
    - Swapping between GPU and CPU
    - Block table management

    Attributes:
        block_size: Number of tokens per block.
        num_gpu_blocks: Total GPU blocks.
        num_cpu_blocks: Total CPU blocks.
        gpu_allocator: GPU block allocator.
        cpu_allocator: CPU block allocator.
        block_tables: Block tables for each sequence.
    """

    def __init__(
        self,
        block_size: int = 16,
        num_gpu_blocks: int = 0,
        num_cpu_blocks: int = 0,
        watermark: float = 0.01,
        sliding_window: Optional[int] = None,
        enable_caching: bool = True,
    ):
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks
        self.watermark = watermark
        self.sliding_window = sliding_window
        self.enable_caching = enable_caching

        # Calculate watermark blocks
        self.watermark_blocks = int(watermark * num_gpu_blocks)

        # Initialize allocators
        self.gpu_allocator = GPUBlockAllocator(
            num_blocks=num_gpu_blocks,
            block_size=block_size,
        )
        self.cpu_allocator = CPUBlockAllocator(
            num_blocks=num_cpu_blocks,
            block_size=block_size,
        )

        # Block tables for each sequence
        self.block_tables: Dict[int, BlockTable] = {}

        # Cross-block copy-on-write tracking
        # Maps (src_block_id) -> set of dst_block_ids that share content
        self.cow_mapping: Dict[int, Set[int]] = {}

        # For swapping
        self.swapped_seq_ids: Set[int] = set()

        logger.info(
            f"Initialized BlockSpaceManager: "
            f"gpu_blocks={num_gpu_blocks}, cpu_blocks={num_cpu_blocks}, "
            f"block_size={block_size}, watermark={self.watermark_blocks}"
        )

    def can_allocate(self, seq_group: SequenceGroup) -> AllocStatus:
        """Check if blocks can be allocated for a sequence group.

        Args:
            seq_group: Sequence group requesting allocation.

        Returns:
            AllocStatus indicating whether allocation is possible.
        """
        # Calculate required blocks
        num_required_blocks = self._get_num_required_blocks(seq_group)

        if num_required_blocks == 0:
            return AllocStatus.NOTHING

        # Check if we have enough free blocks
        num_free_blocks = self.gpu_allocator.get_num_free_blocks()

        # Reserve watermark blocks
        available_blocks = num_free_blocks - self.watermark_blocks

        if available_blocks >= num_required_blocks:
            return AllocStatus.OK

        # Check if request could ever be satisfied
        total_blocks = self.gpu_allocator.get_num_total_blocks()
        if num_required_blocks > total_blocks - self.watermark_blocks:
            return AllocStatus.NEVER

        return AllocStatus.LATER

    def _get_num_required_blocks(self, seq_group: SequenceGroup) -> int:
        """Calculate number of blocks required for a sequence group."""
        # For new sequences, calculate based on prompt length
        if seq_group.is_prompt:
            prompt_len = seq_group.sequences[0].get_prompt_len()
            num_blocks = (prompt_len + self.block_size - 1) // self.block_size
            return num_blocks

        # For running sequences, we may need one additional block
        # for the new token(s)
        total_new_blocks = 0
        for seq in seq_group.get_unfinished_seqs():
            block_table = self.block_tables.get(seq.seq_id)
            if block_table is None:
                continue

            # Check if last block has room
            if block_table.is_last_block_full():
                total_new_blocks += 1

        return total_new_blocks

    def allocate(self, seq_group: SequenceGroup) -> None:
        """Allocate blocks for a sequence group.

        Args:
            seq_group: Sequence group to allocate for.

        Raises:
            ValueError: If allocation fails.
        """
        # For prompt sequences
        for seq in seq_group.sequences:
            self._allocate_sequence(seq)

    def _allocate_sequence(self, seq: Sequence) -> None:
        """Allocate blocks for a single sequence."""
        seq_len = seq.get_len()
        num_blocks = (seq_len + self.block_size - 1) // self.block_size

        # Create block table
        block_table = BlockTable(seq_id=seq.seq_id, block_size=self.block_size)

        for i in range(num_blocks):
            block = self.gpu_allocator.allocate()
            if block is None:
                # Rollback
                for logical_block in block_table.blocks:
                    if logical_block.physical_block:
                        self.gpu_allocator.free(logical_block.physical_block)
                raise ValueError(
                    f"Failed to allocate block {i}/{num_blocks} for seq {seq.seq_id}"
                )

            # Calculate tokens in this block
            start_token = i * self.block_size
            end_token = min((i + 1) * self.block_size, seq_len)
            num_tokens = end_token - start_token

            # Store token IDs for prefix caching
            token_ids = seq.get_token_ids()[start_token:end_token]
            block.token_ids = token_ids
            block.num_tokens = num_tokens

            logical_block = block_table.append_block(block)
            logical_block.num_tokens = num_tokens

        self.block_tables[seq.seq_id] = block_table
        logger.debug(
            f"Allocated {num_blocks} blocks for seq {seq.seq_id} "
            f"(len={seq_len})"
        )

    def can_append_slot(self, seq_group: SequenceGroup) -> bool:
        """Check if we can append a slot for decode.

        Returns True if all sequences have room for a new token,
        or we can allocate new blocks.
        """
        num_free = self.gpu_allocator.get_num_free_blocks()
        num_needed = 0

        for seq in seq_group.get_unfinished_seqs():
            block_table = self.block_tables.get(seq.seq_id)
            if block_table is None:
                return False
            if block_table.is_last_block_full():
                num_needed += 1

        # Check with watermark
        return (num_free - self.watermark_blocks) >= num_needed

    def append_slot(
        self,
        seq: Sequence,
        token_id: int,
    ) -> Optional[Tuple[int, int]]:
        """Append a slot for a new token.

        Returns:
            (src_block, dst_block) if copy-on-write needed, None otherwise.
        """
        block_table = self.block_tables.get(seq.seq_id)
        if block_table is None:
            raise ValueError(f"No block table for seq {seq.seq_id}")

        # Check if we need a new block
        if block_table.is_last_block_full():
            # Allocate new block
            new_block = self.gpu_allocator.allocate()
            if new_block is None:
                raise ValueError(f"Failed to allocate block for seq {seq.seq_id}")

            block_table.append_block(new_block)
            new_block.append_token(token_id)
            block_table.blocks[-1].num_tokens = 1
            return None

        # Append to existing block
        last_logical = block_table.get_last_block()
        last_physical = last_logical.physical_block

        # Check for copy-on-write
        if last_physical.ref_count > 1:
            # Need to copy before writing
            new_block = self.gpu_allocator.allocate()
            if new_block is None:
                raise ValueError(f"Failed to allocate CoW block for seq {seq.seq_id}")

            # Copy content
            new_block.copy_from(last_physical)
            new_block.append_token(token_id)

            # Update references
            last_physical.decrement_ref()
            new_block.ref_count = 1
            last_logical.physical_block = new_block
            last_logical.num_tokens += 1

            return (last_physical.block_id, new_block.block_id)

        # Simple append
        last_physical.append_token(token_id)
        last_logical.num_tokens += 1
        return None

    def fork(self, parent_seq: Sequence, child_seq: Sequence) -> None:
        """Fork a sequence (for beam search).

        The child shares blocks with parent via copy-on-write.
        """
        parent_table = self.block_tables.get(parent_seq.seq_id)
        if parent_table is None:
            raise ValueError(f"No block table for parent seq {parent_seq.seq_id}")

        # Fork the block table (increments ref counts)
        child_table = parent_table.fork(child_seq.seq_id)
        self.block_tables[child_seq.seq_id] = child_table

        logger.debug(
            f"Forked seq {parent_seq.seq_id} -> {child_seq.seq_id}"
        )

    def free(self, seq: Sequence) -> List[int]:
        """Free all blocks for a sequence.

        Returns:
            List of freed block IDs (for KV cache invalidation).
        """
        block_table = self.block_tables.pop(seq.seq_id, None)
        if block_table is None:
            return []

        freed_block_ids = []
        for logical_block in block_table.blocks:
            if logical_block.physical_block:
                block_id = logical_block.physical_block.block_id
                # Track block for invalidation if ref_count will become 0
                if logical_block.physical_block.ref_count <= 1:
                    freed_block_ids.append(block_id)
                self.gpu_allocator.free(logical_block.physical_block)

        logger.debug(f"Freed blocks for seq {seq.seq_id}: {freed_block_ids}")
        return freed_block_ids

    def free_seq_group(self, seq_group: SequenceGroup) -> List[int]:
        """Free all blocks for a sequence group.

        Returns:
            List of all freed block IDs (for KV cache invalidation).
        """
        all_freed = []
        for seq in seq_group.sequences:
            freed = self.free(seq)
            all_freed.extend(freed)
        return all_freed

    def get_block_table_ids(self, seq_id: int) -> List[int]:
        """Get physical block IDs for a sequence."""
        block_table = self.block_tables.get(seq_id)
        if block_table is None:
            return []
        return block_table.get_physical_block_ids()

    def get_num_free_gpu_blocks(self) -> int:
        """Get number of free GPU blocks."""
        return self.gpu_allocator.get_num_free_blocks()

    def get_num_free_cpu_blocks(self) -> int:
        """Get number of free CPU blocks."""
        return self.cpu_allocator.get_num_free_blocks()

    # Swapping operations

    def can_swap_in(self, seq_group: SequenceGroup) -> bool:
        """Check if a swapped-out sequence group can be swapped in."""
        # Calculate blocks needed
        num_blocks = 0
        for seq in seq_group.sequences:
            if seq.seq_id in self.swapped_seq_ids:
                # Count CPU blocks that need to come back
                # For simplicity, assume same number of blocks
                num_blocks += seq.logical_token_blocks

        num_free = self.gpu_allocator.get_num_free_blocks()
        return (num_free - self.watermark_blocks) >= num_blocks

    def swap_in(self, seq_group: SequenceGroup) -> Dict[int, int]:
        """Swap in a sequence group from CPU to GPU.

        Returns:
            Mapping from CPU block IDs to GPU block IDs.
        """
        swap_mapping: Dict[int, int] = {}

        for seq in seq_group.sequences:
            if seq.seq_id not in self.swapped_seq_ids:
                continue

            block_table = self.block_tables.get(seq.seq_id)
            if block_table is None:
                continue

            for logical_block in block_table.blocks:
                cpu_block = logical_block.physical_block
                if cpu_block is None or cpu_block.device != DeviceType.CPU:
                    continue

                # Allocate GPU block
                gpu_block = self.gpu_allocator.allocate()
                if gpu_block is None:
                    raise ValueError("Failed to allocate GPU block for swap-in")

                # Copy metadata
                gpu_block.copy_from(cpu_block)

                # Update mapping
                swap_mapping[cpu_block.block_id] = gpu_block.block_id

                # Update block table
                logical_block.physical_block = gpu_block

                # Free CPU block
                self.cpu_allocator.free(cpu_block)

            self.swapped_seq_ids.discard(seq.seq_id)

        return swap_mapping

    def can_swap_out(self, seq_group: SequenceGroup) -> bool:
        """Check if a sequence group can be swapped out."""
        # Calculate blocks to swap
        num_blocks = 0
        for seq in seq_group.sequences:
            block_table = self.block_tables.get(seq.seq_id)
            if block_table:
                num_blocks += block_table.get_num_allocated_blocks()

        num_free_cpu = self.cpu_allocator.get_num_free_blocks()
        return num_free_cpu >= num_blocks

    def swap_out(self, seq_group: SequenceGroup) -> Dict[int, int]:
        """Swap out a sequence group from GPU to CPU.

        Returns:
            Mapping from GPU block IDs to CPU block IDs.
        """
        swap_mapping: Dict[int, int] = {}

        for seq in seq_group.sequences:
            block_table = self.block_tables.get(seq.seq_id)
            if block_table is None:
                continue

            for logical_block in block_table.blocks:
                gpu_block = logical_block.physical_block
                if gpu_block is None or gpu_block.device != DeviceType.GPU:
                    continue

                # Allocate CPU block
                cpu_block = self.cpu_allocator.allocate()
                if cpu_block is None:
                    raise ValueError("Failed to allocate CPU block for swap-out")

                # Copy metadata
                cpu_block.copy_from(gpu_block)

                # Update mapping
                swap_mapping[gpu_block.block_id] = cpu_block.block_id

                # Update block table
                logical_block.physical_block = cpu_block

                # Free GPU block
                self.gpu_allocator.free(gpu_block)

            self.swapped_seq_ids.add(seq.seq_id)

        return swap_mapping

    def get_common_prefix_blocks(
        self,
        seq_group: SequenceGroup,
    ) -> List[int]:
        """Get block IDs that form a common prefix across sequences."""
        if len(seq_group.sequences) <= 1:
            return []

        # Get block tables for all sequences
        tables = []
        for seq in seq_group.sequences:
            table = self.block_tables.get(seq.seq_id)
            if table:
                tables.append(table)

        if len(tables) <= 1:
            return []

        # Find common prefix blocks
        min_blocks = min(t.get_num_blocks() for t in tables)
        common_blocks = []

        for i in range(min_blocks):
            block_ids = set()
            for table in tables:
                if table.blocks[i].physical_block:
                    block_ids.add(table.blocks[i].physical_block.block_id)

            # If all sequences share the same block, it's a common prefix
            if len(block_ids) == 1:
                common_blocks.extend(block_ids)
            else:
                break

        return common_blocks


# Alias for backwards compatibility
BlockManager = BlockSpaceManager
