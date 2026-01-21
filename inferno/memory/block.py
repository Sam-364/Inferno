"""Block abstractions for PagedAttention.

This module defines the core data structures for managing KV cache
memory in a paged fashion, similar to virtual memory in operating systems.
"""

from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Optional, List, Set, Dict


class BlockStatus(IntEnum):
    """Status of a physical block."""

    FREE = auto()  # Block is available for allocation
    ALLOCATED = auto()  # Block is allocated to a sequence
    CACHED = auto()  # Block is cached (for prefix caching)


class DeviceType(IntEnum):
    """Device where block is stored."""

    GPU = auto()
    CPU = auto()


@dataclass
class PhysicalBlock:
    """A physical block in the KV cache.

    Physical blocks are the actual memory storage units. They have a fixed
    size (number of token slots) and can be shared between multiple sequences
    via reference counting (for copy-on-write semantics).

    Attributes:
        block_id: Unique identifier for this block.
        device: Device where this block is stored (GPU/CPU).
        block_size: Number of tokens this block can hold.
        ref_count: Number of sequences referencing this block.
        status: Current status of the block.
        computed: Whether KV cache has been computed for all slots.
        num_tokens: Number of tokens currently stored.
        token_ids: Token IDs stored in this block (for prefix caching).
    """

    block_id: int
    device: DeviceType
    block_size: int = 16
    ref_count: int = 0
    status: BlockStatus = BlockStatus.FREE
    computed: bool = False
    num_tokens: int = 0
    token_ids: Optional[List[int]] = None

    def __post_init__(self):
        if self.token_ids is None:
            self.token_ids = []

    def is_free(self) -> bool:
        """Check if block is free."""
        return self.status == BlockStatus.FREE

    def is_full(self) -> bool:
        """Check if block is full."""
        return self.num_tokens >= self.block_size

    def can_append(self) -> bool:
        """Check if more tokens can be appended."""
        return self.num_tokens < self.block_size

    def increment_ref(self) -> None:
        """Increment reference count."""
        self.ref_count += 1
        if self.status == BlockStatus.FREE:
            self.status = BlockStatus.ALLOCATED

    def decrement_ref(self) -> int:
        """Decrement reference count and return new count."""
        self.ref_count = max(0, self.ref_count - 1)
        if self.ref_count == 0 and self.status == BlockStatus.ALLOCATED:
            self.status = BlockStatus.FREE
            self.computed = False
            self.num_tokens = 0
            self.token_ids = []
        return self.ref_count

    def append_token(self, token_id: int) -> bool:
        """Append a token to this block.

        Returns:
            True if token was appended, False if block is full.
        """
        if self.is_full():
            return False
        self.token_ids.append(token_id)
        self.num_tokens += 1
        return True

    def get_hash_key(self) -> Optional[tuple]:
        """Get hash key for prefix caching.

        Returns tuple of token IDs if block is full, None otherwise.
        Only full blocks can be cached.
        """
        if not self.is_full():
            return None
        return tuple(self.token_ids)

    def copy_from(self, other: "PhysicalBlock") -> None:
        """Copy content from another block."""
        self.num_tokens = other.num_tokens
        self.token_ids = other.token_ids.copy() if other.token_ids else []
        self.computed = other.computed

    def __hash__(self) -> int:
        return hash(self.block_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhysicalBlock):
            return False
        return self.block_id == other.block_id and self.device == other.device


@dataclass
class LogicalBlock:
    """A logical block representing part of a sequence's KV cache.

    Logical blocks are the sequence's view of memory. They map to
    physical blocks, and multiple logical blocks can map to the same
    physical block (for shared prefixes or beam search).

    Attributes:
        block_number: Logical block number within the sequence.
        physical_block: The physical block this maps to.
        num_tokens: Number of tokens in this logical block.
    """

    block_number: int
    physical_block: Optional[PhysicalBlock] = None
    num_tokens: int = 0

    def is_allocated(self) -> bool:
        """Check if this logical block has a physical block."""
        return self.physical_block is not None

    def get_physical_block_id(self) -> Optional[int]:
        """Get the physical block ID."""
        if self.physical_block is None:
            return None
        return self.physical_block.block_id

    def is_full(self, block_size: int) -> bool:
        """Check if this block is full."""
        return self.num_tokens >= block_size


@dataclass
class BlockTable:
    """Mapping from logical to physical blocks for a sequence.

    This is the core data structure that enables PagedAttention.
    Each sequence has a block table that maps its logical blocks
    to physical blocks in the KV cache.

    Attributes:
        seq_id: Sequence ID this table belongs to.
        block_size: Number of tokens per block.
        blocks: List of logical blocks.
    """

    seq_id: int
    block_size: int = 16
    blocks: List[LogicalBlock] = field(default_factory=list)

    def __post_init__(self):
        if not self.blocks:
            self.blocks = []

    def get_num_blocks(self) -> int:
        """Get number of logical blocks."""
        return len(self.blocks)

    def get_num_allocated_blocks(self) -> int:
        """Get number of blocks with physical allocation."""
        return sum(1 for b in self.blocks if b.is_allocated())

    def get_physical_block_ids(self) -> List[int]:
        """Get list of physical block IDs."""
        return [
            b.physical_block.block_id
            for b in self.blocks
            if b.physical_block is not None
        ]

    def get_total_tokens(self) -> int:
        """Get total tokens across all blocks."""
        return sum(b.num_tokens for b in self.blocks)

    def append_block(self, physical_block: PhysicalBlock) -> LogicalBlock:
        """Append a new logical block mapped to a physical block."""
        block_number = len(self.blocks)
        logical_block = LogicalBlock(
            block_number=block_number,
            physical_block=physical_block,
        )
        self.blocks.append(logical_block)
        physical_block.increment_ref()
        return logical_block

    def get_last_block(self) -> Optional[LogicalBlock]:
        """Get the last logical block."""
        if not self.blocks:
            return None
        return self.blocks[-1]

    def is_last_block_full(self) -> bool:
        """Check if the last block is full."""
        last_block = self.get_last_block()
        if last_block is None:
            return True  # No blocks, so need to allocate
        return last_block.is_full(self.block_size)

    def get_num_free_slots(self) -> int:
        """Get number of free slots in the last block."""
        last_block = self.get_last_block()
        if last_block is None:
            return 0
        return self.block_size - last_block.num_tokens

    def append_token(self, token_id: int) -> bool:
        """Append a token to the last block.

        Returns:
            True if successful, False if last block is full or no blocks.
        """
        last_block = self.get_last_block()
        if last_block is None or last_block.is_full(self.block_size):
            return False

        last_block.num_tokens += 1
        if last_block.physical_block:
            last_block.physical_block.append_token(token_id)
        return True

    def fork(self, new_seq_id: int) -> "BlockTable":
        """Fork this block table for beam search.

        Creates a new block table that shares physical blocks with this one.
        Physical blocks have their reference counts incremented.
        """
        new_table = BlockTable(
            seq_id=new_seq_id,
            block_size=self.block_size,
        )

        for logical_block in self.blocks:
            new_logical = LogicalBlock(
                block_number=logical_block.block_number,
                physical_block=logical_block.physical_block,
                num_tokens=logical_block.num_tokens,
            )
            if logical_block.physical_block:
                logical_block.physical_block.increment_ref()
            new_table.blocks.append(new_logical)

        return new_table

    def free_all(self) -> List[PhysicalBlock]:
        """Free all blocks and return those with zero ref count."""
        freed = []
        for logical_block in self.blocks:
            if logical_block.physical_block:
                ref_count = logical_block.physical_block.decrement_ref()
                if ref_count == 0:
                    freed.append(logical_block.physical_block)
                logical_block.physical_block = None
        self.blocks = []
        return freed


@dataclass
class BlockTableManager:
    """Manages block tables for all sequences.

    Provides utilities for managing the collection of block tables
    across all active sequences.
    """

    block_size: int = 16
    tables: Dict[int, BlockTable] = field(default_factory=dict)

    def create_table(self, seq_id: int) -> BlockTable:
        """Create a new block table for a sequence."""
        table = BlockTable(seq_id=seq_id, block_size=self.block_size)
        self.tables[seq_id] = table
        return table

    def get_table(self, seq_id: int) -> Optional[BlockTable]:
        """Get block table for a sequence."""
        return self.tables.get(seq_id)

    def remove_table(self, seq_id: int) -> Optional[BlockTable]:
        """Remove and return block table for a sequence."""
        return self.tables.pop(seq_id, None)

    def fork_table(self, src_seq_id: int, dst_seq_id: int) -> Optional[BlockTable]:
        """Fork a block table from source to destination."""
        src_table = self.tables.get(src_seq_id)
        if src_table is None:
            return None
        new_table = src_table.fork(dst_seq_id)
        self.tables[dst_seq_id] = new_table
        return new_table
