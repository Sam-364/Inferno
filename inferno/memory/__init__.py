"""Memory management module for Inferno.

Implements PagedAttention-style memory management with:
- Block-based KV cache allocation
- Copy-on-write for beam search
- CPU swap space for memory pressure
"""

from inferno.memory.block import (
    BlockStatus,
    PhysicalBlock,
    LogicalBlock,
    BlockTable,
)
from inferno.memory.allocator import (
    BlockAllocator,
    GPUBlockAllocator,
    CPUBlockAllocator,
)
from inferno.memory.block_manager import BlockManager
from inferno.memory.kv_cache import KVCacheManager

__all__ = [
    "BlockStatus",
    "PhysicalBlock",
    "LogicalBlock",
    "BlockTable",
    "BlockAllocator",
    "GPUBlockAllocator",
    "CPUBlockAllocator",
    "BlockManager",
    "KVCacheManager",
]
