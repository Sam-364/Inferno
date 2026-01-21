"""Prefix cache manager.

This module provides the high-level interface for prefix caching,
combining the radix tree data structure with eviction strategies
to efficiently manage KV cache reuse across requests.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, Set, Any
import hashlib

from inferno.cache.radix_tree import RadixTree, RadixNode
from inferno.cache.evictor import LRUEvictor, Evictor
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PrefixCacheEntry:
    """Entry in the prefix cache."""

    token_ids: Tuple[int, ...]
    block_ids: List[int]
    node: Optional[RadixNode] = None
    ref_count: int = 0

    def get_hash(self) -> str:
        """Get hash key for this entry."""
        return hashlib.sha256(str(self.token_ids).encode()).hexdigest()[:16]


class PrefixCacheManager:
    """Manager for prefix caching.

    Coordinates between the radix tree (for prefix matching),
    eviction policy, and block allocation to efficiently
    cache and reuse KV cache blocks across requests.

    Features:
    - Automatic prefix matching on new requests
    - Reference counting for active uses
    - LRU eviction when memory pressure
    - Statistics tracking
    """

    def __init__(
        self,
        block_size: int = 16,
        max_cached_blocks: Optional[int] = None,
        evictor: Optional[Evictor] = None,
    ):
        """Initialize prefix cache manager.

        Args:
            block_size: Number of tokens per block.
            max_cached_blocks: Maximum blocks to cache (None = unlimited).
            evictor: Eviction strategy (default: LRU).
        """
        self.block_size = block_size
        self.max_cached_blocks = max_cached_blocks
        self.evictor = evictor or LRUEvictor()

        # Radix tree for prefix matching
        self.tree = RadixTree(block_size=block_size)

        # Hash-based index for exact matching
        self._hash_index: Dict[str, PrefixCacheEntry] = {}

        # Active references (seq_id -> node)
        self._active_refs: Dict[int, RadixNode] = {}

        # Statistics
        self.stats = {
            "hits": 0,
            "misses": 0,
            "insertions": 0,
            "evictions": 0,
            "total_tokens_cached": 0,
        }

    def match_prefix(
        self,
        token_ids: List[int],
    ) -> Tuple[List[int], int]:
        """Find matching prefix in cache.

        Args:
            token_ids: Token IDs to match.

        Returns:
            Tuple of (matched_block_ids, num_matched_tokens).
        """
        if not token_ids:
            return [], 0

        block_ids, num_tokens, node = self.tree.match_prefix(token_ids)

        if num_tokens > 0:
            self.stats["hits"] += 1
            logger.debug(
                f"Cache hit: {num_tokens} tokens, {len(block_ids)} blocks"
            )
        else:
            self.stats["misses"] += 1

        return block_ids, num_tokens

    def add_sequence(
        self,
        seq_id: int,
        token_ids: List[int],
        block_ids: List[int],
    ) -> None:
        """Add a completed sequence to the cache.

        Args:
            seq_id: Sequence ID.
            token_ids: Token IDs of the sequence.
            block_ids: Physical block IDs for KV cache.
        """
        if not token_ids or not block_ids:
            return

        # Check if we need to evict
        if self.max_cached_blocks is not None:
            current_blocks = self.tree.num_blocks_cached
            new_blocks = len(block_ids)

            if current_blocks + new_blocks > self.max_cached_blocks:
                # Evict enough blocks
                to_evict = current_blocks + new_blocks - self.max_cached_blocks
                self._evict_blocks(to_evict)

        # Insert into radix tree
        node = self.tree.insert(token_ids, block_ids)

        # Add to evictor
        cache_key = self._make_key(token_ids)
        self.evictor.add(cache_key, block_ids, len(token_ids))

        # Add to hash index
        entry = PrefixCacheEntry(
            token_ids=tuple(token_ids),
            block_ids=block_ids,
            node=node,
        )
        hash_key = entry.get_hash()
        self._hash_index[hash_key] = entry

        self.stats["insertions"] += 1
        self.stats["total_tokens_cached"] += len(token_ids)

        logger.debug(
            f"Added sequence to cache: {len(token_ids)} tokens, "
            f"{len(block_ids)} blocks"
        )

    def acquire_ref(
        self,
        seq_id: int,
        token_ids: List[int],
    ) -> Tuple[List[int], int]:
        """Acquire a reference to cached prefix.

        Increments reference count to prevent eviction while in use.

        Args:
            seq_id: Sequence ID acquiring the reference.
            token_ids: Token IDs to match.

        Returns:
            Tuple of (matched_block_ids, num_matched_tokens).
        """
        block_ids, num_tokens, node = self.tree.match_prefix(token_ids)

        if node and num_tokens > 0:
            self.tree.increment_ref(node)
            self._active_refs[seq_id] = node

        return block_ids, num_tokens

    def release_ref(self, seq_id: int) -> None:
        """Release a reference to cached prefix.

        Args:
            seq_id: Sequence ID releasing the reference.
        """
        node = self._active_refs.pop(seq_id, None)
        if node:
            self.tree.decrement_ref(node)

    def _evict_blocks(self, num_blocks: int) -> List[int]:
        """Evict blocks to free space.

        Args:
            num_blocks: Number of blocks to free.

        Returns:
            List of freed block IDs.
        """
        freed_blocks = []

        # Get evictable nodes from tree
        evictable_nodes = self.tree.get_evictable_nodes()

        for node in evictable_nodes:
            if len(freed_blocks) >= num_blocks:
                break

            blocks = self.tree.evict_node(node)
            freed_blocks.extend(blocks)
            self.stats["evictions"] += 1

        # Also evict from LRU cache
        evicted = self.evictor.evict(num_blocks - len(freed_blocks))
        for key, blocks in evicted:
            freed_blocks.extend(blocks)

        logger.debug(
            f"Evicted {len(freed_blocks)} blocks"
        )
        return freed_blocks

    def _make_key(self, token_ids: List[int]) -> Tuple[int, ...]:
        """Create cache key from token IDs."""
        return tuple(token_ids)

    def get_cached_block_ids(
        self,
        token_ids: List[int],
    ) -> Optional[List[int]]:
        """Get cached block IDs for exact token sequence.

        Args:
            token_ids: Token IDs to look up.

        Returns:
            Block IDs if found, None otherwise.
        """
        entry = PrefixCacheEntry(token_ids=tuple(token_ids), block_ids=[])
        hash_key = entry.get_hash()

        cached = self._hash_index.get(hash_key)
        if cached and cached.token_ids == tuple(token_ids):
            self.evictor.touch(self._make_key(token_ids))
            return cached.block_ids

        return None

    def remove_sequence(self, seq_id: int) -> None:
        """Remove a sequence from active tracking.

        Args:
            seq_id: Sequence ID to remove.
        """
        self.release_ref(seq_id)

    def clear(self) -> List[int]:
        """Clear all cached entries.

        Returns:
            List of all freed block IDs.
        """
        all_blocks = self.tree.clear()
        self.evictor.clear()
        self._hash_index.clear()
        self._active_refs.clear()

        self.stats = {
            "hits": 0,
            "misses": 0,
            "insertions": 0,
            "evictions": 0,
            "total_tokens_cached": 0,
        }

        return all_blocks

    def get_statistics(self) -> Dict:
        """Get cache statistics."""
        tree_stats = self.tree.get_statistics()
        hit_rate = (
            self.stats["hits"] / max(1, self.stats["hits"] + self.stats["misses"])
        )

        return {
            **self.stats,
            **tree_stats,
            "hit_rate": hit_rate,
            "num_active_refs": len(self._active_refs),
            "evictor_blocks": self.evictor.get_num_cached_blocks(),
        }

    @property
    def num_cached_blocks(self) -> int:
        """Get number of cached blocks."""
        return self.tree.num_blocks_cached

    @property
    def num_cached_tokens(self) -> int:
        """Get number of cached tokens."""
        return self.stats["total_tokens_cached"]


class PrefixCacheConfig:
    """Configuration for prefix cache."""

    def __init__(
        self,
        enable: bool = True,
        max_cached_blocks: Optional[int] = None,
        eviction_policy: str = "lru",
        block_size: int = 16,
    ):
        """Initialize prefix cache config.

        Args:
            enable: Whether prefix caching is enabled.
            max_cached_blocks: Maximum blocks to cache.
            eviction_policy: Eviction policy ("lru", "lfu", "fifo").
            block_size: Tokens per block.
        """
        self.enable = enable
        self.max_cached_blocks = max_cached_blocks
        self.eviction_policy = eviction_policy
        self.block_size = block_size

    def create_manager(self) -> Optional[PrefixCacheManager]:
        """Create a prefix cache manager from this config."""
        if not self.enable:
            return None

        from inferno.cache.evictor import LRUEvictor, LFUEvictor, FIFOEvictor

        evictors = {
            "lru": LRUEvictor,
            "lfu": LFUEvictor,
            "fifo": FIFOEvictor,
        }

        evictor_cls = evictors.get(self.eviction_policy.lower(), LRUEvictor)

        return PrefixCacheManager(
            block_size=self.block_size,
            max_cached_blocks=self.max_cached_blocks,
            evictor=evictor_cls(),
        )
