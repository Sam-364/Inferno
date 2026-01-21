"""Cache eviction strategies.

This module implements various eviction strategies for the prefix cache,
with LRU (Least Recently Used) as the primary strategy.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Set, Tuple, Any
from collections import OrderedDict
import time
import heapq

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class Evictor(ABC):
    """Abstract base class for cache evictors."""

    @abstractmethod
    def add(self, key: Any, block_ids: List[int], num_tokens: int) -> None:
        """Add an entry to the eviction tracker."""
        pass

    @abstractmethod
    def remove(self, key: Any) -> Optional[List[int]]:
        """Remove an entry and return its block IDs."""
        pass

    @abstractmethod
    def touch(self, key: Any) -> None:
        """Mark an entry as recently accessed."""
        pass

    @abstractmethod
    def evict(self, num_blocks: int) -> List[Tuple[Any, List[int]]]:
        """Evict entries to free at least num_blocks blocks.

        Returns:
            List of (key, block_ids) tuples that were evicted.
        """
        pass

    @abstractmethod
    def get_num_cached_blocks(self) -> int:
        """Get total number of cached blocks."""
        pass


@dataclass
class CacheEntry:
    """An entry in the cache."""

    key: Any
    block_ids: List[int]
    num_tokens: int
    last_access_time: float = field(default_factory=time.time)
    ref_count: int = 0

    def touch(self) -> None:
        """Update last access time."""
        self.last_access_time = time.time()

    def num_blocks(self) -> int:
        """Get number of blocks."""
        return len(self.block_ids)


class LRUEvictor(Evictor):
    """LRU (Least Recently Used) eviction strategy.

    Maintains entries in access order using an OrderedDict.
    Oldest entries are evicted first when space is needed.
    """

    def __init__(self):
        # OrderedDict maintains insertion order
        # move_to_end() on access maintains LRU order
        self._cache: OrderedDict[Any, CacheEntry] = OrderedDict()
        self._total_blocks = 0

    def add(
        self,
        key: Any,
        block_ids: List[int],
        num_tokens: int,
    ) -> None:
        """Add an entry to the LRU cache."""
        if key in self._cache:
            # Update existing entry
            old_entry = self._cache[key]
            self._total_blocks -= old_entry.num_blocks()

        entry = CacheEntry(
            key=key,
            block_ids=block_ids,
            num_tokens=num_tokens,
        )
        self._cache[key] = entry
        self._cache.move_to_end(key)  # Most recently used
        self._total_blocks += entry.num_blocks()

        logger.debug(
            f"LRU add: key={key}, blocks={len(block_ids)}, "
            f"total_blocks={self._total_blocks}"
        )

    def remove(self, key: Any) -> Optional[List[int]]:
        """Remove an entry and return its block IDs."""
        entry = self._cache.pop(key, None)
        if entry:
            self._total_blocks -= entry.num_blocks()
            return entry.block_ids
        return None

    def touch(self, key: Any) -> None:
        """Mark an entry as recently accessed."""
        if key in self._cache:
            self._cache[key].touch()
            self._cache.move_to_end(key)

    def evict(self, num_blocks: int) -> List[Tuple[Any, List[int]]]:
        """Evict LRU entries to free at least num_blocks blocks.

        Args:
            num_blocks: Minimum number of blocks to free.

        Returns:
            List of (key, block_ids) tuples that were evicted.
        """
        evicted = []
        freed_blocks = 0

        while freed_blocks < num_blocks and self._cache:
            # Pop from the beginning (least recently used)
            key, entry = self._cache.popitem(last=False)
            evicted.append((key, entry.block_ids))
            freed_blocks += entry.num_blocks()
            self._total_blocks -= entry.num_blocks()

        logger.debug(
            f"LRU evict: requested={num_blocks}, freed={freed_blocks}, "
            f"entries={len(evicted)}"
        )
        return evicted

    def get_num_cached_blocks(self) -> int:
        """Get total number of cached blocks."""
        return self._total_blocks

    def get_num_entries(self) -> int:
        """Get number of cache entries."""
        return len(self._cache)

    def contains(self, key: Any) -> bool:
        """Check if key is in cache."""
        return key in self._cache

    def get_entry(self, key: Any) -> Optional[CacheEntry]:
        """Get cache entry without touching."""
        return self._cache.get(key)

    def clear(self) -> List[Tuple[Any, List[int]]]:
        """Clear all entries and return them."""
        entries = [(k, v.block_ids) for k, v in self._cache.items()]
        self._cache.clear()
        self._total_blocks = 0
        return entries


class LFUEvictor(Evictor):
    """LFU (Least Frequently Used) eviction strategy.

    Tracks access frequency and evicts least frequently accessed entries.
    Uses LRU as tiebreaker for entries with same frequency.
    """

    def __init__(self):
        self._cache: Dict[Any, CacheEntry] = {}
        self._freq_count: Dict[Any, int] = {}
        self._total_blocks = 0

    def add(
        self,
        key: Any,
        block_ids: List[int],
        num_tokens: int,
    ) -> None:
        """Add an entry to the LFU cache."""
        if key in self._cache:
            old_entry = self._cache[key]
            self._total_blocks -= old_entry.num_blocks()

        entry = CacheEntry(
            key=key,
            block_ids=block_ids,
            num_tokens=num_tokens,
        )
        self._cache[key] = entry
        self._freq_count[key] = self._freq_count.get(key, 0) + 1
        self._total_blocks += entry.num_blocks()

    def remove(self, key: Any) -> Optional[List[int]]:
        """Remove an entry and return its block IDs."""
        entry = self._cache.pop(key, None)
        self._freq_count.pop(key, None)
        if entry:
            self._total_blocks -= entry.num_blocks()
            return entry.block_ids
        return None

    def touch(self, key: Any) -> None:
        """Increment access frequency."""
        if key in self._cache:
            self._cache[key].touch()
            self._freq_count[key] = self._freq_count.get(key, 0) + 1

    def evict(self, num_blocks: int) -> List[Tuple[Any, List[int]]]:
        """Evict LFU entries to free at least num_blocks blocks."""
        evicted = []
        freed_blocks = 0

        while freed_blocks < num_blocks and self._cache:
            # Find entry with lowest frequency, using access time as tiebreaker
            min_key = min(
                self._cache.keys(),
                key=lambda k: (
                    self._freq_count.get(k, 0),
                    self._cache[k].last_access_time,
                ),
            )

            entry = self._cache.pop(min_key)
            self._freq_count.pop(min_key, None)
            evicted.append((min_key, entry.block_ids))
            freed_blocks += entry.num_blocks()
            self._total_blocks -= entry.num_blocks()

        return evicted

    def get_num_cached_blocks(self) -> int:
        """Get total number of cached blocks."""
        return self._total_blocks


class FIFOEvictor(Evictor):
    """FIFO (First In, First Out) eviction strategy.

    Simple queue-based eviction where oldest entries are evicted first.
    """

    def __init__(self):
        self._cache: OrderedDict[Any, CacheEntry] = OrderedDict()
        self._total_blocks = 0

    def add(
        self,
        key: Any,
        block_ids: List[int],
        num_tokens: int,
    ) -> None:
        """Add an entry (insertion order preserved)."""
        if key in self._cache:
            old_entry = self._cache.pop(key)
            self._total_blocks -= old_entry.num_blocks()

        entry = CacheEntry(
            key=key,
            block_ids=block_ids,
            num_tokens=num_tokens,
        )
        self._cache[key] = entry
        self._total_blocks += entry.num_blocks()

    def remove(self, key: Any) -> Optional[List[int]]:
        """Remove an entry and return its block IDs."""
        entry = self._cache.pop(key, None)
        if entry:
            self._total_blocks -= entry.num_blocks()
            return entry.block_ids
        return None

    def touch(self, key: Any) -> None:
        """Touch doesn't change order in FIFO."""
        if key in self._cache:
            self._cache[key].touch()

    def evict(self, num_blocks: int) -> List[Tuple[Any, List[int]]]:
        """Evict oldest entries (FIFO order)."""
        evicted = []
        freed_blocks = 0

        while freed_blocks < num_blocks and self._cache:
            key, entry = self._cache.popitem(last=False)
            evicted.append((key, entry.block_ids))
            freed_blocks += entry.num_blocks()
            self._total_blocks -= entry.num_blocks()

        return evicted

    def get_num_cached_blocks(self) -> int:
        """Get total number of cached blocks."""
        return self._total_blocks


class SizeAwareLRUEvictor(Evictor):
    """LRU evictor that considers entry size.

    Prefers evicting larger entries when sizes are significantly different
    but still uses LRU as the primary criterion.
    """

    def __init__(self, size_weight: float = 0.3):
        """Initialize with size weight.

        Args:
            size_weight: Weight for size factor (0 = pure LRU, 1 = pure size).
        """
        self._cache: Dict[Any, CacheEntry] = {}
        self._total_blocks = 0
        self.size_weight = size_weight

    def add(
        self,
        key: Any,
        block_ids: List[int],
        num_tokens: int,
    ) -> None:
        """Add an entry."""
        if key in self._cache:
            old_entry = self._cache[key]
            self._total_blocks -= old_entry.num_blocks()

        entry = CacheEntry(
            key=key,
            block_ids=block_ids,
            num_tokens=num_tokens,
        )
        self._cache[key] = entry
        self._total_blocks += entry.num_blocks()

    def remove(self, key: Any) -> Optional[List[int]]:
        """Remove an entry and return its block IDs."""
        entry = self._cache.pop(key, None)
        if entry:
            self._total_blocks -= entry.num_blocks()
            return entry.block_ids
        return None

    def touch(self, key: Any) -> None:
        """Mark as recently accessed."""
        if key in self._cache:
            self._cache[key].touch()

    def evict(self, num_blocks: int) -> List[Tuple[Any, List[int]]]:
        """Evict entries considering both recency and size."""
        evicted = []
        freed_blocks = 0

        if not self._cache:
            return evicted

        now = time.time()
        max_age = max(
            now - e.last_access_time for e in self._cache.values()
        ) or 1.0
        max_size = max(e.num_blocks() for e in self._cache.values()) or 1

        while freed_blocks < num_blocks and self._cache:
            # Score = weighted combination of age and size
            # Higher score = more likely to evict
            def score(key):
                entry = self._cache[key]
                age_score = (now - entry.last_access_time) / max_age
                size_score = entry.num_blocks() / max_size
                return (
                    (1 - self.size_weight) * age_score
                    + self.size_weight * size_score
                )

            evict_key = max(self._cache.keys(), key=score)
            entry = self._cache.pop(evict_key)
            evicted.append((evict_key, entry.block_ids))
            freed_blocks += entry.num_blocks()
            self._total_blocks -= entry.num_blocks()

        return evicted

    def get_num_cached_blocks(self) -> int:
        """Get total number of cached blocks."""
        return self._total_blocks
