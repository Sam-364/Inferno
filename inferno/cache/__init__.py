"""Prefix caching module for Inferno.

Implements SGLang-style RadixAttention for efficient prefix caching:
- Radix tree data structure for compressed prefix storage
- LRU eviction for cache management
- Automatic prefix matching across requests
"""

from inferno.cache.radix_tree import RadixTree, RadixNode
from inferno.cache.evictor import LRUEvictor, Evictor
from inferno.cache.prefix_cache import PrefixCacheManager

__all__ = [
    "RadixTree",
    "RadixNode",
    "LRUEvictor",
    "Evictor",
    "PrefixCacheManager",
]
