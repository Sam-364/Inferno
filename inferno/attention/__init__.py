"""Attention module for Inferno.

Provides attention backends including:
- PagedAttention for efficient KV cache management
- FlashAttention for optimized computation
- Standard PyTorch attention as fallback
"""

from inferno.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    get_attention_backend,
)
from inferno.attention.paged_attention import PagedAttention
from inferno.attention.flash_attention import FlashAttentionBackend

__all__ = [
    "AttentionBackend",
    "AttentionMetadata",
    "get_attention_backend",
    "PagedAttention",
    "FlashAttentionBackend",
]
