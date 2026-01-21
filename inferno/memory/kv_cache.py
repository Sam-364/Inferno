"""KV cache tensor management.

This module manages the actual tensor storage for KV caches,
coordinating with the block manager for memory allocation.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
import torch

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class KVCacheConfig:
    """Configuration for KV cache."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int = 16
    dtype: torch.dtype = torch.float16
    device: str = "cuda"


class KVCache:
    """KV cache storage for a single layer.

    Stores key and value tensors in block format for PagedAttention.
    Shape: [num_blocks, block_size, num_kv_heads, head_dim]
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        # Allocate key and value caches
        # Shape: [num_blocks, block_size, num_kv_heads, head_dim]
        cache_shape = (num_blocks, block_size, num_kv_heads, head_dim)

        self.key_cache = torch.zeros(
            cache_shape,
            dtype=dtype,
            device=device,
        )
        self.value_cache = torch.zeros(
            cache_shape,
            dtype=dtype,
            device=device,
        )

        logger.debug(
            f"Allocated KV cache: shape={cache_shape}, "
            f"dtype={dtype}, device={device}"
        )

    def get_kv(
        self,
        block_ids: List[int],
        num_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get KV tensors for given block IDs.

        Args:
            block_ids: List of physical block IDs.
            num_tokens: Total number of tokens.

        Returns:
            Tuple of (key, value) tensors.
        """
        if not block_ids:
            empty_shape = (0, self.num_kv_heads, self.head_dim)
            return (
                torch.empty(empty_shape, dtype=self.dtype, device=self.device),
                torch.empty(empty_shape, dtype=self.dtype, device=self.device),
            )

        # Gather blocks
        block_ids_tensor = torch.tensor(
            block_ids, dtype=torch.long, device=self.device
        )

        keys = self.key_cache[block_ids_tensor]  # [num_blocks, block_size, heads, dim]
        values = self.value_cache[block_ids_tensor]

        # Reshape to [total_tokens, heads, dim]
        keys = keys.view(-1, self.num_kv_heads, self.head_dim)[:num_tokens]
        values = values.view(-1, self.num_kv_heads, self.head_dim)[:num_tokens]

        return keys, values

    def set_kv(
        self,
        block_id: int,
        slot_indices: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Set KV values at specific slots in a block.

        Args:
            block_id: Physical block ID.
            slot_indices: Indices within the block.
            keys: Key tensor to store.
            values: Value tensor to store.
        """
        self.key_cache[block_id, slot_indices] = keys
        self.value_cache[block_id, slot_indices] = values

    def copy_blocks(
        self,
        src_to_dst: Dict[int, int],
    ) -> None:
        """Copy blocks for copy-on-write.

        Args:
            src_to_dst: Mapping from source to destination block IDs.
        """
        if not src_to_dst:
            return

        src_ids = list(src_to_dst.keys())
        dst_ids = list(src_to_dst.values())

        src_tensor = torch.tensor(src_ids, dtype=torch.long, device=self.device)
        dst_tensor = torch.tensor(dst_ids, dtype=torch.long, device=self.device)

        self.key_cache[dst_tensor] = self.key_cache[src_tensor]
        self.value_cache[dst_tensor] = self.value_cache[src_tensor]

    def swap_blocks(
        self,
        src_to_dst: Dict[int, int],
        src_cache: "KVCache",
    ) -> None:
        """Swap blocks between caches (for CPU-GPU swapping).

        Args:
            src_to_dst: Mapping from source to destination block IDs.
            src_cache: Source cache to copy from.
        """
        for src_id, dst_id in src_to_dst.items():
            self.key_cache[dst_id].copy_(src_cache.key_cache[src_id])
            self.value_cache[dst_id].copy_(src_cache.value_cache[src_id])

    def clear(self) -> None:
        """Clear all cache contents."""
        self.key_cache.zero_()
        self.value_cache.zero_()

    def clear_blocks(self, block_ids: List[int]) -> None:
        """Clear specific blocks (for cache invalidation on free).

        This is critical for deterministic behavior - when blocks are
        recycled, old KV cache data must be zeroed to prevent non-determinism.

        Args:
            block_ids: List of block IDs to clear.
        """
        if not block_ids:
            return
        block_ids_tensor = torch.tensor(
            block_ids, dtype=torch.long, device=self.device
        )
        self.key_cache[block_ids_tensor].zero_()
        self.value_cache[block_ids_tensor].zero_()

    @property
    def memory_usage(self) -> int:
        """Get memory usage in bytes."""
        return self.key_cache.numel() * self.key_cache.element_size() * 2


class KVCacheManager:
    """Manages KV caches for all layers.

    Coordinates KV cache allocation and access across all transformer layers.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_gpu_blocks: int,
        num_cpu_blocks: int = 0,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.device = device

        # Create GPU caches for each layer
        self.gpu_caches: List[KVCache] = []
        for _ in range(num_layers):
            cache = KVCache(
                num_blocks=num_gpu_blocks,
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                device=device,
            )
            self.gpu_caches.append(cache)

        # Create CPU caches for swapping
        self.cpu_caches: List[KVCache] = []
        if num_cpu_blocks > 0:
            for _ in range(num_layers):
                cache = KVCache(
                    num_blocks=num_cpu_blocks,
                    block_size=block_size,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    dtype=dtype,
                    device="cpu",
                )
                self.cpu_caches.append(cache)

        logger.info(
            f"Initialized KVCacheManager: layers={num_layers}, "
            f"gpu_blocks={num_gpu_blocks}, cpu_blocks={num_cpu_blocks}"
        )

    def get_kv_cache(self, layer_idx: int) -> KVCache:
        """Get KV cache for a specific layer."""
        return self.gpu_caches[layer_idx]

    def get_gpu_kv(
        self,
        layer_idx: int,
        block_ids: List[int],
        num_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get KV tensors from GPU cache.

        Args:
            layer_idx: Layer index.
            block_ids: Physical block IDs.
            num_tokens: Total number of tokens.

        Returns:
            Tuple of (key, value) tensors.
        """
        return self.gpu_caches[layer_idx].get_kv(block_ids, num_tokens)

    def set_gpu_kv(
        self,
        layer_idx: int,
        block_id: int,
        slot_indices: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Set KV values in GPU cache."""
        self.gpu_caches[layer_idx].set_kv(block_id, slot_indices, keys, values)

    def copy_blocks(self, src_to_dst: Dict[int, int]) -> None:
        """Copy blocks in all layers (for CoW)."""
        for cache in self.gpu_caches:
            cache.copy_blocks(src_to_dst)

    def swap_in(self, src_to_dst: Dict[int, int]) -> None:
        """Swap blocks from CPU to GPU."""
        for layer_idx in range(self.num_layers):
            self.gpu_caches[layer_idx].swap_blocks(
                src_to_dst, self.cpu_caches[layer_idx]
            )

    def swap_out(self, src_to_dst: Dict[int, int]) -> None:
        """Swap blocks from GPU to CPU."""
        for layer_idx in range(self.num_layers):
            self.cpu_caches[layer_idx].swap_blocks(
                src_to_dst, self.gpu_caches[layer_idx]
            )

    def clear(self) -> None:
        """Clear all caches."""
        for cache in self.gpu_caches:
            cache.clear()
        for cache in self.cpu_caches:
            cache.clear()

    def clear_gpu_blocks(self, block_ids: List[int]) -> None:
        """Clear specific GPU blocks across all layers.

        Critical for deterministic greedy decoding - prevents stale
        KV cache data from affecting new sequences.

        Args:
            block_ids: List of block IDs to clear.
        """
        for cache in self.gpu_caches:
            cache.clear_blocks(block_ids)

    def clear_cpu_blocks(self, block_ids: List[int]) -> None:
        """Clear specific CPU blocks across all layers.

        Args:
            block_ids: List of block IDs to clear.
        """
        for cache in self.cpu_caches:
            cache.clear_blocks(block_ids)

    @property
    def total_gpu_memory(self) -> int:
        """Get total GPU memory usage in bytes."""
        return sum(cache.memory_usage for cache in self.gpu_caches)

    @property
    def total_cpu_memory(self) -> int:
        """Get total CPU memory usage in bytes."""
        return sum(cache.memory_usage for cache in self.cpu_caches)

    @classmethod
    def calculate_num_blocks(
        cls,
        gpu_memory_bytes: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
    ) -> int:
        """Calculate number of blocks that fit in given memory.

        Args:
            gpu_memory_bytes: Available GPU memory in bytes.
            num_layers: Number of transformer layers.
            num_kv_heads: Number of KV heads.
            head_dim: Head dimension.
            block_size: Tokens per block.
            dtype: Data type.

        Returns:
            Number of blocks that fit.
        """
        # Calculate bytes per block per layer
        element_size = torch.tensor([], dtype=dtype).element_size()
        bytes_per_block_per_layer = (
            block_size * num_kv_heads * head_dim * element_size * 2  # K and V
        )

        # Total bytes per block across all layers
        bytes_per_block = bytes_per_block_per_layer * num_layers

        # Number of blocks
        num_blocks = gpu_memory_bytes // bytes_per_block

        return max(1, num_blocks)
