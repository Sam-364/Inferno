"""PagedAttention implementation.

Implements the PagedAttention algorithm from vLLM for efficient
KV cache management using block-based memory.
"""

from typing import Optional, List, Tuple
import math

import torch
import torch.nn.functional as F

from inferno.attention.backend import AttentionBackend, AttentionMetadata
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class PagedAttention(AttentionBackend):
    """PagedAttention implementation.

    Implements block-based attention where the KV cache is stored
    in non-contiguous physical blocks, similar to virtual memory.

    Key features:
    - Efficient memory utilization through block allocation
    - Support for variable sequence lengths
    - Copy-on-write for beam search
    - Support for GQA/MQA
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        block_size: int = 16,
        scale: Optional[float] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        sliding_window: Optional[int] = None,
    ):
        """Initialize PagedAttention.

        Args:
            num_heads: Number of query heads.
            head_dim: Dimension per head.
            num_kv_heads: Number of KV heads (for GQA/MQA).
            block_size: Number of tokens per block.
            scale: Attention scale (default: 1/sqrt(head_dim)).
            alibi_slopes: ALiBi slopes for position encoding.
            sliding_window: Sliding window size for attention.
        """
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.block_size = block_size
        self.scale = scale or (1.0 / math.sqrt(head_dim))
        self.alibi_slopes = alibi_slopes
        self.sliding_window = sliding_window

        logger.debug(
            f"Initialized PagedAttention: heads={num_heads}, "
            f"kv_heads={num_kv_heads}, head_dim={head_dim}, "
            f"block_size={block_size}"
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute paged attention.

        Args:
            query: Query tensor [num_tokens, num_heads, head_dim].
            key: Key tensor [num_tokens, num_kv_heads, head_dim].
            value: Value tensor [num_tokens, num_kv_heads, head_dim].
            kv_cache: Tuple of (key_cache, value_cache) tensors.
                     Shape: [num_blocks, block_size, num_kv_heads, head_dim]
            metadata: Attention metadata with block tables.
            scale: Override scale factor.

        Returns:
            Output tensor [num_tokens, num_heads, head_dim].
        """
        scale = scale or self.scale
        key_cache, value_cache = kv_cache

        if metadata.is_prompt:
            # Prefill: compute attention and store in cache
            output = self._prefill_attention(
                query, key, value,
                key_cache, value_cache,
                metadata,
                scale,
            )
        else:
            # Decode: retrieve from cache and compute
            output = self._decode_attention(
                query, key, value,
                key_cache, value_cache,
                metadata,
                scale,
            )

        return output

    def _prefill_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """Compute prefill attention with KV cache storage.

        For prefill, we compute full causal attention and store
        the KV pairs in the cache.
        """
        # Store KV in cache
        if metadata.slot_mapping is not None:
            self._store_kv_cache(
                key, value,
                key_cache, value_cache,
                metadata.slot_mapping,
            )

        # Compute attention
        # For simplicity, use standard attention for prefill
        # In production, this would use FlashAttention or similar

        num_tokens = query.shape[0]
        seq_lens = metadata.seq_lens or [num_tokens]

        outputs = []
        token_idx = 0

        for seq_len in seq_lens:
            # Get sequence Q, K, V
            q = query[token_idx:token_idx + seq_len]
            k = key[token_idx:token_idx + seq_len]
            v = value[token_idx:token_idx + seq_len]

            # Compute single-sequence attention
            out = self._single_seq_attention(q, k, v, scale, is_causal=True)
            outputs.append(out)
            token_idx += seq_len

        return torch.cat(outputs, dim=0)

    def _decode_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """Compute decode attention using cached KV.

        For decode, each sequence generates one new token and
        attends to all cached KV pairs.
        """
        num_seqs = query.shape[0]
        outputs = []

        # Store new KV in cache
        if metadata.slot_mapping is not None:
            self._store_kv_cache(
                key, value,
                key_cache, value_cache,
                metadata.slot_mapping,
            )

        # Process each sequence
        for seq_idx in range(num_seqs):
            q = query[seq_idx:seq_idx + 1]  # [1, num_heads, head_dim]
            context_len = metadata.context_lens[seq_idx]

            # Get cached KV using block table
            if metadata.block_tables is not None:
                block_table = metadata.block_tables[seq_idx]
                k_cached, v_cached = self._gather_kv_cache(
                    key_cache, value_cache,
                    block_table,
                    context_len,
                )
            else:
                # Fallback: assume contiguous cache
                k_cached = key_cache[seq_idx, :context_len]
                v_cached = value_cache[seq_idx, :context_len]

            # Include current key/value
            k = torch.cat([k_cached, key[seq_idx:seq_idx + 1]], dim=0)
            v = torch.cat([v_cached, value[seq_idx:seq_idx + 1]], dim=0)

            # Compute attention
            out = self._single_seq_attention(q, k, v, scale, is_causal=False)
            outputs.append(out)

        return torch.cat(outputs, dim=0)

    def _single_seq_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """Compute attention for a single sequence.

        Args:
            query: [seq_len, num_heads, head_dim]
            key: [kv_len, num_kv_heads, head_dim]
            value: [kv_len, num_kv_heads, head_dim]
            scale: Attention scale.
            is_causal: Whether to apply causal mask.

        Returns:
            Output [seq_len, num_heads, head_dim]
        """
        seq_len = query.shape[0]
        kv_len = key.shape[0]

        # Reshape for batch matmul
        # q: [num_heads, seq_len, head_dim]
        q = query.transpose(0, 1)

        # Expand KV heads for GQA
        # k, v: [num_kv_heads, kv_len, head_dim] -> [num_heads, kv_len, head_dim]
        k = key.transpose(0, 1)
        v = value.transpose(0, 1)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=0)
            v = v.repeat_interleave(self.num_kv_groups, dim=0)

        # Compute attention scores
        # [num_heads, seq_len, head_dim] @ [num_heads, head_dim, kv_len]
        # -> [num_heads, seq_len, kv_len]
        attn_weights = torch.bmm(q, k.transpose(1, 2)) * scale

        # Apply causal mask
        if is_causal and seq_len > 1:
            mask = torch.triu(
                torch.ones(seq_len, kv_len, device=query.device, dtype=torch.bool),
                diagonal=1,
            )
            attn_weights.masked_fill_(mask.unsqueeze(0), float("-inf"))

        # Apply sliding window if configured
        if self.sliding_window is not None and kv_len > self.sliding_window:
            window_mask = torch.ones(
                seq_len, kv_len, device=query.device, dtype=torch.bool
            )
            for i in range(seq_len):
                start = max(0, kv_len - seq_len + i - self.sliding_window + 1)
                window_mask[i, start:kv_len - seq_len + i + 1] = False
            attn_weights.masked_fill_(window_mask.unsqueeze(0), float("-inf"))

        # Softmax and apply to values
        attn_weights = F.softmax(attn_weights, dim=-1)

        # [num_heads, seq_len, kv_len] @ [num_heads, kv_len, head_dim]
        # -> [num_heads, seq_len, head_dim]
        output = torch.bmm(attn_weights, v)

        # Reshape back: [seq_len, num_heads, head_dim]
        return output.transpose(0, 1)

    def _store_kv_cache(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store KV pairs in cache at specified slots.

        Args:
            key: Key tensor [num_tokens, num_kv_heads, head_dim].
            value: Value tensor [num_tokens, num_kv_heads, head_dim].
            key_cache: Key cache [num_blocks, block_size, num_kv_heads, head_dim].
            value_cache: Value cache [num_blocks, block_size, num_kv_heads, head_dim].
            slot_mapping: Mapping from token index to cache slot.
        """
        num_tokens = key.shape[0]

        # slot_mapping contains flat indices into the cache
        # Convert to block_idx and slot_idx
        block_indices = slot_mapping // self.block_size
        slot_indices = slot_mapping % self.block_size

        # Store using advanced indexing
        for i in range(num_tokens):
            block_idx = block_indices[i].item()
            slot_idx = slot_indices[i].item()
            key_cache[block_idx, slot_idx] = key[i]
            value_cache[block_idx, slot_idx] = value[i]

    def _gather_kv_cache(
        self,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        num_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather KV from cache using block table.

        Args:
            key_cache: Key cache [num_blocks, block_size, num_kv_heads, head_dim].
            value_cache: Value cache.
            block_table: Block table for this sequence [num_blocks].
            num_tokens: Number of tokens to gather.

        Returns:
            Tuple of (keys, values) tensors [num_tokens, num_kv_heads, head_dim].
        """
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size

        keys = []
        values = []

        for block_idx in range(num_blocks_needed):
            physical_block = block_table[block_idx].item()

            # Calculate tokens in this block
            start_token = block_idx * self.block_size
            end_token = min(start_token + self.block_size, num_tokens)
            tokens_in_block = end_token - start_token

            keys.append(key_cache[physical_block, :tokens_in_block])
            values.append(value_cache[physical_block, :tokens_in_block])

        return torch.cat(keys, dim=0), torch.cat(values, dim=0)

    def get_name(self) -> str:
        return "paged_attention"

    def supports_paged_attention(self) -> bool:
        return True


def compute_slot_mapping(
    seq_lens: List[int],
    block_tables: List[List[int]],
    block_size: int,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute slot mapping for storing KV cache.

    Args:
        seq_lens: Sequence lengths.
        block_tables: Block tables for each sequence.
        block_size: Block size.
        device: Target device.

    Returns:
        Tensor mapping token positions to cache slots.
    """
    total_tokens = sum(seq_lens)
    slot_mapping = torch.zeros(total_tokens, dtype=torch.long, device=device)

    token_idx = 0
    for seq_idx, (seq_len, block_table) in enumerate(zip(seq_lens, block_tables)):
        for pos in range(seq_len):
            block_idx = pos // block_size
            slot_in_block = pos % block_size

            physical_block = block_table[block_idx]
            slot = physical_block * block_size + slot_in_block

            slot_mapping[token_idx] = slot
            token_idx += 1

    return slot_mapping
