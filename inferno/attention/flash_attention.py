"""FlashAttention backend.

Wrapper for FlashAttention-2 for optimized attention computation.
Falls back to PyTorch SDPA if FlashAttention is not available.
"""

from typing import Optional, Tuple
import math

import torch
import torch.nn.functional as F

from inferno.attention.backend import AttentionBackend, AttentionMetadata
from inferno.utils.logger import get_logger

logger = get_logger(__name__)

# Try to import flash_attn
_FLASH_ATTN_AVAILABLE = False
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input, unpad_input

    _FLASH_ATTN_AVAILABLE = True
    logger.info("FlashAttention-2 is available")
except ImportError:
    logger.info("FlashAttention-2 not available, using fallback")


class FlashAttentionBackend(AttentionBackend):
    """FlashAttention-2 backend.

    Uses FlashAttention-2 for optimized attention computation when available,
    with fallback to PyTorch SDPA otherwise.

    Features:
    - Memory-efficient attention (no materialized attention matrix)
    - Fused softmax and dropout
    - Support for variable sequence lengths
    - Support for GQA/MQA
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        scale: Optional[float] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        sliding_window: Optional[int] = None,
        dropout: float = 0.0,
    ):
        """Initialize FlashAttention backend.

        Args:
            num_heads: Number of query heads.
            head_dim: Dimension per head.
            num_kv_heads: Number of KV heads.
            scale: Attention scale.
            alibi_slopes: ALiBi slopes.
            sliding_window: Sliding window size.
            dropout: Dropout probability.
        """
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.scale = scale or (1.0 / math.sqrt(head_dim))
        self.alibi_slopes = alibi_slopes
        self.sliding_window = sliding_window
        self.dropout = dropout

        self.use_flash_attn = _FLASH_ATTN_AVAILABLE

        if self.use_flash_attn:
            logger.info("Using FlashAttention-2 backend")
        else:
            logger.info("Using PyTorch SDPA fallback")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute attention using FlashAttention or fallback.

        Args:
            query: Query tensor [num_tokens, num_heads, head_dim].
            key: Key tensor [num_tokens, num_kv_heads, head_dim].
            value: Value tensor [num_tokens, num_kv_heads, head_dim].
            kv_cache: Tuple of (key_cache, value_cache).
            metadata: Attention metadata.
            scale: Override scale factor.

        Returns:
            Output tensor [num_tokens, num_heads, head_dim].
        """
        scale = scale or self.scale

        if self.use_flash_attn:
            return self._flash_attention(
                query, key, value, kv_cache, metadata, scale
            )
        else:
            return self._fallback_attention(
                query, key, value, kv_cache, metadata, scale
            )

    def _flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """Compute attention using FlashAttention-2."""
        # Ensure FP16 or BF16 for FlashAttention
        orig_dtype = query.dtype
        if query.dtype not in [torch.float16, torch.bfloat16]:
            query = query.to(torch.float16)
            key = key.to(torch.float16)
            value = value.to(torch.float16)

        if metadata.is_prompt:
            output = self._flash_prefill(query, key, value, metadata, scale)
        else:
            output = self._flash_decode(
                query, key, value, kv_cache, metadata, scale
            )

        # Restore dtype
        if output.dtype != orig_dtype:
            output = output.to(orig_dtype)

        return output

    def _flash_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """FlashAttention for prefill with variable lengths."""
        num_tokens = query.shape[0]
        seq_lens = metadata.seq_lens or [num_tokens]

        # Expand KV heads for GQA
        if self.num_kv_groups > 1:
            key = key.repeat_interleave(self.num_kv_groups, dim=1)
            value = value.repeat_interleave(self.num_kv_groups, dim=1)

        # Use variable-length flash attention
        cu_seqlens = torch.zeros(
            len(seq_lens) + 1,
            dtype=torch.int32,
            device=query.device,
        )
        cu_seqlens[1:] = torch.cumsum(
            torch.tensor(seq_lens, device=query.device),
            dim=0,
        )

        max_seqlen = max(seq_lens)

        output = flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=scale,
            causal=True,
            window_size=(self.sliding_window, self.sliding_window)
            if self.sliding_window else (-1, -1),
        )

        return output

    def _flash_decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """FlashAttention for decode with KV cache."""
        num_seqs = query.shape[0]
        key_cache, value_cache = kv_cache

        outputs = []
        for seq_idx in range(num_seqs):
            q = query[seq_idx:seq_idx + 1].unsqueeze(0)  # [1, 1, heads, dim]
            context_len = metadata.context_lens[seq_idx]

            # Get cached KV
            # Assuming simple contiguous cache for this implementation
            k = key_cache[seq_idx, :context_len].unsqueeze(0)
            v = value_cache[seq_idx, :context_len].unsqueeze(0)

            # Add current key/value
            k = torch.cat([k, key[seq_idx:seq_idx + 1].unsqueeze(0)], dim=1)
            v = torch.cat([v, value[seq_idx:seq_idx + 1].unsqueeze(0)], dim=1)

            # Expand for GQA
            if self.num_kv_groups > 1:
                k = k.repeat_interleave(self.num_kv_groups, dim=2)
                v = v.repeat_interleave(self.num_kv_groups, dim=2)

            # FlashAttention for single sequence
            out = flash_attn_func(
                q, k, v,
                softmax_scale=scale,
                causal=False,
            )
            outputs.append(out.squeeze(0).squeeze(0))

        return torch.stack(outputs, dim=0)

    def _fallback_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """Fallback using PyTorch SDPA."""
        num_tokens = query.shape[0]
        seq_lens = metadata.seq_lens or [num_tokens]

        # Expand KV heads for GQA
        if self.num_kv_groups > 1:
            key = key.repeat_interleave(self.num_kv_groups, dim=1)
            value = value.repeat_interleave(self.num_kv_groups, dim=1)

        if metadata.is_prompt:
            # Prefill with variable lengths
            outputs = []
            token_idx = 0

            for seq_len in seq_lens:
                q = query[token_idx:token_idx + seq_len]
                k = key[token_idx:token_idx + seq_len]
                v = value[token_idx:token_idx + seq_len]

                # Reshape for SDPA: [1, num_heads, seq_len, head_dim]
                q = q.transpose(0, 1).unsqueeze(0)
                k = k.transpose(0, 1).unsqueeze(0)
                v = v.transpose(0, 1).unsqueeze(0)

                out = F.scaled_dot_product_attention(
                    q, k, v,
                    is_causal=True,
                    scale=scale,
                )

                # Back to [seq_len, num_heads, head_dim]
                out = out.squeeze(0).transpose(0, 1)
                outputs.append(out)
                token_idx += seq_len

            return torch.cat(outputs, dim=0)

        else:
            # Decode with KV cache
            key_cache, value_cache = kv_cache
            num_seqs = query.shape[0]
            outputs = []

            for seq_idx in range(num_seqs):
                q = query[seq_idx:seq_idx + 1]
                context_len = metadata.context_lens[seq_idx]

                # Get cached + current KV
                k = torch.cat([
                    key_cache[seq_idx, :context_len],
                    key[seq_idx:seq_idx + 1],
                ], dim=0)
                v = torch.cat([
                    value_cache[seq_idx, :context_len],
                    value[seq_idx:seq_idx + 1],
                ], dim=0)

                # Expand for GQA (already done above if needed)
                # Reshape: [1, num_heads, seq_len, head_dim]
                q = q.transpose(0, 1).unsqueeze(0)
                k = k.transpose(0, 1).unsqueeze(0)
                v = v.transpose(0, 1).unsqueeze(0)

                out = F.scaled_dot_product_attention(
                    q, k, v,
                    is_causal=False,
                    scale=scale,
                )

                out = out.squeeze(0).transpose(0, 1)
                outputs.append(out)

            return torch.cat(outputs, dim=0)

    def get_name(self) -> str:
        if self.use_flash_attn:
            return "flash_attention"
        return "flash_attention_fallback"

    def supports_paged_attention(self) -> bool:
        return False


def is_flash_attn_available() -> bool:
    """Check if FlashAttention is available."""
    return _FLASH_ATTN_AVAILABLE
