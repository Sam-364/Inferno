"""Attention backend abstraction.

Defines the interface for attention implementations and
metadata structures for attention computation.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any
from enum import Enum, auto

import torch

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class AttentionType(Enum):
    """Type of attention operation."""

    PREFILL = auto()  # Process prompt tokens
    DECODE = auto()  # Generate new tokens
    MIXED = auto()  # Both prefill and decode in same batch


@dataclass
class AttentionMetadata:
    """Metadata for attention computation.

    Contains all information needed to compute attention,
    including block tables for PagedAttention.

    Attributes:
        is_prompt: Whether this is prefill (prompt processing).
        seq_lens: Sequence lengths for each request.
        context_lens: Context lengths (for decode, length of KV cache).
        block_tables: Block tables mapping logical to physical blocks.
        slot_mapping: Mapping from token positions to KV cache slots.
        max_seq_len: Maximum sequence length in batch.
        num_prefill_tokens: Number of prefill tokens.
        num_decode_tokens: Number of decode tokens.
    """

    is_prompt: bool = True
    seq_lens: Optional[List[int]] = None
    context_lens: Optional[List[int]] = None
    block_tables: Optional[torch.Tensor] = None
    slot_mapping: Optional[torch.Tensor] = None
    max_seq_len: int = 0
    max_context_len: int = 0
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0

    # Prefill-specific
    query_start_loc: Optional[torch.Tensor] = None
    seq_start_loc: Optional[torch.Tensor] = None

    # Optional: for chunked prefill
    num_prefill_seqs: int = 0
    num_decode_seqs: int = 0

    # Device
    device: str = "cuda"

    @property
    def attention_type(self) -> AttentionType:
        """Get attention type based on metadata."""
        if self.num_prefill_tokens > 0 and self.num_decode_tokens > 0:
            return AttentionType.MIXED
        elif self.num_prefill_tokens > 0:
            return AttentionType.PREFILL
        else:
            return AttentionType.DECODE

    @classmethod
    def for_prefill(
        cls,
        seq_lens: List[int],
        block_tables: torch.Tensor,
        slot_mapping: torch.Tensor,
        device: str = "cuda",
    ) -> "AttentionMetadata":
        """Create metadata for prefill."""
        max_seq_len = max(seq_lens)
        num_tokens = sum(seq_lens)

        # Compute sequence start locations
        seq_start_loc = torch.zeros(
            len(seq_lens) + 1, dtype=torch.int32, device=device
        )
        seq_start_loc[1:] = torch.cumsum(
            torch.tensor(seq_lens, device=device), dim=0
        )

        return cls(
            is_prompt=True,
            seq_lens=seq_lens,
            context_lens=[0] * len(seq_lens),
            block_tables=block_tables,
            slot_mapping=slot_mapping,
            max_seq_len=max_seq_len,
            max_context_len=0,
            num_prefill_tokens=num_tokens,
            num_decode_tokens=0,
            seq_start_loc=seq_start_loc,
            num_prefill_seqs=len(seq_lens),
            num_decode_seqs=0,
            device=device,
        )

    @classmethod
    def for_decode(
        cls,
        context_lens: List[int],
        block_tables: torch.Tensor,
        slot_mapping: torch.Tensor,
        device: str = "cuda",
    ) -> "AttentionMetadata":
        """Create metadata for decode."""
        num_seqs = len(context_lens)
        max_context_len = max(context_lens)

        return cls(
            is_prompt=False,
            seq_lens=[1] * num_seqs,
            context_lens=context_lens,
            block_tables=block_tables,
            slot_mapping=slot_mapping,
            max_seq_len=1,
            max_context_len=max_context_len,
            num_prefill_tokens=0,
            num_decode_tokens=num_seqs,
            num_prefill_seqs=0,
            num_decode_seqs=num_seqs,
            device=device,
        )


class AttentionBackend(ABC):
    """Abstract base class for attention backends.

    Defines the interface that all attention implementations
    must follow.
    """

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute attention.

        Args:
            query: Query tensor [num_tokens, num_heads, head_dim].
            key: Key tensor [num_tokens, num_kv_heads, head_dim].
            value: Value tensor [num_tokens, num_kv_heads, head_dim].
            kv_cache: Tuple of (key_cache, value_cache) tensors.
            metadata: Attention metadata.
            scale: Attention scale factor (default: 1/sqrt(head_dim)).

        Returns:
            Output tensor [num_tokens, num_heads, head_dim].
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Get backend name."""
        pass

    @abstractmethod
    def supports_paged_attention(self) -> bool:
        """Check if backend supports paged attention."""
        pass


class TorchSDPABackend(AttentionBackend):
    """PyTorch Scaled Dot-Product Attention backend.

    Uses torch.nn.functional.scaled_dot_product_attention
    as a fallback when specialized backends aren't available.
    """

    def __init__(self, num_heads: int, head_dim: int, num_kv_heads: int):
        """Initialize SDPA backend.

        Args:
            num_heads: Number of query heads.
            head_dim: Dimension per head.
            num_kv_heads: Number of key-value heads.
        """
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        metadata: AttentionMetadata,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute attention using PyTorch SDPA."""
        import torch.nn.functional as F

        # query: [num_tokens, num_heads, head_dim]
        # key, value: [num_tokens, num_kv_heads, head_dim]

        if scale is None:
            scale = 1.0 / (self.head_dim ** 0.5)

        batch_size = len(metadata.seq_lens or [1])

        if metadata.is_prompt:
            # Prefill: standard attention
            # Reshape for batch processing
            q = query.view(batch_size, -1, self.num_heads, self.head_dim)
            k = key.view(batch_size, -1, self.num_kv_heads, self.head_dim)
            v = value.view(batch_size, -1, self.num_kv_heads, self.head_dim)

            # Transpose to [batch, heads, seq, dim]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # Expand KV heads for GQA
            if self.num_kv_groups > 1:
                k = k.repeat_interleave(self.num_kv_groups, dim=1)
                v = v.repeat_interleave(self.num_kv_groups, dim=1)

            # Apply SDPA
            out = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                scale=scale,
            )

            # Reshape back
            out = out.transpose(1, 2).contiguous()
            return out.view(-1, self.num_heads, self.head_dim)

        else:
            # Decode: attention with KV cache
            key_cache, value_cache = kv_cache

            # For decode, query is [num_seqs, 1, num_heads, head_dim]
            num_seqs = query.shape[0]

            outputs = []
            for i in range(num_seqs):
                q = query[i:i+1]  # [1, num_heads, head_dim]
                ctx_len = metadata.context_lens[i]

                # Get cached KV
                # This is simplified; real implementation uses block tables
                k = key_cache[i, :ctx_len]  # [ctx_len, num_kv_heads, head_dim]
                v = value_cache[i, :ctx_len]

                # Add current key/value
                k = torch.cat([k, key[i:i+1]], dim=0)
                v = torch.cat([v, value[i:i+1]], dim=0)

                # Reshape
                q = q.view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
                k = k.view(1, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v.view(1, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)

                # Expand for GQA
                if self.num_kv_groups > 1:
                    k = k.repeat_interleave(self.num_kv_groups, dim=1)
                    v = v.repeat_interleave(self.num_kv_groups, dim=1)

                out = F.scaled_dot_product_attention(
                    q, k, v,
                    is_causal=False,
                    scale=scale,
                )
                outputs.append(out.squeeze(0).transpose(0, 1))

            return torch.cat(outputs, dim=0).view(-1, self.num_heads, self.head_dim)

    def get_name(self) -> str:
        return "torch_sdpa"

    def supports_paged_attention(self) -> bool:
        return False


def get_attention_backend(
    backend_type: str,
    num_heads: int,
    head_dim: int,
    num_kv_heads: int,
    block_size: int = 16,
) -> AttentionBackend:
    """Get an attention backend by type.

    Args:
        backend_type: Backend type ("paged_attention", "flash_attention", "torch_sdpa").
        num_heads: Number of query heads.
        head_dim: Dimension per head.
        num_kv_heads: Number of key-value heads.
        block_size: Block size for paged attention.

    Returns:
        AttentionBackend instance.
    """
    from inferno.attention.paged_attention import PagedAttention
    from inferno.attention.flash_attention import FlashAttentionBackend

    backends = {
        "paged_attention": lambda: PagedAttention(
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
        ),
        "flash_attention": lambda: FlashAttentionBackend(
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
        ),
        "torch_sdpa": lambda: TorchSDPABackend(
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
        ),
    }

    backend_type = backend_type.lower()

    if backend_type == "auto":
        # Try backends in order of preference
        try:
            return backends["paged_attention"]()
        except Exception:
            pass

        try:
            return backends["flash_attention"]()
        except Exception:
            pass

        return backends["torch_sdpa"]()

    if backend_type not in backends:
        raise ValueError(f"Unknown attention backend: {backend_type}")

    return backends[backend_type]()
