"""Mistral and Mixtral model implementations.

Supports Mistral-7B, Mixtral-8x7B, and compatible architectures.
"""

from typing import Optional, List, Tuple, Any
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from inferno.model.architectures.registry import register_model
from inferno.model.architectures.llama import (
    RMSNorm,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    LlamaConfig,
)
from inferno.attention.backend import AttentionMetadata
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MistralConfig(LlamaConfig):
    """Configuration for Mistral models."""

    sliding_window: Optional[int] = 4096
    num_experts: int = 1  # For Mixtral
    num_experts_per_tok: int = 1  # For Mixtral

    @classmethod
    def from_hf_config(cls, config: Any) -> "MistralConfig":
        """Create from HuggingFace config."""
        return cls(
            vocab_size=getattr(config, "vocab_size", 32000),
            hidden_size=getattr(config, "hidden_size", 4096),
            intermediate_size=getattr(config, "intermediate_size", 14336),
            num_hidden_layers=getattr(config, "num_hidden_layers", 32),
            num_attention_heads=getattr(config, "num_attention_heads", 32),
            num_key_value_heads=getattr(config, "num_key_value_heads", 8),
            max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
            rope_theta=getattr(config, "rope_theta", 10000.0),
            rms_norm_eps=getattr(config, "rms_norm_eps", 1e-5),
            sliding_window=getattr(config, "sliding_window", 4096),
            num_experts=getattr(config, "num_local_experts", 1),
            num_experts_per_tok=getattr(config, "num_experts_per_tok", 1),
        )


class MistralAttention(nn.Module):
    """Mistral attention with sliding window support."""

    def __init__(self, config: MistralConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = config.sliding_window

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]

        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)

        query = query.view(num_tokens, self.num_heads, self.head_dim)
        key = key.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = value.view(num_tokens, self.num_kv_heads, self.head_dim)

        cos, sin = self.rotary_emb(query, position_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        if kv_cache is not None and attn_metadata is not None:
            from inferno.attention.paged_attention import PagedAttention

            paged_attn = PagedAttention(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                num_kv_heads=self.num_kv_heads,
                sliding_window=self.sliding_window,
            )
            attn_output = paged_attn.forward(
                query, key, value, kv_cache, attn_metadata, self.scale
            )
        else:
            attn_output = self._standard_attention(query, key, value)

        attn_output = attn_output.view(num_tokens, -1)
        return self.o_proj(attn_output)

    def _standard_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        if self.num_kv_groups > 1:
            key = key.repeat_interleave(self.num_kv_groups, dim=1)
            value = value.repeat_interleave(self.num_kv_groups, dim=1)

        q = query.transpose(0, 1)
        k = key.transpose(0, 1)
        v = value.transpose(0, 1)

        attn_weights = torch.bmm(q, k.transpose(1, 2)) * self.scale

        seq_len = query.shape[0]
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=query.device),
            diagonal=1,
        ).bool()

        # Apply sliding window mask
        if self.sliding_window is not None and seq_len > self.sliding_window:
            window_mask = torch.ones(seq_len, seq_len, device=query.device).bool()
            for i in range(seq_len):
                start = max(0, i - self.sliding_window + 1)
                window_mask[i, start:i + 1] = False
            mask = mask | window_mask

        attn_weights.masked_fill_(mask.unsqueeze(0), float("-inf"))
        attn_weights = F.softmax(attn_weights, dim=-1)
        output = torch.bmm(attn_weights, v)

        return output.transpose(0, 1)


class MistralMLP(nn.Module):
    """Mistral MLP with SwiGLU."""

    def __init__(self, config: MistralConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MistralDecoderLayer(nn.Module):
    """Mistral decoder layer."""

    def __init__(self, config: MistralConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MistralAttention(config, layer_idx)
        self.mlp = MistralMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids, kv_cache, attn_metadata)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


@register_model(
    "mistral",
    architectures=["MistralForCausalLM", "MixtralForCausalLM"],
    description="Mistral and Mixtral models",
)
class MistralForCausalLM(nn.Module):
    """Mistral model for causal language modeling."""

    def __init__(self, config: MistralConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            MistralDecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)

        for i, layer in enumerate(self.layers):
            kv_cache = kv_caches[i] if kv_caches else None
            hidden_states = layer(hidden_states, position_ids, kv_cache, attn_metadata)

        hidden_states = self.norm(hidden_states)
        return self.lm_head(hidden_states)

    @classmethod
    def from_config(cls, hf_config: Any) -> "MistralForCausalLM":
        config = MistralConfig.from_hf_config(hf_config)
        return cls(config)
