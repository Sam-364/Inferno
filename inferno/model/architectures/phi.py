"""Phi model implementations (Phi-2, Phi-3)."""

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
)
from inferno.attention.backend import AttentionMetadata
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PhiConfig:
    """Configuration for Phi models."""

    vocab_size: int = 51200
    hidden_size: int = 2560
    intermediate_size: int = 10240
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: Optional[int] = None
    head_dim: Optional[int] = None
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    partial_rotary_factor: float = 0.5
    qk_layernorm: bool = False
    resid_pdrop: float = 0.0

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf_config(cls, config: Any) -> "PhiConfig":
        return cls(
            vocab_size=getattr(config, "vocab_size", 51200),
            hidden_size=getattr(config, "hidden_size", 2560),
            intermediate_size=getattr(config, "intermediate_size", 10240),
            num_hidden_layers=getattr(config, "num_hidden_layers", 32),
            num_attention_heads=getattr(config, "num_attention_heads", 32),
            num_key_value_heads=getattr(config, "num_key_value_heads", None),
            max_position_embeddings=getattr(config, "max_position_embeddings", 2048),
            rope_theta=getattr(config, "rope_theta", 10000.0),
            layer_norm_eps=getattr(config, "layer_norm_eps", 1e-5),
            partial_rotary_factor=getattr(config, "partial_rotary_factor", 0.5),
            qk_layernorm=getattr(config, "qk_layernorm", False),
        )


class PhiAttention(nn.Module):
    """Phi attention with partial rotary embedding."""

    def __init__(self, config: PhiConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        # Partial rotary embedding
        self.rotary_dim = int(config.head_dim * config.partial_rotary_factor)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.dense = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=True)

        if config.qk_layernorm:
            self.q_layernorm = nn.LayerNorm(config.head_dim, eps=config.layer_norm_eps)
            self.k_layernorm = nn.LayerNorm(config.head_dim, eps=config.layer_norm_eps)
        else:
            self.q_layernorm = None
            self.k_layernorm = None

        self.rotary_emb = RotaryEmbedding(
            dim=self.rotary_dim,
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

        # Apply layernorm if configured
        if self.q_layernorm is not None:
            query = self.q_layernorm(query)
            key = self.k_layernorm(key)

        # Partial rotary embedding
        query_rot = query[..., : self.rotary_dim]
        query_pass = query[..., self.rotary_dim:]
        key_rot = key[..., : self.rotary_dim]
        key_pass = key[..., self.rotary_dim:]

        cos, sin = self.rotary_emb(query_rot, position_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query_rot, key_rot = apply_rotary_pos_emb(query_rot, key_rot, cos, sin)

        query = torch.cat([query_rot, query_pass], dim=-1)
        key = torch.cat([key_rot, key_pass], dim=-1)

        if kv_cache is not None and attn_metadata is not None:
            from inferno.attention.paged_attention import PagedAttention

            paged_attn = PagedAttention(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                num_kv_heads=self.num_kv_heads,
            )
            attn_output = paged_attn.forward(
                query, key, value, kv_cache, attn_metadata, self.scale
            )
        else:
            attn_output = self._standard_attention(query, key, value)

        attn_output = attn_output.view(num_tokens, -1)
        return self.dense(attn_output)

    def _standard_attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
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
            torch.ones(seq_len, seq_len, device=query.device), diagonal=1
        ).bool()
        attn_weights.masked_fill_(mask.unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=-1)
        output = torch.bmm(attn_weights, v)

        return output.transpose(0, 1)


class PhiMLP(nn.Module):
    """Phi MLP with GELU activation."""

    def __init__(self, config: PhiConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class PhiDecoderLayer(nn.Module):
    """Phi decoder layer with parallel attention and MLP."""

    def __init__(self, config: PhiConfig, layer_idx: int):
        super().__init__()
        self.self_attn = PhiAttention(config, layer_idx)
        self.mlp = PhiMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Parallel attention and MLP (Phi architecture)
        attn_output = self.self_attn(hidden_states, position_ids, kv_cache, attn_metadata)
        mlp_output = self.mlp(hidden_states)

        hidden_states = residual + self.resid_dropout(attn_output + mlp_output)

        return hidden_states


@register_model(
    "phi",
    architectures=["PhiForCausalLM", "Phi3ForCausalLM", "PhiMoEForCausalLM"],
    description="Phi-2 and Phi-3 models",
)
class PhiForCausalLM(nn.Module):
    """Phi model for causal language modeling."""

    def __init__(self, config: PhiConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_dropout = nn.Dropout(config.resid_pdrop)
        self.layers = nn.ModuleList([
            PhiDecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        ])
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.embed_dropout(hidden_states)

        for i, layer in enumerate(self.layers):
            kv_cache = kv_caches[i] if kv_caches else None
            hidden_states = layer(hidden_states, position_ids, kv_cache, attn_metadata)

        hidden_states = self.final_layernorm(hidden_states)
        return self.lm_head(hidden_states)

    @classmethod
    def from_config(cls, hf_config: Any) -> "PhiForCausalLM":
        config = PhiConfig.from_hf_config(hf_config)
        return cls(config)
