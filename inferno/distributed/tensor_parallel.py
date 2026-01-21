"""Tensor parallelism implementations.

Provides tensor parallel versions of common layers for
distributed model execution across multiple GPUs.
"""

from typing import Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from inferno.distributed.parallel_state import (
    get_tensor_parallel_rank,
    get_tensor_parallel_world_size,
    get_tensor_parallel_group,
)
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


def _reduce_scatter(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce scatter operation."""
    world_size = get_tensor_parallel_world_size()
    if world_size == 1:
        return tensor

    group = get_tensor_parallel_group()
    output = torch.empty_like(tensor)
    dist.reduce_scatter_tensor(output, tensor, group=group)
    return output


def _all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    """All reduce operation."""
    world_size = get_tensor_parallel_world_size()
    if world_size == 1:
        return tensor

    group = get_tensor_parallel_group()
    dist.all_reduce(tensor, group=group)
    return tensor


def _all_gather(tensor: torch.Tensor) -> torch.Tensor:
    """All gather operation."""
    world_size = get_tensor_parallel_world_size()
    if world_size == 1:
        return tensor

    group = get_tensor_parallel_group()
    tensor_list = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor, group=group)
    return torch.cat(tensor_list, dim=-1)


class ColumnParallelLinear(nn.Module):
    """Linear layer with column parallelism.

    Splits the weight matrix along the output dimension,
    so each rank computes part of the output.

    Input: [*, in_features]
    Output: [*, out_features // world_size]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gather_output: bool = True,
    ):
        """Initialize column parallel linear.

        Args:
            in_features: Input dimension.
            out_features: Total output dimension.
            bias: Whether to include bias.
            gather_output: Whether to all-gather output.
        """
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output

        world_size = get_tensor_parallel_world_size()
        rank = get_tensor_parallel_rank()

        # Partition output dimension
        assert out_features % world_size == 0
        self.out_features_per_rank = out_features // world_size

        # Create local weight
        self.weight = nn.Parameter(
            torch.empty(self.out_features_per_rank, in_features)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features_per_rank))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.linear(x, self.weight, self.bias)

        if self.gather_output:
            output = _all_gather(output)

        return output


class RowParallelLinear(nn.Module):
    """Linear layer with row parallelism.

    Splits the weight matrix along the input dimension,
    each rank computes partial output that is then summed.

    Input: [*, in_features // world_size] (already split)
    Output: [*, out_features]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        input_is_parallel: bool = True,
    ):
        """Initialize row parallel linear.

        Args:
            in_features: Total input dimension.
            out_features: Output dimension.
            bias: Whether to include bias.
            input_is_parallel: Whether input is already split.
        """
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.input_is_parallel = input_is_parallel

        world_size = get_tensor_parallel_world_size()

        # Partition input dimension
        assert in_features % world_size == 0
        self.in_features_per_rank = in_features // world_size

        # Create local weight
        self.weight = nn.Parameter(
            torch.empty(out_features, self.in_features_per_rank)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features  # Total input features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local matmul
        output = F.linear(x, self.weight)

        # All-reduce to sum partial outputs
        output = _all_reduce(output)

        # Add bias (only on rank 0 or after reduce)
        if self.bias is not None:
            output = output + self.bias

        return output


class TensorParallelLinear(nn.Module):
    """Convenience wrapper for tensor parallel linear.

    Automatically handles column vs row parallelism.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        parallel_dim: str = "column",  # "column" or "row"
    ):
        super().__init__()

        if parallel_dim == "column":
            self.linear = ColumnParallelLinear(
                in_features, out_features, bias, gather_output=True
            )
        else:
            self.linear = RowParallelLinear(
                in_features, out_features, bias, input_is_parallel=True
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TensorParallelEmbedding(nn.Module):
    """Embedding layer with tensor parallelism.

    Splits vocabulary across ranks.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
    ):
        """Initialize tensor parallel embedding.

        Args:
            num_embeddings: Total vocabulary size.
            embedding_dim: Embedding dimension.
            padding_idx: Padding token index.
        """
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

        world_size = get_tensor_parallel_world_size()
        rank = get_tensor_parallel_rank()

        # Partition vocabulary
        # Note: We partition along embedding dim for simplicity
        # Alternative is to partition vocab (requires more complex indexing)
        assert embedding_dim % world_size == 0
        self.embedding_dim_per_rank = embedding_dim // world_size

        self.embedding = nn.Embedding(
            num_embeddings,
            self.embedding_dim_per_rank,
            padding_idx=padding_idx,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.embedding(x)
        # All-gather to get full embedding
        output = _all_gather(output)
        return output


class VocabParallelEmbedding(nn.Module):
    """Embedding with vocabulary parallelism.

    Each rank holds part of the vocabulary.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        world_size = get_tensor_parallel_world_size()
        rank = get_tensor_parallel_rank()

        # Partition vocabulary
        self.vocab_start = rank * (num_embeddings // world_size)
        self.vocab_end = (rank + 1) * (num_embeddings // world_size)
        self.local_vocab_size = self.vocab_end - self.vocab_start

        self.embedding = nn.Embedding(
            self.local_vocab_size,
            embedding_dim,
        )

        # Handle padding idx
        if padding_idx is not None and self.vocab_start <= padding_idx < self.vocab_end:
            self.embedding.padding_idx = padding_idx - self.vocab_start

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mask tokens outside local range
        mask = (x >= self.vocab_start) & (x < self.vocab_end)
        local_x = x - self.vocab_start
        local_x = local_x.clamp(0, self.local_vocab_size - 1)

        output = self.embedding(local_x)

        # Zero out tokens not in local range
        output = output * mask.unsqueeze(-1).float()

        # All-reduce to combine
        output = _all_reduce(output)

        return output
