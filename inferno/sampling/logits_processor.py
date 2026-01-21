"""Logits processors for controlling generation.

Implements various logits transformations including:
- Temperature scaling
- Top-k filtering
- Top-p (nucleus) sampling
- Min-p filtering
- Repetition penalties
- Presence/frequency penalties
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Set, Union
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class LogitsProcessor(ABC):
    """Base class for logits processors."""

    @abstractmethod
    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Process logits.

        Args:
            input_ids: Previous token IDs [batch_size, seq_len].
            logits: Raw logits [batch_size, vocab_size].

        Returns:
            Processed logits.
        """
        pass


class TemperatureProcessor(LogitsProcessor):
    """Apply temperature scaling to logits."""

    def __init__(self, temperature: float):
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        self.temperature = temperature

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.temperature == 1.0:
            return logits
        return logits / self.temperature


class TopKProcessor(LogitsProcessor):
    """Filter to top-k tokens."""

    def __init__(self, top_k: int):
        self.top_k = top_k

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.top_k <= 0 or self.top_k >= logits.shape[-1]:
            return logits

        # Get top-k values
        top_k_values, _ = torch.topk(logits, self.top_k, dim=-1)
        min_value = top_k_values[:, -1].unsqueeze(-1)

        # Mask tokens below threshold
        return torch.where(
            logits < min_value,
            torch.full_like(logits, float("-inf")),
            logits,
        )


class TopPProcessor(LogitsProcessor):
    """Filter using nucleus (top-p) sampling."""

    def __init__(self, top_p: float, min_tokens_to_keep: int = 1):
        if not 0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self.top_p = top_p
        self.min_tokens_to_keep = min_tokens_to_keep

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.top_p >= 1.0:
            return logits

        # Sort logits descending
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)

        # Compute cumulative probabilities
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Find cutoff
        sorted_mask = cumulative_probs > self.top_p

        # Ensure minimum tokens
        sorted_mask[..., :self.min_tokens_to_keep] = False

        # Shift mask right to keep the first token above threshold
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        # Scatter mask back to original indices
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)

        return torch.where(mask, torch.full_like(logits, float("-inf")), logits)


class MinPProcessor(LogitsProcessor):
    """Filter tokens below min_p threshold relative to max probability."""

    def __init__(self, min_p: float, min_tokens_to_keep: int = 1):
        if not 0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        self.min_p = min_p
        self.min_tokens_to_keep = min_tokens_to_keep

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.min_p <= 0:
            return logits

        probs = F.softmax(logits, dim=-1)
        max_prob = probs.max(dim=-1, keepdim=True).values
        threshold = max_prob * self.min_p

        mask = probs < threshold

        # Ensure minimum tokens
        if self.min_tokens_to_keep > 1:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            keep_mask = torch.zeros_like(mask)
            keep_mask.scatter_(
                dim=-1,
                index=sorted_indices[..., :self.min_tokens_to_keep],
                src=torch.ones_like(keep_mask[..., :self.min_tokens_to_keep]),
            )
            mask = mask & ~keep_mask

        return torch.where(mask, torch.full_like(logits, float("-inf")), logits)


class RepetitionPenaltyProcessor(LogitsProcessor):
    """Apply multiplicative repetition penalty."""

    def __init__(self, penalty: float):
        if penalty <= 0:
            raise ValueError("Repetition penalty must be positive")
        self.penalty = penalty

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.penalty == 1.0:
            return logits

        batch_size = logits.shape[0]

        for batch_idx in range(batch_size):
            # Get unique tokens in context
            if input_ids.dim() == 1:
                token_ids = input_ids.unique()
            else:
                token_ids = input_ids[batch_idx].unique()

            # Apply penalty
            for token_id in token_ids:
                if logits[batch_idx, token_id] > 0:
                    logits[batch_idx, token_id] /= self.penalty
                else:
                    logits[batch_idx, token_id] *= self.penalty

        return logits


class PresencePenaltyProcessor(LogitsProcessor):
    """Apply presence penalty (OpenAI style)."""

    def __init__(self, penalty: float):
        self.penalty = penalty

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.penalty == 0:
            return logits

        batch_size = logits.shape[0]

        for batch_idx in range(batch_size):
            if input_ids.dim() == 1:
                token_ids = input_ids.unique()
            else:
                token_ids = input_ids[batch_idx].unique()

            # Subtract penalty for each unique token that appeared
            logits[batch_idx, token_ids] -= self.penalty

        return logits


class FrequencyPenaltyProcessor(LogitsProcessor):
    """Apply frequency penalty (OpenAI style)."""

    def __init__(self, penalty: float):
        self.penalty = penalty

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.penalty == 0:
            return logits

        batch_size = logits.shape[0]

        for batch_idx in range(batch_size):
            if input_ids.dim() == 1:
                tokens = input_ids
            else:
                tokens = input_ids[batch_idx]

            # Count frequencies
            unique_tokens, counts = torch.unique(tokens, return_counts=True)

            # Subtract penalty * count for each token
            logits[batch_idx, unique_tokens] -= self.penalty * counts.float()

        return logits


class StopTokenProcessor(LogitsProcessor):
    """Force stop tokens to have high probability."""

    def __init__(
        self,
        stop_token_ids: List[int],
        eos_token_id: Optional[int] = None,
    ):
        self.stop_token_ids = set(stop_token_ids)
        if eos_token_id is not None:
            self.stop_token_ids.add(eos_token_id)

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        # This processor doesn't modify logits directly
        # It's used during sampling to check for stop conditions
        return logits

    def should_stop(self, token_id: int) -> bool:
        """Check if token is a stop token."""
        return token_id in self.stop_token_ids


class LogitBiasProcessor(LogitsProcessor):
    """Apply additive bias to specific tokens."""

    def __init__(self, logit_bias: Dict[int, float]):
        self.logit_bias = logit_bias

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if not self.logit_bias:
            return logits

        for token_id, bias in self.logit_bias.items():
            if 0 <= token_id < logits.shape[-1]:
                logits[:, token_id] += bias

        return logits


class LogitsProcessorList:
    """Container for multiple logits processors."""

    def __init__(self, processors: Optional[List[LogitsProcessor]] = None):
        self.processors = processors or []

    def append(self, processor: LogitsProcessor) -> None:
        """Add a processor."""
        self.processors.append(processor)

    def __call__(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Apply all processors in sequence."""
        for processor in self.processors:
            logits = processor(input_ids, logits)
        return logits

    def __len__(self) -> int:
        return len(self.processors)


def get_logits_processors(
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    logit_bias: Optional[Dict[int, float]] = None,
) -> LogitsProcessorList:
    """Create a list of logits processors from parameters.

    Args:
        temperature: Temperature for scaling.
        top_p: Nucleus sampling threshold.
        top_k: Top-k filtering.
        min_p: Min-p filtering threshold.
        repetition_penalty: Multiplicative repetition penalty.
        presence_penalty: Additive presence penalty.
        frequency_penalty: Additive frequency penalty.
        logit_bias: Token bias dictionary.

    Returns:
        LogitsProcessorList with configured processors.
    """
    processors = LogitsProcessorList()

    # Apply penalties first
    if repetition_penalty != 1.0:
        processors.append(RepetitionPenaltyProcessor(repetition_penalty))

    if presence_penalty != 0.0:
        processors.append(PresencePenaltyProcessor(presence_penalty))

    if frequency_penalty != 0.0:
        processors.append(FrequencyPenaltyProcessor(frequency_penalty))

    if logit_bias:
        processors.append(LogitBiasProcessor(logit_bias))

    # Then apply temperature
    if temperature != 1.0 and temperature > 0:
        processors.append(TemperatureProcessor(temperature))

    # Then apply filtering
    if top_k > 0:
        processors.append(TopKProcessor(top_k))

    if top_p < 1.0:
        processors.append(TopPProcessor(top_p))

    if min_p > 0:
        processors.append(MinPProcessor(min_p))

    return processors
