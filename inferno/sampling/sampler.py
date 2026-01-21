"""Sampler for token generation.

Implements various sampling strategies including:
- Greedy decoding
- Random sampling with temperature/top-k/top-p
- Beam search
"""

from typing import Optional, List, Dict, Tuple, NamedTuple
from dataclasses import dataclass
import random

import torch
import torch.nn.functional as F

from inferno.sampling.params import SamplingParams, SamplingType
from inferno.sampling.logits_processor import (
    LogitsProcessorList,
    get_logits_processors,
)
from inferno.core.output import LogProb
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SamplerOutput:
    """Output from the sampler for a single sequence."""

    token_id: int
    logprob: float
    top_logprobs: Optional[Dict[int, LogProb]] = None


class SamplingResult(NamedTuple):
    """Result of sampling for a batch."""

    token_ids: torch.Tensor  # [batch_size]
    logprobs: torch.Tensor  # [batch_size]
    top_logprobs: Optional[List[Dict[int, LogProb]]]  # Per-sequence top logprobs


class Sampler:
    """Token sampler for generation.

    Handles all sampling strategies including greedy, random,
    and beam search.
    """

    def __init__(
        self,
        vocab_size: int,
        device: str = "cuda",
    ):
        """Initialize the sampler.

        Args:
            vocab_size: Vocabulary size.
            device: Computation device.
        """
        self.vocab_size = vocab_size
        self.device = device

        # Random generator for reproducibility
        self._generators: Dict[int, torch.Generator] = {}

    def sample(
        self,
        logits: torch.Tensor,
        sampling_params: SamplingParams,
        input_ids: Optional[torch.Tensor] = None,
    ) -> SamplingResult:
        """Sample tokens from logits.

        Args:
            logits: Logits tensor [batch_size, vocab_size].
            sampling_params: Sampling parameters.
            input_ids: Previous token IDs for penalties [batch_size, seq_len].

        Returns:
            SamplingResult with sampled tokens and logprobs.
        """
        batch_size = logits.shape[0]

        # Get logits processors
        processors = get_logits_processors(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            top_k=sampling_params.top_k,
            min_p=sampling_params.min_p,
            repetition_penalty=sampling_params.repetition_penalty,
            presence_penalty=sampling_params.presence_penalty,
            frequency_penalty=sampling_params.frequency_penalty,
        )

        # Apply processors
        if input_ids is not None:
            processed_logits = processors(input_ids, logits.clone())
        else:
            processed_logits = processors(
                torch.tensor([], device=logits.device), logits.clone()
            )

        # Sample based on strategy
        sampling_type = sampling_params.sampling_type

        if sampling_type == SamplingType.GREEDY:
            token_ids, logprobs = self._greedy_sample(processed_logits)
        elif sampling_type == SamplingType.BEAM:
            token_ids, logprobs = self._beam_sample(
                processed_logits, sampling_params
            )
        else:
            token_ids, logprobs = self._random_sample(
                processed_logits, sampling_params
            )

        # Get top logprobs if requested
        top_logprobs = None
        if sampling_params.logprobs is not None and sampling_params.logprobs > 0:
            top_logprobs = self._get_top_logprobs(
                logits, sampling_params.logprobs
            )

        return SamplingResult(
            token_ids=token_ids,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
        )

    def _greedy_sample(
        self,
        logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Greedy sampling (argmax).

        Args:
            logits: Processed logits [batch_size, vocab_size].

        Returns:
            Tuple of (token_ids, logprobs).
        """
        # Get log probabilities
        log_probs = F.log_softmax(logits, dim=-1)

        # Argmax
        token_ids = torch.argmax(logits, dim=-1)

        # Get logprobs of selected tokens
        logprobs = log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)

        return token_ids, logprobs

    def _random_sample(
        self,
        logits: torch.Tensor,
        sampling_params: SamplingParams,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random sampling with temperature/top-k/top-p.

        Args:
            logits: Processed logits [batch_size, vocab_size].
            sampling_params: Sampling parameters.

        Returns:
            Tuple of (token_ids, logprobs).
        """
        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)

        # Get generator for seed
        generator = None
        if sampling_params.seed is not None:
            # Create fresh generator and set seed each time for reproducibility
            generator = torch.Generator(device=self.device)
            generator.manual_seed(sampling_params.seed)

        # Sample from distribution
        token_ids = torch.multinomial(probs, num_samples=1, generator=generator)
        token_ids = token_ids.squeeze(-1)

        # Get logprobs
        logprobs = log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)

        return token_ids, logprobs

    def _beam_sample(
        self,
        logits: torch.Tensor,
        sampling_params: SamplingParams,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Beam search sampling.

        Note: This is a simplified version. Full beam search
        requires tracking multiple hypotheses across steps.

        Args:
            logits: Processed logits [batch_size, vocab_size].
            sampling_params: Sampling parameters.

        Returns:
            Tuple of (token_ids, logprobs).
        """
        # For single-step beam search, return top token
        # Full beam search is handled at the engine level
        return self._greedy_sample(logits)

    def _get_top_logprobs(
        self,
        logits: torch.Tensor,
        num_logprobs: int,
    ) -> List[Dict[int, LogProb]]:
        """Get top log probabilities for each position.

        Args:
            logits: Raw logits [batch_size, vocab_size].
            num_logprobs: Number of top logprobs to return.

        Returns:
            List of dictionaries mapping token_id to LogProb.
        """
        batch_size = logits.shape[0]
        log_probs = F.log_softmax(logits, dim=-1)

        # Get top-k logprobs
        top_values, top_indices = torch.topk(
            log_probs, min(num_logprobs, log_probs.shape[-1]), dim=-1
        )

        result = []
        for batch_idx in range(batch_size):
            token_logprobs = {}
            for i in range(top_values.shape[-1]):
                token_id = top_indices[batch_idx, i].item()
                logprob = top_values[batch_idx, i].item()
                token_logprobs[token_id] = LogProb(
                    logprob=logprob,
                    rank=i + 1,
                )
            result.append(token_logprobs)

        return result

    def sample_n(
        self,
        logits: torch.Tensor,
        sampling_params: SamplingParams,
        input_ids: Optional[torch.Tensor] = None,
    ) -> List[SamplingResult]:
        """Sample n tokens for each sequence.

        Args:
            logits: Logits tensor [batch_size, vocab_size].
            sampling_params: Sampling parameters with n > 1.
            input_ids: Previous token IDs.

        Returns:
            List of SamplingResult, one per sample.
        """
        n = sampling_params.n
        results = []

        for i in range(n):
            # Use different seed offset for each sample
            params = sampling_params
            if params.seed is not None:
                params = params.update(seed=params.seed + i)

            result = self.sample(logits, params, input_ids)
            results.append(result)

        return results


def create_sampler(vocab_size: int, device: str = "cuda") -> Sampler:
    """Create a sampler instance.

    Args:
        vocab_size: Vocabulary size.
        device: Computation device.

    Returns:
        Sampler instance.
    """
    return Sampler(vocab_size=vocab_size, device=device)
