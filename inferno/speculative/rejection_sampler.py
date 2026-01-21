"""Rejection sampling for speculative decoding.

Implements the rejection sampling algorithm that determines
which speculated tokens to accept based on the target model's
probability distribution.
"""

from typing import Tuple, List, Optional
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RejectionSamplerOutput:
    """Output from rejection sampling."""

    accepted_tokens: torch.Tensor  # Accepted token IDs
    num_accepted: int  # Number of accepted tokens
    bonus_token: Optional[int]  # Bonus token from target model
    acceptance_rate: float  # Fraction accepted


class RejectionSampler:
    """Rejection sampler for speculative decoding.

    Implements the rejection sampling algorithm from the speculative
    decoding paper. Given draft model probabilities q(x) and target
    model probabilities p(x), tokens are accepted with probability
    min(1, p(x)/q(x)).

    This allows accepting multiple speculated tokens in parallel,
    leading to 2-3x speedups.
    """

    def __init__(
        self,
        vocab_size: int,
        device: str = "cuda",
        strict_mode: bool = False,
    ):
        """Initialize rejection sampler.

        Args:
            vocab_size: Vocabulary size.
            device: Computation device.
            strict_mode: If True, use exact rejection sampling.
                        If False, use a faster approximation.
        """
        self.vocab_size = vocab_size
        self.device = device
        self.strict_mode = strict_mode

    def __call__(
        self,
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> RejectionSamplerOutput:
        """Perform rejection sampling.

        Args:
            target_probs: Target model probabilities [k, vocab_size].
            draft_probs: Draft model probabilities [k, vocab_size].
            draft_tokens: Speculated tokens [k].

        Returns:
            RejectionSamplerOutput with accepted tokens.
        """
        k = draft_tokens.shape[0]

        # Get probabilities for drafted tokens
        # p(x_i) from target model
        target_token_probs = target_probs.gather(
            dim=-1, index=draft_tokens.unsqueeze(-1)
        ).squeeze(-1)

        # q(x_i) from draft model
        draft_token_probs = draft_probs.gather(
            dim=-1, index=draft_tokens.unsqueeze(-1)
        ).squeeze(-1)

        # Acceptance probability: min(1, p(x)/q(x))
        acceptance_probs = torch.minimum(
            torch.ones_like(target_token_probs),
            target_token_probs / (draft_token_probs + 1e-10),
        )

        # Sample uniform random numbers
        random_nums = torch.rand(k, device=self.device)

        # Determine which tokens are accepted
        accepted_mask = random_nums < acceptance_probs

        # Find first rejection point
        rejection_indices = (~accepted_mask).nonzero(as_tuple=True)[0]

        if len(rejection_indices) == 0:
            # All tokens accepted
            num_accepted = k
            accepted_tokens = draft_tokens
        else:
            # Accept up to first rejection
            first_rejection = rejection_indices[0].item()
            num_accepted = first_rejection
            accepted_tokens = draft_tokens[:num_accepted]

        # Sample bonus token from adjusted distribution
        bonus_token = None
        if num_accepted < k:
            # Sample from (p - q)_+ normalized
            idx = num_accepted
            residual = target_probs[idx] - draft_probs[idx]
            residual = F.relu(residual)

            if residual.sum() > 1e-10:
                residual = residual / residual.sum()
                bonus_token = torch.multinomial(residual, 1).item()
            else:
                # Fallback to target distribution
                bonus_token = torch.multinomial(target_probs[idx], 1).item()

        acceptance_rate = num_accepted / k if k > 0 else 0.0

        return RejectionSamplerOutput(
            accepted_tokens=accepted_tokens,
            num_accepted=num_accepted,
            bonus_token=bonus_token,
            acceptance_rate=acceptance_rate,
        )

    def batch_rejection_sample(
        self,
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> List[RejectionSamplerOutput]:
        """Batch rejection sampling for multiple sequences.

        Args:
            target_probs: [batch, k, vocab_size]
            draft_probs: [batch, k, vocab_size]
            draft_tokens: [batch, k]

        Returns:
            List of RejectionSamplerOutput per sequence.
        """
        batch_size = draft_tokens.shape[0]
        outputs = []

        for i in range(batch_size):
            output = self(
                target_probs[i],
                draft_probs[i],
                draft_tokens[i],
            )
            outputs.append(output)

        return outputs


class TypicalAcceptanceSampler:
    """Alternative sampler using typical acceptance.

    Instead of strict rejection sampling, accepts tokens
    that fall within the typical set of the target distribution.
    """

    def __init__(
        self,
        vocab_size: int,
        device: str = "cuda",
        typical_mass: float = 0.9,
    ):
        """Initialize typical acceptance sampler.

        Args:
            vocab_size: Vocabulary size.
            device: Computation device.
            typical_mass: Mass threshold for typical set.
        """
        self.vocab_size = vocab_size
        self.device = device
        self.typical_mass = typical_mass

    def __call__(
        self,
        target_probs: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> RejectionSamplerOutput:
        """Perform typical acceptance sampling.

        Args:
            target_probs: Target model probabilities [k, vocab_size].
            draft_tokens: Speculated tokens [k].

        Returns:
            RejectionSamplerOutput with accepted tokens.
        """
        k = draft_tokens.shape[0]

        # Get token probabilities
        token_probs = target_probs.gather(
            dim=-1, index=draft_tokens.unsqueeze(-1)
        ).squeeze(-1)

        # Compute typical set threshold for each position
        # Tokens are typical if their probability is above a threshold
        # based on the entropy of the distribution

        # Compute entropy
        entropy = -(target_probs * torch.log(target_probs + 1e-10)).sum(dim=-1)

        # Threshold based on entropy
        threshold = torch.exp(-entropy) * (1 - self.typical_mass)

        # Accept tokens above threshold
        accepted_mask = token_probs > threshold

        # Find first non-accepted
        rejection_indices = (~accepted_mask).nonzero(as_tuple=True)[0]

        if len(rejection_indices) == 0:
            num_accepted = k
            accepted_tokens = draft_tokens
        else:
            first_rejection = rejection_indices[0].item()
            num_accepted = first_rejection
            accepted_tokens = draft_tokens[:num_accepted]

        # Sample bonus token
        bonus_token = None
        if num_accepted < k:
            bonus_token = torch.multinomial(target_probs[num_accepted], 1).item()

        return RejectionSamplerOutput(
            accepted_tokens=accepted_tokens,
            num_accepted=num_accepted,
            bonus_token=bonus_token,
            acceptance_rate=num_accepted / k if k > 0 else 0.0,
        )
