"""Speculative decoding manager.

Coordinates speculative decoding between draft and target models,
handling speculation, verification, and token acceptance.
"""

from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from inferno.speculative.rejection_sampler import RejectionSampler, RejectionSamplerOutput
from inferno.sampling.params import SamplingParams
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding."""

    num_speculative_tokens: int = 5
    draft_model_path: Optional[str] = None
    use_same_tokenizer: bool = True
    max_draft_batch_size: int = 128


@dataclass
class SpeculativeOutput:
    """Output from speculative decoding step."""

    accepted_token_ids: List[int]
    bonus_token_id: Optional[int]
    num_draft_tokens: int
    num_accepted: int
    acceptance_rate: float


class SpeculativeDecoder:
    """Manager for speculative decoding.

    Coordinates the speculative decoding process:
    1. Draft model generates k speculative tokens
    2. Target model verifies all k+1 positions in one forward pass
    3. Rejection sampling determines which tokens to accept
    4. Bonus token is sampled from residual distribution

    This can provide 2-3x speedup for autoregressive generation.
    """

    def __init__(
        self,
        target_model: nn.Module,
        draft_model: nn.Module,
        vocab_size: int,
        num_speculative_tokens: int = 5,
        device: str = "cuda",
    ):
        """Initialize speculative decoder.

        Args:
            target_model: The main (target) model.
            draft_model: Smaller draft model for speculation.
            vocab_size: Vocabulary size.
            num_speculative_tokens: Number of tokens to speculate (k).
            device: Computation device.
        """
        self.target_model = target_model
        self.draft_model = draft_model
        self.vocab_size = vocab_size
        self.num_speculative_tokens = num_speculative_tokens
        self.device = device

        # Rejection sampler
        self.rejection_sampler = RejectionSampler(
            vocab_size=vocab_size,
            device=device,
        )

        # Statistics
        self.total_draft_tokens = 0
        self.total_accepted_tokens = 0

        logger.info(
            f"Initialized SpeculativeDecoder with k={num_speculative_tokens}"
        )

    @torch.inference_mode()
    def speculative_decode(
        self,
        input_ids: torch.Tensor,
        sampling_params: SamplingParams,
        position_ids: Optional[torch.Tensor] = None,
    ) -> SpeculativeOutput:
        """Perform one step of speculative decoding.

        Args:
            input_ids: Current token IDs [batch_size, seq_len].
            sampling_params: Sampling parameters.
            position_ids: Optional position IDs.

        Returns:
            SpeculativeOutput with accepted tokens.
        """
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]

        # For simplicity, handle batch_size=1
        # Full implementation would batch across sequences
        if batch_size > 1:
            # Process sequences one at a time
            outputs = []
            for i in range(batch_size):
                out = self._speculate_single(
                    input_ids[i:i+1],
                    sampling_params,
                    position_ids[i:i+1] if position_ids is not None else None,
                )
                outputs.append(out)
            return outputs

        return self._speculate_single(input_ids, sampling_params, position_ids)

    def _speculate_single(
        self,
        input_ids: torch.Tensor,
        sampling_params: SamplingParams,
        position_ids: Optional[torch.Tensor] = None,
    ) -> SpeculativeOutput:
        """Speculative decode for single sequence."""
        k = self.num_speculative_tokens
        seq_len = input_ids.shape[1]

        # Step 1: Generate k draft tokens autoregressively
        draft_tokens, draft_probs = self._generate_draft_tokens(
            input_ids, k, sampling_params
        )

        self.total_draft_tokens += k

        # Step 2: Verify with target model (single forward pass)
        # Feed input + draft tokens to target model
        extended_input = torch.cat([input_ids, draft_tokens.unsqueeze(0)], dim=1)

        if position_ids is not None:
            extended_positions = torch.cat([
                position_ids,
                torch.arange(
                    seq_len, seq_len + k,
                    device=self.device
                ).unsqueeze(0)
            ], dim=1)
        else:
            extended_positions = torch.arange(
                extended_input.shape[1],
                device=self.device
            ).unsqueeze(0)

        # Target model forward pass on all positions
        target_logits = self.target_model(
            extended_input,
            extended_positions,
        )

        # Get target probabilities for the k+1 positions we care about
        # Positions seq_len-1 to seq_len+k-1 give probs for tokens at seq_len to seq_len+k
        target_probs = F.softmax(
            target_logits[0, seq_len-1:seq_len+k],
            dim=-1
        )

        # Step 3: Rejection sampling
        result = self.rejection_sampler(
            target_probs=target_probs[:-1],  # k positions
            draft_probs=draft_probs,
            draft_tokens=draft_tokens,
        )

        self.total_accepted_tokens += result.num_accepted

        # Build output
        accepted_tokens = result.accepted_tokens.tolist()

        # Add bonus token if we didn't accept all
        bonus_token = None
        if result.bonus_token is not None:
            bonus_token = result.bonus_token
        elif result.num_accepted == k:
            # All accepted, sample next token from target
            bonus_token = torch.multinomial(target_probs[-1], 1).item()

        return SpeculativeOutput(
            accepted_token_ids=accepted_tokens,
            bonus_token_id=bonus_token,
            num_draft_tokens=k,
            num_accepted=result.num_accepted,
            acceptance_rate=result.acceptance_rate,
        )

    def _generate_draft_tokens(
        self,
        input_ids: torch.Tensor,
        k: int,
        sampling_params: SamplingParams,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate k draft tokens autoregressively.

        Args:
            input_ids: Current input [1, seq_len].
            k: Number of tokens to generate.
            sampling_params: Sampling parameters.

        Returns:
            Tuple of (draft_tokens [k], draft_probs [k, vocab_size]).
        """
        draft_tokens = []
        draft_probs = []

        current_input = input_ids

        for i in range(k):
            # Forward pass
            position_ids = torch.arange(
                current_input.shape[1],
                device=self.device
            ).unsqueeze(0)

            logits = self.draft_model(current_input, position_ids)

            # Get probabilities for last position
            probs = F.softmax(logits[0, -1], dim=-1)
            draft_probs.append(probs)

            # Sample token
            if sampling_params.temperature == 0:
                token = torch.argmax(probs)
            else:
                # Apply temperature
                scaled_probs = F.softmax(logits[0, -1] / sampling_params.temperature, dim=-1)
                token = torch.multinomial(scaled_probs, 1).squeeze()

            draft_tokens.append(token)

            # Extend input for next iteration
            current_input = torch.cat([
                current_input,
                token.view(1, 1)
            ], dim=1)

        draft_tokens = torch.stack(draft_tokens)
        draft_probs = torch.stack(draft_probs)

        return draft_tokens, draft_probs

    def get_acceptance_rate(self) -> float:
        """Get overall acceptance rate."""
        if self.total_draft_tokens == 0:
            return 0.0
        return self.total_accepted_tokens / self.total_draft_tokens

    def get_speedup_estimate(self) -> float:
        """Estimate speedup from speculative decoding.

        Returns:
            Estimated speedup factor.
        """
        acceptance_rate = self.get_acceptance_rate()
        k = self.num_speculative_tokens

        # Expected tokens per step: 1 + k * acceptance_rate
        expected_tokens = 1 + k * acceptance_rate

        # Cost: 1 target forward + k draft forwards
        # Assuming draft is much cheaper, approximate cost as 1 + k*r
        # where r is draft/target cost ratio (typically 0.1-0.2)
        draft_cost_ratio = 0.15
        cost = 1 + k * draft_cost_ratio

        return expected_tokens / cost

    def reset_stats(self) -> None:
        """Reset statistics."""
        self.total_draft_tokens = 0
        self.total_accepted_tokens = 0


class SpeculativeDecoderFactory:
    """Factory for creating speculative decoders."""

    @staticmethod
    def create(
        target_model: nn.Module,
        draft_model_path: str,
        vocab_size: int,
        num_speculative_tokens: int = 5,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> SpeculativeDecoder:
        """Create a speculative decoder.

        Args:
            target_model: Target model.
            draft_model_path: Path to draft model.
            vocab_size: Vocabulary size.
            num_speculative_tokens: k value.
            device: Device.
            dtype: Data type.

        Returns:
            SpeculativeDecoder instance.
        """
        from inferno.model.loader import load_model

        # Load draft model
        draft_model = load_model(
            draft_model_path,
            device=device,
            dtype=dtype,
        )

        return SpeculativeDecoder(
            target_model=target_model,
            draft_model=draft_model,
            vocab_size=vocab_size,
            num_speculative_tokens=num_speculative_tokens,
            device=device,
        )
