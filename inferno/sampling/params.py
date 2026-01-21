"""Sampling parameters for generation."""

from dataclasses import dataclass, field
from typing import Optional, List, Union, Dict
from enum import Enum


class SamplingType(Enum):
    """Type of sampling to perform."""

    GREEDY = "greedy"
    RANDOM = "random"
    BEAM = "beam"


@dataclass
class SamplingParams:
    """Parameters for controlling generation sampling.

    This class defines all the parameters that control how tokens
    are sampled during generation.

    Attributes:
        n: Number of output sequences to generate.
        best_of: Number of sequences to generate and return the best.
        presence_penalty: Penalty for token presence (OpenAI style).
        frequency_penalty: Penalty for token frequency (OpenAI style).
        repetition_penalty: Multiplicative penalty (1.0 = no penalty).
        temperature: Sampling temperature. 0 = greedy.
        top_p: Nucleus sampling probability threshold.
        top_k: Top-k sampling. -1 or 0 = disabled.
        min_p: Minimum probability threshold.
        seed: Random seed for reproducibility.
        use_beam_search: Whether to use beam search.
        length_penalty: Penalty for sequence length in beam search.
        early_stopping: Stop when n beams are complete (beam search).
        stop: Stop strings/sequences.
        stop_token_ids: Stop token IDs.
        include_stop_str_in_output: Include stop string in output.
        ignore_eos: Ignore EOS token.
        max_tokens: Maximum tokens to generate.
        min_tokens: Minimum tokens to generate.
        logprobs: Number of log probs to return per token.
        prompt_logprobs: Number of prompt log probs to return.
        skip_special_tokens: Skip special tokens in output.
        spaces_between_special_tokens: Add spaces between special tokens.
        logits_processors: Custom logits processors.
    """

    # Number of outputs
    n: int = 1
    best_of: Optional[int] = None

    # Penalties
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0

    # Temperature and sampling
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0

    # Reproducibility
    seed: Optional[int] = None

    # Beam search
    use_beam_search: bool = False
    length_penalty: float = 1.0
    early_stopping: Union[bool, str] = False

    # Stopping conditions
    stop: Optional[Union[str, List[str]]] = None
    stop_token_ids: Optional[List[int]] = None
    include_stop_str_in_output: bool = False
    ignore_eos: bool = False
    max_tokens: Optional[int] = 16
    min_tokens: int = 0

    # Log probabilities
    logprobs: Optional[int] = None
    prompt_logprobs: Optional[int] = None

    # Output processing
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True

    # Custom processors
    logits_processors: Optional[List] = None

    # Guided generation (for structured output)
    guided_json: Optional[Union[str, Dict]] = None
    guided_regex: Optional[str] = None
    guided_choice: Optional[List[str]] = None
    guided_grammar: Optional[str] = None

    def __post_init__(self):
        self._verify_args()
        self._normalize_stop()

    def _verify_args(self) -> None:
        """Verify sampling parameters are valid."""
        if self.n < 1:
            raise ValueError(f"n must be at least 1, got {self.n}")

        if self.best_of is None:
            self.best_of = self.n
        elif self.best_of < self.n:
            raise ValueError(
                f"best_of ({self.best_of}) must be >= n ({self.n})"
            )

        if self.presence_penalty < -2.0 or self.presence_penalty > 2.0:
            raise ValueError(
                f"presence_penalty must be in [-2, 2], got {self.presence_penalty}"
            )

        if self.frequency_penalty < -2.0 or self.frequency_penalty > 2.0:
            raise ValueError(
                f"frequency_penalty must be in [-2, 2], got {self.frequency_penalty}"
            )

        if self.repetition_penalty <= 0:
            raise ValueError(
                f"repetition_penalty must be > 0, got {self.repetition_penalty}"
            )

        if self.temperature < 0:
            raise ValueError(
                f"temperature must be >= 0, got {self.temperature}"
            )

        if not 0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")

        if self.min_p < 0 or self.min_p > 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")

        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError(
                f"max_tokens must be >= 1, got {self.max_tokens}"
            )

        if self.min_tokens < 0:
            raise ValueError(
                f"min_tokens must be >= 0, got {self.min_tokens}"
            )

        if self.logprobs is not None and self.logprobs < 0:
            raise ValueError(f"logprobs must be >= 0, got {self.logprobs}")

        if self.prompt_logprobs is not None and self.prompt_logprobs < 0:
            raise ValueError(
                f"prompt_logprobs must be >= 0, got {self.prompt_logprobs}"
            )

        # Beam search validation
        if self.use_beam_search:
            if self.temperature != 0:
                raise ValueError(
                    "temperature must be 0 for beam search"
                )
            if self.top_p < 1.0:
                raise ValueError(
                    "top_p must be 1.0 for beam search"
                )
            if self.top_k != -1:
                raise ValueError(
                    "top_k must be -1 for beam search"
                )

    def _normalize_stop(self) -> None:
        """Normalize stop sequences to list."""
        if self.stop is None:
            self.stop = []
        elif isinstance(self.stop, str):
            self.stop = [self.stop]

        if self.stop_token_ids is None:
            self.stop_token_ids = []

    @property
    def sampling_type(self) -> SamplingType:
        """Determine the sampling type based on parameters."""
        if self.use_beam_search:
            return SamplingType.BEAM
        if self.temperature == 0:
            return SamplingType.GREEDY
        return SamplingType.RANDOM

    @property
    def do_sample(self) -> bool:
        """Whether random sampling is needed."""
        return self.sampling_type == SamplingType.RANDOM

    def clone(self) -> "SamplingParams":
        """Create a deep copy of sampling parameters."""
        import copy
        return copy.deepcopy(self)

    def update(self, **kwargs) -> "SamplingParams":
        """Create new SamplingParams with updated values."""
        new_params = self.clone()
        for key, value in kwargs.items():
            if hasattr(new_params, key):
                setattr(new_params, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")
        new_params._verify_args()
        return new_params

    @classmethod
    def greedy(cls, max_tokens: int = 256, **kwargs) -> "SamplingParams":
        """Create greedy sampling parameters."""
        return cls(temperature=0, max_tokens=max_tokens, **kwargs)

    @classmethod
    def sample(
        cls,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        **kwargs,
    ) -> "SamplingParams":
        """Create random sampling parameters."""
        return cls(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **kwargs,
        )

    @classmethod
    def beam_search(
        cls,
        n: int = 4,
        max_tokens: int = 256,
        length_penalty: float = 1.0,
        **kwargs,
    ) -> "SamplingParams":
        """Create beam search parameters."""
        return cls(
            n=n,
            temperature=0,
            use_beam_search=True,
            length_penalty=length_penalty,
            max_tokens=max_tokens,
            **kwargs,
        )
