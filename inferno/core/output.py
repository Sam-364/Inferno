"""Output types for Inferno generation."""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any


@dataclass
class LogProb:
    """Log probability information for a token."""

    logprob: float
    rank: Optional[int] = None
    decoded_token: Optional[str] = None


@dataclass
class SequenceOutput:
    """Output for a single sequence.

    Contains the generated tokens and associated metadata.
    """

    seq_id: int
    output_token_ids: List[int]
    output_text: str = ""

    # Log probabilities
    logprobs: Optional[List[Dict[int, LogProb]]] = None
    cumulative_logprob: float = 0.0

    # Finish info
    finish_reason: Optional[str] = None
    stop_reason: Optional[str] = None

    def __post_init__(self):
        if self.logprobs is None:
            self.logprobs = []

    @property
    def finished(self) -> bool:
        """Check if this sequence output is finished."""
        return self.finish_reason is not None

    def get_num_tokens(self) -> int:
        """Get number of generated tokens."""
        return len(self.output_token_ids)


@dataclass
class CompletionOutput:
    """Output for a single completion.

    For non-beam-search, this corresponds to one sequence.
    For beam search, this represents one beam.
    """

    index: int
    text: str
    token_ids: List[int]
    cumulative_logprob: float = 0.0
    logprobs: Optional[List[Dict[int, LogProb]]] = None
    finish_reason: Optional[str] = None
    stop_reason: Optional[str] = None

    def __post_init__(self):
        if self.logprobs is None:
            self.logprobs = []

    @property
    def finished(self) -> bool:
        """Check if completion is finished."""
        return self.finish_reason is not None


@dataclass
class RequestOutput:
    """Complete output for a request.

    Contains all completions (multiple for n>1 or beam search).
    """

    request_id: str
    prompt: Optional[str] = None
    prompt_token_ids: Optional[List[int]] = None
    prompt_logprobs: Optional[List[Dict[int, LogProb]]] = None
    outputs: List[CompletionOutput] = field(default_factory=list)
    finished: bool = False

    # Timing info
    arrival_time: Optional[float] = None
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None

    # Metrics
    num_prompt_tokens: int = 0
    num_generated_tokens: int = 0

    def __post_init__(self):
        if self.prompt_token_ids:
            self.num_prompt_tokens = len(self.prompt_token_ids)
        self.num_generated_tokens = sum(
            len(out.token_ids) for out in self.outputs
        )

    @classmethod
    def from_sequence_group(
        cls,
        seq_group: Any,  # SequenceGroup, avoid circular import
        outputs: List[SequenceOutput],
        prompt_text: Optional[str] = None,
        include_prompt_logprobs: bool = False,
    ) -> "RequestOutput":
        """Create RequestOutput from a sequence group and its outputs.

        Args:
            seq_group: The source SequenceGroup.
            outputs: List of SequenceOutput for each sequence.
            prompt_text: Original prompt text.
            include_prompt_logprobs: Whether to include prompt log probs.

        Returns:
            RequestOutput instance.
        """
        prompt_token_ids = seq_group.get_prompt_token_ids()

        completion_outputs = []
        for i, seq_output in enumerate(outputs):
            completion_outputs.append(
                CompletionOutput(
                    index=i,
                    text=seq_output.output_text,
                    token_ids=seq_output.output_token_ids,
                    cumulative_logprob=seq_output.cumulative_logprob,
                    logprobs=seq_output.logprobs,
                    finish_reason=seq_output.finish_reason,
                    stop_reason=seq_output.stop_reason,
                )
            )

        finished = all(out.finished for out in completion_outputs)

        return cls(
            request_id=seq_group.request_id,
            prompt=prompt_text,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=seq_group.prompt_logprobs if include_prompt_logprobs else None,
            outputs=completion_outputs,
            finished=finished,
            arrival_time=seq_group.arrival_time,
        )

    def get_sorted_outputs(self, by_logprob: bool = True) -> List[CompletionOutput]:
        """Get outputs sorted by cumulative log probability.

        Args:
            by_logprob: If True, sort by logprob (highest first).
                       If False, sort by index.

        Returns:
            Sorted list of CompletionOutput.
        """
        if by_logprob:
            return sorted(
                self.outputs,
                key=lambda x: x.cumulative_logprob,
                reverse=True,
            )
        return sorted(self.outputs, key=lambda x: x.index)


@dataclass
class EmbeddingOutput:
    """Output for embedding request."""

    request_id: str
    embedding: List[float]
    prompt_token_ids: Optional[List[int]] = None
    finished: bool = True


@dataclass
class PoolingOutput:
    """Output for pooling request (e.g., classification)."""

    request_id: str
    pooled_output: List[float]
    prompt_token_ids: Optional[List[int]] = None
    finished: bool = True
