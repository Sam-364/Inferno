"""Request and sequence abstractions for Inferno."""

from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Optional, Dict, List, Set, Any
import time
import copy


class SequenceStatus(IntEnum):
    """Status of a sequence in the engine."""

    WAITING = auto()  # In waiting queue
    RUNNING = auto()  # Currently being processed
    SWAPPED = auto()  # Swapped to CPU
    FINISHED_STOPPED = auto()  # Finished due to stop condition
    FINISHED_LENGTH = auto()  # Finished due to max length
    FINISHED_ABORTED = auto()  # Aborted by user
    FINISHED_IGNORED = auto()  # Ignored (e.g., duplicate)

    @staticmethod
    def is_finished(status: "SequenceStatus") -> bool:
        """Check if status indicates sequence is finished."""
        return status in (
            SequenceStatus.FINISHED_STOPPED,
            SequenceStatus.FINISHED_LENGTH,
            SequenceStatus.FINISHED_ABORTED,
            SequenceStatus.FINISHED_IGNORED,
        )

    @staticmethod
    def get_finished_reason(status: "SequenceStatus") -> Optional[str]:
        """Get the finish reason string for a finished status."""
        if status == SequenceStatus.FINISHED_STOPPED:
            return "stop"
        elif status == SequenceStatus.FINISHED_LENGTH:
            return "length"
        elif status == SequenceStatus.FINISHED_ABORTED:
            return "abort"
        elif status == SequenceStatus.FINISHED_IGNORED:
            return "ignored"
        return None


@dataclass
class SequenceData:
    """Data associated with a sequence.

    Stores the token IDs and manages the prompt/output boundary.
    """

    prompt_token_ids: List[int]
    output_token_ids: List[int] = field(default_factory=list)

    # Cumulative log probability
    cumulative_logprob: float = 0.0

    # Number of computed tokens (for chunked prefill)
    num_computed_tokens: int = 0

    def __post_init__(self):
        self._prompt_token_ids_tuple: Optional[tuple] = None

    @property
    def prompt_token_ids_tuple(self) -> tuple:
        """Get prompt tokens as tuple (for hashing)."""
        if self._prompt_token_ids_tuple is None:
            self._prompt_token_ids_tuple = tuple(self.prompt_token_ids)
        return self._prompt_token_ids_tuple

    def get_token_ids(self) -> List[int]:
        """Get all token IDs (prompt + output)."""
        return self.prompt_token_ids + self.output_token_ids

    def get_len(self) -> int:
        """Get total sequence length."""
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_prompt_len(self) -> int:
        """Get prompt length."""
        return len(self.prompt_token_ids)

    def get_output_len(self) -> int:
        """Get output length."""
        return len(self.output_token_ids)

    def append_token_id(self, token_id: int, logprob: float = 0.0) -> None:
        """Append a token to the output."""
        self.output_token_ids.append(token_id)
        self.cumulative_logprob += logprob

    def get_last_token_id(self) -> int:
        """Get the last token ID."""
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    def get_num_uncomputed_tokens(self) -> int:
        """Get number of tokens not yet computed."""
        return self.get_len() - self.num_computed_tokens


@dataclass
class Sequence:
    """Represents a single sequence being processed.

    A sequence is a single generation path. For beam search,
    multiple sequences form a sequence group.
    """

    seq_id: int
    data: SequenceData
    status: SequenceStatus = SequenceStatus.WAITING

    # Block table: maps logical block indices to physical block IDs
    # This is the core of PagedAttention
    logical_token_blocks: int = 0

    # Prefix cache info
    prefix_cache_hit_blocks: int = 0

    # For beam search
    parent_seq_id: Optional[int] = None

    def __post_init__(self):
        self._update_num_blocks()

    def _update_num_blocks(self, block_size: int = 16) -> None:
        """Update the number of logical blocks needed."""
        self.logical_token_blocks = (self.data.get_len() + block_size - 1) // block_size

    def is_finished(self) -> bool:
        """Check if sequence is finished."""
        return SequenceStatus.is_finished(self.status)

    def get_len(self) -> int:
        """Get total sequence length."""
        return self.data.get_len()

    def get_prompt_len(self) -> int:
        """Get prompt length."""
        return self.data.get_prompt_len()

    def get_output_len(self) -> int:
        """Get output length."""
        return self.data.get_output_len()

    def get_token_ids(self) -> List[int]:
        """Get all token IDs."""
        return self.data.get_token_ids()

    def get_last_token_id(self) -> int:
        """Get last token ID."""
        return self.data.get_last_token_id()

    def append_token_id(self, token_id: int, logprob: float = 0.0) -> None:
        """Append token to sequence."""
        self.data.append_token_id(token_id, logprob)
        self._update_num_blocks()

    def fork(self, new_seq_id: int) -> "Sequence":
        """Fork this sequence (for beam search)."""
        new_data = SequenceData(
            prompt_token_ids=self.data.prompt_token_ids.copy(),
            output_token_ids=self.data.output_token_ids.copy(),
            cumulative_logprob=self.data.cumulative_logprob,
            num_computed_tokens=self.data.num_computed_tokens,
        )
        return Sequence(
            seq_id=new_seq_id,
            data=new_data,
            status=self.status,
            logical_token_blocks=self.logical_token_blocks,
            prefix_cache_hit_blocks=self.prefix_cache_hit_blocks,
            parent_seq_id=self.seq_id,
        )

    def __hash__(self) -> int:
        return hash(self.seq_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence):
            return False
        return self.seq_id == other.seq_id


@dataclass
class SequenceGroup:
    """A group of sequences sharing the same prompt.

    Used for beam search where multiple beams share the same prompt.
    For simple sampling, contains a single sequence.
    """

    request_id: str
    sequences: List[Sequence]
    arrival_time: float = field(default_factory=time.time)

    # Sampling parameters (stored separately, not in this class)
    sampling_params_id: Optional[int] = None

    # Generation state
    prompt_logprobs: Optional[List[Dict[int, float]]] = None
    is_prompt: bool = True  # Still in prefill phase
    num_prefill_tokens: int = 0

    # Prefix caching
    prefix_block_ids: Optional[List[int]] = None

    def __post_init__(self):
        if not self.sequences:
            raise ValueError("SequenceGroup must have at least one sequence")
        # Set num_prefill_tokens from first sequence
        self.num_prefill_tokens = self.sequences[0].get_prompt_len()

    def get_seqs(
        self, status: Optional[SequenceStatus] = None
    ) -> List[Sequence]:
        """Get sequences, optionally filtered by status."""
        if status is None:
            return self.sequences
        return [seq for seq in self.sequences if seq.status == status]

    def get_unfinished_seqs(self) -> List[Sequence]:
        """Get all unfinished sequences."""
        return [seq for seq in self.sequences if not seq.is_finished()]

    def get_finished_seqs(self) -> List[Sequence]:
        """Get all finished sequences."""
        return [seq for seq in self.sequences if seq.is_finished()]

    def is_finished(self) -> bool:
        """Check if all sequences are finished."""
        return all(seq.is_finished() for seq in self.sequences)

    def num_seqs(self, status: Optional[SequenceStatus] = None) -> int:
        """Get number of sequences."""
        return len(self.get_seqs(status))

    def num_unfinished_seqs(self) -> int:
        """Get number of unfinished sequences."""
        return len(self.get_unfinished_seqs())

    def get_max_num_running_seqs(self) -> int:
        """Get maximum number of sequences that could be running.

        Used for memory allocation planning.
        """
        if self.is_prompt:
            # During prefill, only one sequence runs
            return 1
        # During decode, all unfinished sequences run
        return self.num_unfinished_seqs()

    def find_seq(self, seq_id: int) -> Optional[Sequence]:
        """Find sequence by ID."""
        for seq in self.sequences:
            if seq.seq_id == seq_id:
                return seq
        return None

    def add_sequence(self, seq: Sequence) -> None:
        """Add a sequence to the group."""
        self.sequences.append(seq)

    def remove_sequence(self, seq_id: int) -> None:
        """Remove a sequence from the group."""
        self.sequences = [s for s in self.sequences if s.seq_id != seq_id]

    def get_prompt_token_ids(self) -> List[int]:
        """Get the prompt token IDs (same for all sequences)."""
        return self.sequences[0].data.prompt_token_ids

    def get_last_latency(self, now: float) -> float:
        """Get latency since arrival."""
        return now - self.arrival_time


@dataclass
class SequenceGroupMetadata:
    """Metadata for a sequence group needed for execution.

    This is passed to the model runner for forward pass.
    """

    request_id: str
    is_prompt: bool
    seq_data: Dict[int, SequenceData]  # seq_id -> SequenceData
    block_tables: Dict[int, List[int]]  # seq_id -> list of physical block IDs

    # Sampling params reference
    sampling_params_id: int = 0

    # Chunked prefill info
    token_chunk_size: Optional[int] = None

    # Prefix caching
    computed_block_nums: Optional[List[int]] = None

    # Speculative decoding
    do_speculative: bool = False

    def get_num_seqs(self) -> int:
        """Get number of sequences."""
        return len(self.seq_data)

    def get_seq_ids(self) -> List[int]:
        """Get all sequence IDs."""
        return list(self.seq_data.keys())
