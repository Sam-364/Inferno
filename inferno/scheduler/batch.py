"""Batch construction for the scheduler.

This module defines the batch structures that are output by
the scheduler and consumed by the model runner.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Set, Tuple, Any

from inferno.core.request import SequenceGroup, SequenceGroupMetadata, SequenceData


@dataclass
class SchedulerBatch:
    """A batch of sequences to be processed.

    Contains all information needed for the model runner to
    execute a forward pass.

    Attributes:
        seq_group_metadata_list: Metadata for each sequence group.
        prompt_run: Whether this is a prefill batch.
        num_prefill_tokens: Total prefill tokens in batch.
        num_decode_tokens: Total decode tokens in batch.
        blocks_to_swap_in: GPU block -> CPU block mapping for swap-in.
        blocks_to_swap_out: CPU block -> GPU block mapping for swap-out.
        blocks_to_copy: Source -> dest block mapping for CoW.
    """

    seq_group_metadata_list: List[SequenceGroupMetadata] = field(
        default_factory=list
    )
    prompt_run: bool = False
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    blocks_to_swap_in: Dict[int, int] = field(default_factory=dict)
    blocks_to_swap_out: Dict[int, int] = field(default_factory=dict)
    blocks_to_copy: Dict[int, int] = field(default_factory=dict)

    def is_empty(self) -> bool:
        """Check if batch is empty."""
        return len(self.seq_group_metadata_list) == 0

    def get_num_sequences(self) -> int:
        """Get total number of sequences."""
        return sum(
            m.get_num_seqs() for m in self.seq_group_metadata_list
        )

    def get_num_tokens(self) -> int:
        """Get total number of tokens to process."""
        return self.num_prefill_tokens + self.num_decode_tokens

    def get_request_ids(self) -> List[str]:
        """Get list of request IDs in batch."""
        return [m.request_id for m in self.seq_group_metadata_list]


@dataclass
class SchedulerOutputs:
    """Complete outputs from a scheduler step.

    Contains the batch to process plus additional scheduling
    information like preempted/swapped sequences.

    Attributes:
        scheduled_batch: Batch to be processed.
        preempted: Sequence groups that were preempted.
        swapped_out: Sequence groups swapped to CPU.
        num_batched_tokens: Tokens in this batch.
        finished_requests: Requests that finished this step.
    """

    scheduled_batch: SchedulerBatch
    preempted: List[SequenceGroup] = field(default_factory=list)
    swapped_out: List[SequenceGroup] = field(default_factory=list)
    num_batched_tokens: int = 0
    finished_requests: List[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """Check if there's nothing to process."""
        return self.scheduled_batch.is_empty()

    @property
    def has_preemptions(self) -> bool:
        """Check if any preemptions occurred."""
        return len(self.preempted) > 0 or len(self.swapped_out) > 0


@dataclass
class SchedulingBudget:
    """Budget constraints for scheduling.

    Tracks remaining capacity for tokens and sequences
    during batch construction.
    """

    token_budget: int
    max_num_seqs: int
    _num_batched_tokens: int = 0
    _num_curr_seqs: int = 0

    def can_schedule(
        self,
        num_new_tokens: int,
        num_new_seqs: int = 1,
    ) -> bool:
        """Check if we can schedule more work."""
        return (
            self._num_batched_tokens + num_new_tokens <= self.token_budget
            and self._num_curr_seqs + num_new_seqs <= self.max_num_seqs
        )

    def add_num_batched_tokens(self, num_tokens: int) -> None:
        """Add tokens to budget."""
        self._num_batched_tokens += num_tokens

    def add_num_seqs(self, num_seqs: int) -> None:
        """Add sequences to budget."""
        self._num_curr_seqs += num_seqs

    @property
    def remaining_tokens(self) -> int:
        """Get remaining token budget."""
        return self.token_budget - self._num_batched_tokens

    @property
    def remaining_seqs(self) -> int:
        """Get remaining sequence budget."""
        return self.max_num_seqs - self._num_curr_seqs

    @property
    def num_batched_tokens(self) -> int:
        """Get current batched tokens."""
        return self._num_batched_tokens

    @property
    def num_curr_seqs(self) -> int:
        """Get current sequences."""
        return self._num_curr_seqs


@dataclass
class ChunkedPrefillState:
    """State for chunked prefill handling.

    Tracks progress through large prefills that are
    broken into chunks.
    """

    seq_group: SequenceGroup
    total_tokens: int
    processed_tokens: int = 0
    current_chunk_size: int = 0

    @property
    def remaining_tokens(self) -> int:
        """Get remaining tokens to process."""
        return self.total_tokens - self.processed_tokens

    @property
    def is_complete(self) -> bool:
        """Check if prefill is complete."""
        return self.processed_tokens >= self.total_tokens

    def get_next_chunk(self, max_chunk_size: int) -> int:
        """Get size of next chunk to process."""
        remaining = self.remaining_tokens
        chunk_size = min(remaining, max_chunk_size)
        self.current_chunk_size = chunk_size
        return chunk_size

    def complete_chunk(self) -> None:
        """Mark current chunk as complete."""
        self.processed_tokens += self.current_chunk_size
        self.current_chunk_size = 0


class BatchBuilder:
    """Helper for constructing batches.

    Provides utilities for building SchedulerBatch instances
    with proper metadata.
    """

    def __init__(
        self,
        block_size: int = 16,
    ):
        self.block_size = block_size

    def build_metadata(
        self,
        seq_group: SequenceGroup,
        block_tables: Dict[int, List[int]],
        is_prompt: bool = False,
        token_chunk_size: Optional[int] = None,
    ) -> SequenceGroupMetadata:
        """Build metadata for a sequence group.

        Args:
            seq_group: The sequence group.
            block_tables: Block tables for each sequence.
            is_prompt: Whether this is prefill.
            token_chunk_size: Chunk size for chunked prefill.

        Returns:
            SequenceGroupMetadata for execution.
        """
        seq_data = {}
        for seq in seq_group.sequences:
            seq_data[seq.seq_id] = seq.data

        return SequenceGroupMetadata(
            request_id=seq_group.request_id,
            is_prompt=is_prompt,
            seq_data=seq_data,
            block_tables=block_tables,
            token_chunk_size=token_chunk_size,
        )

    def create_empty_batch(self) -> SchedulerBatch:
        """Create an empty batch."""
        return SchedulerBatch()

    def merge_batches(
        self,
        batches: List[SchedulerBatch],
    ) -> SchedulerBatch:
        """Merge multiple batches into one.

        Args:
            batches: List of batches to merge.

        Returns:
            Merged SchedulerBatch.
        """
        if not batches:
            return self.create_empty_batch()

        if len(batches) == 1:
            return batches[0]

        merged = SchedulerBatch()

        for batch in batches:
            merged.seq_group_metadata_list.extend(
                batch.seq_group_metadata_list
            )
            merged.num_prefill_tokens += batch.num_prefill_tokens
            merged.num_decode_tokens += batch.num_decode_tokens
            merged.blocks_to_swap_in.update(batch.blocks_to_swap_in)
            merged.blocks_to_swap_out.update(batch.blocks_to_swap_out)
            merged.blocks_to_copy.update(batch.blocks_to_copy)

        merged.prompt_run = any(b.prompt_run for b in batches)
        return merged
