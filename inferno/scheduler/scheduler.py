"""Continuous batching scheduler.

This is the core scheduler that implements continuous batching,
coordinating between the waiting queue, running sequences,
and memory management.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Set, Tuple, Deque, Iterable
from collections import deque
from enum import Enum, auto
import time

from inferno.core.config import SchedulerConfig, CacheConfig
from inferno.core.request import (
    Sequence,
    SequenceGroup,
    SequenceStatus,
    SequenceGroupMetadata,
    SequenceData,
)
from inferno.memory.block_manager import BlockSpaceManager, AllocStatus
from inferno.scheduler.policy import (
    SchedulingPolicy,
    FCFSPolicy,
    PreemptionPolicy,
)
from inferno.scheduler.batch import (
    SchedulerBatch,
    SchedulerOutputs,
    SchedulingBudget,
    ChunkedPrefillState,
    BatchBuilder,
)
from inferno.sampling.params import SamplingParams
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class PreemptionMode(Enum):
    """How to handle preemption."""

    SWAP = auto()  # Swap to CPU
    RECOMPUTE = auto()  # Discard and recompute


@dataclass
class SchedulerState:
    """Current state of the scheduler."""

    waiting: Deque[SequenceGroup] = field(default_factory=deque)
    running: List[SequenceGroup] = field(default_factory=list)
    swapped: List[SequenceGroup] = field(default_factory=list)

    # Chunked prefill tracking
    chunked_prefill_states: Dict[str, ChunkedPrefillState] = field(
        default_factory=dict
    )

    def get_num_unfinished_seqs(self) -> int:
        """Get total unfinished sequences."""
        total = 0
        for sg in self.waiting:
            total += sg.num_unfinished_seqs()
        for sg in self.running:
            total += sg.num_unfinished_seqs()
        for sg in self.swapped:
            total += sg.num_unfinished_seqs()
        return total


class ContinuousBatchingScheduler:
    """Continuous batching scheduler.

    Implements the vLLM-style continuous batching algorithm:
    1. Never wait for a batch to complete
    2. Schedule decode tokens first (one per running sequence)
    3. Fill remaining budget with prefill tokens
    4. Chunk large prefills to maintain decode latency
    5. Preempt when memory exhausted

    Attributes:
        config: Scheduler configuration.
        cache_config: Cache configuration.
        block_manager: Block space manager.
        policy: Scheduling policy.
    """

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        block_manager: BlockSpaceManager,
        policy: Optional[SchedulingPolicy] = None,
    ):
        """Initialize the scheduler.

        Args:
            scheduler_config: Scheduler configuration.
            cache_config: Cache configuration.
            block_manager: Block space manager for memory.
            policy: Scheduling policy (default: FCFS).
        """
        self.config = scheduler_config
        self.cache_config = cache_config
        self.block_manager = block_manager
        self.policy = policy or FCFSPolicy()
        self.preemption_policy = PreemptionPolicy()

        # Scheduler state
        self.state = SchedulerState()

        # Sampling params storage
        self._sampling_params: Dict[str, SamplingParams] = {}

        # Batch builder
        self.batch_builder = BatchBuilder(block_size=cache_config.block_size)

        # Preemption mode
        self.preemption_mode = PreemptionMode.RECOMPUTE
        if scheduler_config.preemption_mode == "swap":
            self.preemption_mode = PreemptionMode.SWAP

        # Statistics
        self.num_cumulative_preemptions = 0

        logger.info(
            f"Initialized scheduler: max_num_seqs={scheduler_config.max_num_seqs}, "
            f"max_num_batched_tokens={scheduler_config.max_num_batched_tokens}"
        )

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: List[int],
        sampling_params: SamplingParams,
        arrival_time: Optional[float] = None,
    ) -> None:
        """Add a new request to the scheduler.

        Args:
            request_id: Unique request ID.
            prompt_token_ids: Tokenized prompt.
            sampling_params: Sampling parameters.
            arrival_time: Request arrival time.
        """
        if arrival_time is None:
            arrival_time = time.time()

        # Create sequence
        seq_id = hash(request_id) % (2**31)  # Simple unique ID
        seq_data = SequenceData(prompt_token_ids=prompt_token_ids)
        seq = Sequence(seq_id=seq_id, data=seq_data)

        # Create sequence group
        seq_group = SequenceGroup(
            request_id=request_id,
            sequences=[seq],
            arrival_time=arrival_time,
        )

        # Store sampling params
        self._sampling_params[request_id] = sampling_params

        # Add to waiting queue
        self.state.waiting.append(seq_group)

        logger.debug(
            f"Added request {request_id}: {len(prompt_token_ids)} tokens"
        )

    def abort_request(self, request_id: str) -> None:
        """Abort a request.

        Args:
            request_id: Request ID to abort.
        """
        # Check waiting queue
        self.state.waiting = deque(
            sg for sg in self.state.waiting
            if sg.request_id != request_id
        )

        # Check running
        for seq_group in self.state.running:
            if seq_group.request_id == request_id:
                for seq in seq_group.sequences:
                    seq.status = SequenceStatus.FINISHED_ABORTED
                self.block_manager.free_seq_group(seq_group)

        self.state.running = [
            sg for sg in self.state.running
            if sg.request_id != request_id
        ]

        # Check swapped
        self.state.swapped = [
            sg for sg in self.state.swapped
            if sg.request_id != request_id
        ]

        # Clean up
        self._sampling_params.pop(request_id, None)
        self.state.chunked_prefill_states.pop(request_id, None)

        logger.debug(f"Aborted request {request_id}")

    def has_unfinished_requests(self) -> bool:
        """Check if there are any unfinished requests."""
        return (
            len(self.state.waiting) > 0
            or len(self.state.running) > 0
            or len(self.state.swapped) > 0
        )

    def get_num_unfinished_requests(self) -> int:
        """Get number of unfinished requests."""
        return (
            len(self.state.waiting)
            + len(self.state.running)
            + len(self.state.swapped)
        )

    def schedule(self) -> SchedulerOutputs:
        """Schedule the next batch.

        This is the main scheduling function that:
        1. Tries to swap in swapped sequences
        2. Schedules running sequences for decode
        3. Schedules waiting sequences for prefill
        4. Handles preemption if needed

        Returns:
            SchedulerOutputs with the batch and scheduling info.
        """
        outputs = SchedulerOutputs(
            scheduled_batch=SchedulerBatch()
        )

        # Budget for this iteration
        budget = SchedulingBudget(
            token_budget=self.config.max_num_batched_tokens,
            max_num_seqs=self.config.max_num_seqs,
        )

        # Track block operations
        blocks_to_swap_in: Dict[int, int] = {}
        blocks_to_swap_out: Dict[int, int] = {}
        blocks_to_copy: Dict[int, int] = {}

        # Phase 1: Try to swap in swapped sequences
        if self.state.swapped:
            self._schedule_swapped(
                budget, blocks_to_swap_in, outputs
            )

        # Phase 2: Schedule running sequences (decode)
        running_scheduled = self._schedule_running(
            budget, blocks_to_copy, outputs
        )

        # Phase 3: Schedule waiting sequences (prefill)
        if budget.remaining_tokens > 0 and budget.remaining_seqs > 0:
            self._schedule_waiting(budget, outputs)

        # Build the batch
        batch = self._build_batch(
            running_scheduled,
            blocks_to_swap_in,
            blocks_to_swap_out,
            blocks_to_copy,
        )
        outputs.scheduled_batch = batch
        outputs.num_batched_tokens = batch.get_num_tokens()

        return outputs

    def _schedule_swapped(
        self,
        budget: SchedulingBudget,
        blocks_to_swap_in: Dict[int, int],
        outputs: SchedulerOutputs,
    ) -> None:
        """Schedule swapped sequences to swap back in."""
        swapped_to_remove = []

        for seq_group in self.state.swapped:
            if not budget.can_schedule(1, seq_group.num_unfinished_seqs()):
                break

            # Check if we can swap in
            if not self.block_manager.can_swap_in(seq_group):
                break

            # Swap in
            mapping = self.block_manager.swap_in(seq_group)
            blocks_to_swap_in.update(mapping)

            # Move to running
            self.state.running.append(seq_group)
            swapped_to_remove.append(seq_group)

            budget.add_num_seqs(seq_group.num_unfinished_seqs())
            budget.add_num_batched_tokens(seq_group.num_unfinished_seqs())

        # Remove swapped-in sequences from swapped list
        for sg in swapped_to_remove:
            self.state.swapped.remove(sg)

    def _schedule_running(
        self,
        budget: SchedulingBudget,
        blocks_to_copy: Dict[int, int],
        outputs: SchedulerOutputs,
    ) -> List[Tuple[SequenceGroup, Dict[int, List[int]]]]:
        """Schedule running sequences for decode.

        Returns:
            List of (seq_group, block_tables) for scheduled sequences.
        """
        scheduled = []
        preempted = []

        for seq_group in self.state.running:
            num_seqs = seq_group.num_unfinished_seqs()

            if not budget.can_schedule(num_seqs, num_seqs):
                # Need to preempt
                preempted.append(seq_group)
                continue

            # Check if we can append slots for new tokens
            while not self.block_manager.can_append_slot(seq_group):
                # Need to preempt something
                victim = self._preempt_one(outputs)
                if victim is None:
                    # Can't preempt anymore, preempt this one
                    preempted.append(seq_group)
                    break
            else:
                # Can schedule this sequence
                block_tables = {}
                for seq in seq_group.get_unfinished_seqs():
                    block_tables[seq.seq_id] = (
                        self.block_manager.get_block_table_ids(seq.seq_id)
                    )

                scheduled.append((seq_group, block_tables))
                budget.add_num_seqs(num_seqs)
                budget.add_num_batched_tokens(num_seqs)  # One token per seq

        # Handle preemptions
        for seq_group in preempted:
            self._preempt_seq_group(seq_group, outputs)
            self.state.running.remove(seq_group)

        return scheduled

    def _schedule_waiting(
        self,
        budget: SchedulingBudget,
        outputs: SchedulerOutputs,
    ) -> List[Tuple[SequenceGroup, Dict[int, List[int]], int]]:
        """Schedule waiting sequences for prefill.

        Returns:
            List of (seq_group, block_tables, num_tokens) scheduled.
        """
        scheduled = []
        waiting_to_remove = []

        # Sort waiting queue by policy
        sorted_waiting = self.policy.sort_requests(list(self.state.waiting))

        for seq_group in sorted_waiting:
            prompt_len = seq_group.sequences[0].get_prompt_len()

            # Check chunked prefill
            chunk_size = prompt_len
            if self.config.enable_chunked_prefill:
                max_chunk = self.config.chunked_prefill_size or budget.remaining_tokens
                chunk_size = min(prompt_len, max_chunk, budget.remaining_tokens)

            if not budget.can_schedule(chunk_size, 1):
                continue

            # Check if we can allocate blocks
            alloc_status = self.block_manager.can_allocate(seq_group)

            if alloc_status == AllocStatus.NEVER:
                # Request can never be satisfied, abort
                logger.warning(
                    f"Request {seq_group.request_id} requires too many blocks"
                )
                for seq in seq_group.sequences:
                    seq.status = SequenceStatus.FINISHED_ABORTED
                waiting_to_remove.append(seq_group)
                continue

            if alloc_status == AllocStatus.LATER:
                # Not enough memory now, try to preempt
                if not self._preempt_for_prefill(seq_group, outputs):
                    continue

            # Allocate blocks
            self.block_manager.allocate(seq_group)

            # Get block tables
            block_tables = {}
            for seq in seq_group.sequences:
                block_tables[seq.seq_id] = (
                    self.block_manager.get_block_table_ids(seq.seq_id)
                )

            # Handle chunked prefill
            actual_tokens = chunk_size
            if chunk_size < prompt_len:
                # Create chunked prefill state
                state = ChunkedPrefillState(
                    seq_group=seq_group,
                    total_tokens=prompt_len,
                )
                state.get_next_chunk(chunk_size)
                self.state.chunked_prefill_states[seq_group.request_id] = state
                actual_tokens = chunk_size
            else:
                actual_tokens = prompt_len

            scheduled.append((seq_group, block_tables, actual_tokens))
            waiting_to_remove.append(seq_group)

            # Move to running
            seq_group.is_prompt = True
            self.state.running.append(seq_group)

            budget.add_num_seqs(1)
            budget.add_num_batched_tokens(actual_tokens)

        # Remove scheduled from waiting
        for sg in waiting_to_remove:
            if sg in self.state.waiting:
                self.state.waiting.remove(sg)

        return scheduled

    def _preempt_one(
        self,
        outputs: SchedulerOutputs,
    ) -> Optional[SequenceGroup]:
        """Preempt one sequence group.

        Returns:
            Preempted sequence group, or None if none available.
        """
        victim = self.preemption_policy.select_victim(self.state.running)
        if victim is None:
            return None

        self._preempt_seq_group(victim, outputs)
        self.state.running.remove(victim)
        return victim

    def _preempt_seq_group(
        self,
        seq_group: SequenceGroup,
        outputs: SchedulerOutputs,
    ) -> None:
        """Preempt a sequence group."""
        self.num_cumulative_preemptions += 1

        if self.preemption_mode == PreemptionMode.SWAP:
            # Swap to CPU
            if self.block_manager.can_swap_out(seq_group):
                mapping = self.block_manager.swap_out(seq_group)
                outputs.scheduled_batch.blocks_to_swap_out.update(mapping)
                self.state.swapped.append(seq_group)
                outputs.swapped_out.append(seq_group)
            else:
                # Can't swap, recompute instead
                self._preempt_recompute(seq_group, outputs)
        else:
            self._preempt_recompute(seq_group, outputs)

    def _preempt_recompute(
        self,
        seq_group: SequenceGroup,
        outputs: SchedulerOutputs,
    ) -> None:
        """Preempt by freeing blocks (will need recompute later)."""
        self.block_manager.free_seq_group(seq_group)

        # Reset sequences
        for seq in seq_group.sequences:
            seq.status = SequenceStatus.WAITING

        # Put back in waiting queue (at front for fairness)
        self.state.waiting.appendleft(seq_group)
        outputs.preempted.append(seq_group)

    def _preempt_for_prefill(
        self,
        seq_group: SequenceGroup,
        outputs: SchedulerOutputs,
    ) -> bool:
        """Try to preempt running sequences to make room for prefill.

        Returns:
            True if preemption was successful.
        """
        # Try to preempt until we have enough memory
        while self.block_manager.can_allocate(seq_group) == AllocStatus.LATER:
            victim = self._preempt_one(outputs)
            if victim is None:
                return False

        return self.block_manager.can_allocate(seq_group) == AllocStatus.OK

    def _build_batch(
        self,
        running_scheduled: List[Tuple[SequenceGroup, Dict[int, List[int]]]],
        blocks_to_swap_in: Dict[int, int],
        blocks_to_swap_out: Dict[int, int],
        blocks_to_copy: Dict[int, int],
    ) -> SchedulerBatch:
        """Build the final batch from scheduled sequences."""
        metadata_list = []
        num_prefill_tokens = 0
        num_decode_tokens = 0

        # Add running sequences (decode)
        for seq_group, block_tables in running_scheduled:
            seq_data = {}
            for seq in seq_group.get_unfinished_seqs():
                seq_data[seq.seq_id] = seq.data

            is_prompt = seq_group.is_prompt

            # Check for chunked prefill
            chunk_size = None
            if seq_group.request_id in self.state.chunked_prefill_states:
                state = self.state.chunked_prefill_states[seq_group.request_id]
                chunk_size = state.current_chunk_size
                is_prompt = True

            metadata = SequenceGroupMetadata(
                request_id=seq_group.request_id,
                is_prompt=is_prompt,
                seq_data=seq_data,
                block_tables=block_tables,
                token_chunk_size=chunk_size,
            )
            metadata_list.append(metadata)

            if is_prompt:
                if chunk_size:
                    num_prefill_tokens += chunk_size
                else:
                    num_prefill_tokens += seq_group.sequences[0].get_prompt_len()
            else:
                num_decode_tokens += seq_group.num_unfinished_seqs()

        return SchedulerBatch(
            seq_group_metadata_list=metadata_list,
            prompt_run=num_prefill_tokens > 0,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            blocks_to_swap_in=blocks_to_swap_in,
            blocks_to_swap_out=blocks_to_swap_out,
            blocks_to_copy=blocks_to_copy,
        )

    def update_after_step(
        self,
        seq_groups: List[SequenceGroup],
    ) -> Tuple[List[SequenceGroup], List[int]]:
        """Update state after a forward step.

        Args:
            seq_groups: Sequence groups that were processed.

        Returns:
            Tuple of (finished_seq_groups, freed_block_ids).
            The freed_block_ids should be used to clear KV cache for
            deterministic behavior.
        """
        finished = []
        freed_block_ids = []

        for seq_group in seq_groups:
            # Update chunked prefill state
            if seq_group.request_id in self.state.chunked_prefill_states:
                state = self.state.chunked_prefill_states[seq_group.request_id]
                state.complete_chunk()

                if state.is_complete:
                    # Prefill done, transition to decode
                    seq_group.is_prompt = False
                    del self.state.chunked_prefill_states[seq_group.request_id]
            elif seq_group.is_prompt:
                # Single-chunk prefill done
                seq_group.is_prompt = False

            # Check if finished
            if seq_group.is_finished():
                finished.append(seq_group)
                # Get freed block IDs for KV cache invalidation
                blocks = self.block_manager.free_seq_group(seq_group)
                freed_block_ids.extend(blocks)
                if seq_group in self.state.running:
                    self.state.running.remove(seq_group)
                self._sampling_params.pop(seq_group.request_id, None)

        return finished, freed_block_ids

    def get_sampling_params(self, request_id: str) -> Optional[SamplingParams]:
        """Get sampling params for a request."""
        return self._sampling_params.get(request_id)

    def free_finished_seq_groups(self) -> List[SequenceGroup]:
        """Free all finished sequence groups.

        Returns:
            List of freed sequence groups.
        """
        finished = []

        for seq_group in list(self.state.running):
            if seq_group.is_finished():
                finished.append(seq_group)
                self.block_manager.free_seq_group(seq_group)
                self.state.running.remove(seq_group)
                self._sampling_params.pop(seq_group.request_id, None)

        return finished


# Alias for convenience
Scheduler = ContinuousBatchingScheduler
