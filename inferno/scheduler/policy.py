"""Scheduling policies for request ordering.

This module defines various policies for ordering requests
in the scheduling queue.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Callable, Any
from enum import Enum, auto

from inferno.core.request import SequenceGroup


class PolicyType(Enum):
    """Types of scheduling policies."""

    FCFS = auto()  # First Come First Served
    PRIORITY = auto()  # Priority-based
    SHORTEST_FIRST = auto()  # Shortest job first
    FAIR = auto()  # Fair scheduling


class SchedulingPolicy(ABC):
    """Abstract base class for scheduling policies."""

    @abstractmethod
    def sort_requests(
        self,
        requests: List[SequenceGroup],
    ) -> List[SequenceGroup]:
        """Sort requests according to policy.

        Args:
            requests: List of sequence groups to sort.

        Returns:
            Sorted list of sequence groups.
        """
        pass

    @abstractmethod
    def get_priority(self, request: SequenceGroup) -> float:
        """Get priority score for a request.

        Higher score = higher priority.

        Args:
            request: Sequence group to score.

        Returns:
            Priority score.
        """
        pass


class FCFSPolicy(SchedulingPolicy):
    """First Come First Served policy.

    Processes requests in order of arrival time.
    This is the default policy for most serving scenarios.
    """

    def sort_requests(
        self,
        requests: List[SequenceGroup],
    ) -> List[SequenceGroup]:
        """Sort by arrival time (earliest first)."""
        return sorted(requests, key=lambda r: r.arrival_time)

    def get_priority(self, request: SequenceGroup) -> float:
        """Priority is negative arrival time (earlier = higher)."""
        return -request.arrival_time


class PriorityPolicy(SchedulingPolicy):
    """Priority-based scheduling policy.

    Supports custom priority functions and priority levels.
    """

    def __init__(
        self,
        priority_fn: Optional[Callable[[SequenceGroup], float]] = None,
    ):
        """Initialize with optional custom priority function.

        Args:
            priority_fn: Function that returns priority for a request.
                        Higher value = higher priority.
        """
        self.priority_fn = priority_fn or self._default_priority

    def _default_priority(self, request: SequenceGroup) -> float:
        """Default priority based on waiting time."""
        import time
        return time.time() - request.arrival_time

    def sort_requests(
        self,
        requests: List[SequenceGroup],
    ) -> List[SequenceGroup]:
        """Sort by priority (highest first)."""
        return sorted(
            requests,
            key=lambda r: self.priority_fn(r),
            reverse=True,
        )

    def get_priority(self, request: SequenceGroup) -> float:
        """Get priority score."""
        return self.priority_fn(request)


class ShortestFirstPolicy(SchedulingPolicy):
    """Shortest Job First policy.

    Prioritizes requests with shorter estimated completion time.
    Good for minimizing average latency.
    """

    def __init__(self, max_tokens_estimate: int = 100):
        """Initialize with max tokens estimate.

        Args:
            max_tokens_estimate: Default max tokens if not specified.
        """
        self.max_tokens_estimate = max_tokens_estimate

    def _estimate_length(self, request: SequenceGroup) -> int:
        """Estimate total length of request."""
        # Use prompt length as proxy for now
        # Could be improved with more sophisticated estimation
        return request.sequences[0].get_prompt_len()

    def sort_requests(
        self,
        requests: List[SequenceGroup],
    ) -> List[SequenceGroup]:
        """Sort by estimated length (shortest first)."""
        return sorted(requests, key=self._estimate_length)

    def get_priority(self, request: SequenceGroup) -> float:
        """Priority is negative length (shorter = higher)."""
        return -self._estimate_length(request)


class FairPolicy(SchedulingPolicy):
    """Fair scheduling policy.

    Attempts to give equal service to all requests,
    balancing between new and running requests.
    """

    def __init__(self, fairness_factor: float = 0.5):
        """Initialize with fairness factor.

        Args:
            fairness_factor: Weight between FCFS (0) and equal service (1).
        """
        self.fairness_factor = fairness_factor
        self._tokens_served: dict = {}  # request_id -> tokens served

    def _get_service_score(self, request: SequenceGroup) -> float:
        """Calculate service score based on tokens already served."""
        tokens_served = self._tokens_served.get(request.request_id, 0)
        return tokens_served

    def sort_requests(
        self,
        requests: List[SequenceGroup],
    ) -> List[SequenceGroup]:
        """Sort by combined arrival time and service score."""
        import time
        now = time.time()

        def score(r):
            wait_time = now - r.arrival_time
            service = self._get_service_score(r)
            # Balance waiting time against service received
            return (
                wait_time * (1 - self.fairness_factor)
                - service * self.fairness_factor
            )

        return sorted(requests, key=score, reverse=True)

    def get_priority(self, request: SequenceGroup) -> float:
        """Get combined priority score."""
        import time
        wait_time = time.time() - request.arrival_time
        service = self._get_service_score(request)
        return wait_time - service * self.fairness_factor

    def update_service(self, request_id: str, tokens: int) -> None:
        """Update tokens served for a request."""
        self._tokens_served[request_id] = (
            self._tokens_served.get(request_id, 0) + tokens
        )

    def remove_request(self, request_id: str) -> None:
        """Remove request from tracking."""
        self._tokens_served.pop(request_id, None)


@dataclass
class PreemptionConfig:
    """Configuration for preemption behavior."""

    mode: str = "recompute"  # "recompute" or "swap"
    max_preemptions: int = 10  # Max preemptions before abort
    preemption_delay: float = 0.0  # Delay before preemption eligible


class PreemptionPolicy:
    """Policy for preemption decisions.

    Determines which sequences to preempt when memory is exhausted.
    """

    def __init__(self, config: Optional[PreemptionConfig] = None):
        """Initialize preemption policy.

        Args:
            config: Preemption configuration.
        """
        self.config = config or PreemptionConfig()
        self._preemption_counts: dict = {}  # seq_id -> count

    def select_victim(
        self,
        running: List[SequenceGroup],
    ) -> Optional[SequenceGroup]:
        """Select a sequence group to preempt.

        Strategy: Preempt the most recently added sequence
        (least work done, fairness to longer-running requests).

        Args:
            running: Currently running sequence groups.

        Returns:
            Sequence group to preempt, or None if none eligible.
        """
        if not running:
            return None

        # Filter out sequences that have been preempted too many times
        eligible = [
            sg for sg in running
            if self._preemption_counts.get(sg.request_id, 0)
            < self.config.max_preemptions
        ]

        if not eligible:
            return None

        # Select most recently added (LIFO for preemption)
        victim = max(eligible, key=lambda sg: sg.arrival_time)
        return victim

    def record_preemption(self, request_id: str) -> int:
        """Record a preemption and return count."""
        count = self._preemption_counts.get(request_id, 0) + 1
        self._preemption_counts[request_id] = count
        return count

    def clear_preemption(self, request_id: str) -> None:
        """Clear preemption count for a request."""
        self._preemption_counts.pop(request_id, None)

    def should_abort(self, request_id: str) -> bool:
        """Check if request should be aborted due to preemptions."""
        return (
            self._preemption_counts.get(request_id, 0)
            >= self.config.max_preemptions
        )
