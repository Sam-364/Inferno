"""Async wrapper for InfernoEngine.

Provides async/await interface for serving applications,
with streaming support for SSE.
"""

import asyncio
from typing import Optional, List, Union, AsyncIterator, Dict
from dataclasses import dataclass
import time

from inferno.core.config import EngineConfig
from inferno.core.engine import InfernoEngine
from inferno.core.output import RequestOutput
from inferno.sampling.params import SamplingParams
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AsyncEngineRequest:
    """Pending request in the async engine."""

    request_id: str
    prompt: Optional[str]
    prompt_token_ids: Optional[List[int]]
    sampling_params: SamplingParams
    arrival_time: float
    stream: bool = False
    finished: bool = False
    outputs: List[RequestOutput] = None

    def __post_init__(self):
        if self.outputs is None:
            self.outputs = []


class AsyncInfernoEngine:
    """Async wrapper for InfernoEngine.

    Provides async generation with streaming support.
    Suitable for use with FastAPI and other async frameworks.

    Example:
        ```python
        engine = AsyncInfernoEngine.from_model("meta-llama/Llama-2-7b-hf")
        await engine.initialize()

        # Non-streaming
        output = await engine.generate("Hello", SamplingParams(max_tokens=100))

        # Streaming
        async for output in engine.generate_stream("Hello", SamplingParams()):
            print(output.outputs[0].text)
        ```
    """

    def __init__(self, config: EngineConfig):
        """Initialize async engine.

        Args:
            config: Engine configuration.
        """
        self.config = config
        self._engine: Optional[InfernoEngine] = None

        # Async state
        self._background_loop_task: Optional[asyncio.Task] = None
        self._request_queue: asyncio.Queue = asyncio.Queue()
        self._pending_requests: Dict[str, AsyncEngineRequest] = {}
        self._request_events: Dict[str, asyncio.Event] = {}

        # Control
        self._running = False

    async def initialize(self) -> None:
        """Initialize the engine asynchronously."""
        if self._engine is not None:
            return

        # Create engine in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        self._engine = await loop.run_in_executor(
            None, lambda: InfernoEngine(self.config)
        )

        # Initialize engine
        await loop.run_in_executor(None, self._engine.initialize)

        # Start background loop
        self._running = True
        self._background_loop_task = asyncio.create_task(self._background_loop())

        logger.info("AsyncInfernoEngine initialized")

    async def shutdown(self) -> None:
        """Shutdown the engine."""
        self._running = False

        if self._background_loop_task:
            self._background_loop_task.cancel()
            try:
                await self._background_loop_task
            except asyncio.CancelledError:
                pass

        logger.info("AsyncInfernoEngine shutdown")

    async def generate(
        self,
        prompt: Optional[str] = None,
        prompt_token_ids: Optional[List[int]] = None,
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ) -> RequestOutput:
        """Generate completion (non-streaming).

        Args:
            prompt: Text prompt.
            prompt_token_ids: Pre-tokenized prompt.
            sampling_params: Sampling parameters.
            request_id: Optional request ID.

        Returns:
            RequestOutput with generated text.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()

        if request_id is None:
            request_id = f"async-{time.time()}-{id(prompt or prompt_token_ids)}"

        # Create request
        request = AsyncEngineRequest(
            request_id=request_id,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params,
            arrival_time=time.time(),
            stream=False,
        )

        # Create event for completion notification
        event = asyncio.Event()
        self._request_events[request_id] = event
        self._pending_requests[request_id] = request

        # Enqueue request
        await self._add_request(request)

        # Wait for completion
        await event.wait()

        # Get result
        result = self._pending_requests[request_id]
        del self._pending_requests[request_id]
        del self._request_events[request_id]

        if result.outputs:
            return result.outputs[-1]
        raise RuntimeError(f"Request {request_id} failed to produce output")

    async def generate_stream(
        self,
        prompt: Optional[str] = None,
        prompt_token_ids: Optional[List[int]] = None,
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ) -> AsyncIterator[RequestOutput]:
        """Generate completion with streaming.

        Yields intermediate outputs as tokens are generated.

        Args:
            prompt: Text prompt.
            prompt_token_ids: Pre-tokenized prompt.
            sampling_params: Sampling parameters.
            request_id: Optional request ID.

        Yields:
            RequestOutput after each generated token.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()

        if request_id is None:
            request_id = f"async-stream-{time.time()}-{id(prompt or prompt_token_ids)}"

        # Create request
        request = AsyncEngineRequest(
            request_id=request_id,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params,
            arrival_time=time.time(),
            stream=True,
        )

        # Create queue for streaming outputs
        output_queue: asyncio.Queue = asyncio.Queue()
        self._pending_requests[request_id] = request

        # Track output queue
        request._output_queue = output_queue

        # Enqueue request
        await self._add_request(request)

        # Yield outputs as they arrive
        while True:
            try:
                output = await asyncio.wait_for(output_queue.get(), timeout=30.0)
                yield output

                if output.finished:
                    break
            except asyncio.TimeoutError:
                logger.warning(f"Timeout waiting for output: {request_id}")
                break

        # Cleanup
        if request_id in self._pending_requests:
            del self._pending_requests[request_id]

    async def _add_request(self, request: AsyncEngineRequest) -> None:
        """Add request to the engine."""
        # Tokenize if needed
        if request.prompt_token_ids is None and request.prompt:
            loop = asyncio.get_event_loop()
            request.prompt_token_ids = await loop.run_in_executor(
                None,
                lambda: self._engine.tokenizer.encode(
                    request.prompt, add_special_tokens=True
                ),
            )

        # Add to scheduler
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self._engine.scheduler.add_request(
                request_id=request.request_id,
                prompt_token_ids=request.prompt_token_ids,
                sampling_params=request.sampling_params,
            ),
        )

    async def _background_loop(self) -> None:
        """Background loop that runs engine steps."""
        while self._running:
            try:
                # Check if there are pending requests
                if not self._engine.scheduler.has_unfinished_requests():
                    await asyncio.sleep(0.001)
                    continue

                # Run step in executor
                loop = asyncio.get_event_loop()
                outputs = await loop.run_in_executor(None, self._engine.step)

                # Process outputs
                for output in outputs:
                    request_id = output.request_id
                    if request_id in self._pending_requests:
                        request = self._pending_requests[request_id]
                        request.outputs.append(output)

                        if request.stream and hasattr(request, "_output_queue"):
                            await request._output_queue.put(output)

                        if output.finished:
                            request.finished = True
                            if request_id in self._request_events:
                                self._request_events[request_id].set()

            except Exception as e:
                logger.error(f"Error in background loop: {e}")
                await asyncio.sleep(0.1)

    async def abort_request(self, request_id: str) -> None:
        """Abort a request."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, lambda: self._engine.abort_request(request_id)
        )

        if request_id in self._pending_requests:
            del self._pending_requests[request_id]
        if request_id in self._request_events:
            self._request_events[request_id].set()
            del self._request_events[request_id]

    def get_num_unfinished_requests(self) -> int:
        """Get number of unfinished requests."""
        if self._engine is None:
            return 0
        return self._engine.get_num_unfinished_requests()

    @classmethod
    def from_model(
        cls,
        model_name_or_path: str,
        dtype: str = "auto",
        trust_remote_code: bool = False,
        gpu_memory_utilization: float = 0.9,
        **kwargs,
    ) -> "AsyncInfernoEngine":
        """Create async engine from model name.

        Args:
            model_name_or_path: HuggingFace model name or path.
            dtype: Data type for model weights.
            trust_remote_code: Whether to trust remote code.
            gpu_memory_utilization: Fraction of GPU memory for KV cache.
            **kwargs: Additional config options.

        Returns:
            AsyncInfernoEngine instance.
        """
        config = EngineConfig.from_model_name(
            model_name_or_path=model_name_or_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            gpu_memory_utilization=gpu_memory_utilization,
            **kwargs,
        )
        return cls(config)

    @property
    def tokenizer(self):
        """Get the tokenizer."""
        if self._engine is None:
            return None
        return self._engine.tokenizer
