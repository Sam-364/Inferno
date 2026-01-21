"""InfernoEngine - Main orchestrator for LLM inference.

Coordinates all components for high-throughput, low-latency
LLM inference with continuous batching.
"""

from typing import Optional, List, Dict, Union, Iterator, Tuple
from dataclasses import dataclass, field
import time
import uuid

import torch

from inferno.core.config import (
    EngineConfig,
    ModelConfig,
    CacheConfig,
    SchedulerConfig,
)
from inferno.core.request import (
    Sequence,
    SequenceGroup,
    SequenceStatus,
    SequenceData,
)
from inferno.core.output import (
    RequestOutput,
    CompletionOutput,
    SequenceOutput,
)
from inferno.sampling.params import SamplingParams
from inferno.sampling.sampler import Sampler, SamplingResult
from inferno.tokenizer.tokenizer import Tokenizer, get_tokenizer
from inferno.model.loader import ModelLoader
from inferno.model.runner import ModelRunner
from inferno.memory.block_manager import BlockSpaceManager
from inferno.scheduler.scheduler import ContinuousBatchingScheduler
from inferno.scheduler.batch import SchedulerBatch, SchedulerOutputs
from inferno.cache.prefix_cache import PrefixCacheManager
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EngineState:
    """Current state of the engine."""

    is_initialized: bool = False
    num_processed_requests: int = 0
    num_generated_tokens: int = 0
    start_time: Optional[float] = None


class InfernoEngine:
    """Main inference engine.

    Coordinates:
    - Model loading and execution
    - KV cache and memory management
    - Request scheduling with continuous batching
    - Prefix caching
    - Token sampling

    Example usage:
        ```python
        engine = InfernoEngine.from_model("meta-llama/Llama-2-7b-hf")
        outputs = engine.generate(
            prompts=["Hello, my name is"],
            sampling_params=SamplingParams(max_tokens=100),
        )
        for output in outputs:
            print(output.outputs[0].text)
        ```
    """

    def __init__(
        self,
        config: EngineConfig,
    ):
        """Initialize the inference engine.

        Args:
            config: Engine configuration.
        """
        self.config = config
        self.model_config = config.model_config
        self.cache_config = config.cache_config
        self.scheduler_config = config.scheduler_config

        # State
        self.state = EngineState()

        # Components (initialized lazily)
        self.tokenizer: Optional[Tokenizer] = None
        self.model: Optional[torch.nn.Module] = None
        self.model_runner: Optional[ModelRunner] = None
        self.block_manager: Optional[BlockSpaceManager] = None
        self.scheduler: Optional[ContinuousBatchingScheduler] = None
        self.sampler: Optional[Sampler] = None
        self.prefix_cache: Optional[PrefixCacheManager] = None

        # Request tracking
        self._request_counter = 0
        self._seq_counter = 0

        logger.info(f"Created InfernoEngine for {config.model_config.model_name_or_path}")

    def initialize(self) -> None:
        """Initialize all engine components.

        This loads the model, initializes KV cache, and sets up
        the scheduler. Can be called explicitly or is called
        automatically on first generate() call.
        """
        if self.state.is_initialized:
            return

        logger.info("Initializing engine...")
        start_time = time.time()

        # Initialize tokenizer
        self._init_tokenizer()

        # Load model
        self._init_model()

        # Initialize memory management
        self._init_memory()

        # Initialize scheduler
        self._init_scheduler()

        # Initialize sampler
        self._init_sampler()

        # Initialize prefix cache if enabled
        if self.cache_config.enable_prefix_caching:
            self._init_prefix_cache()

        self.state.is_initialized = True
        self.state.start_time = time.time()

        elapsed = time.time() - start_time
        logger.info(f"Engine initialized in {elapsed:.2f}s")

    def _init_tokenizer(self) -> None:
        """Initialize the tokenizer."""
        self.tokenizer = get_tokenizer(
            self.model_config.tokenizer_name_or_path,
            revision=self.model_config.revision,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        logger.info(f"Loaded tokenizer: vocab_size={self.tokenizer.vocab_size}")

    def _init_model(self) -> None:
        """Load the model."""
        device = str(self.config.device.value)

        # Determine dtype
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": None,
        }
        dtype = dtype_map.get(self.model_config.dtype)

        # Load model
        loader = ModelLoader(
            self.model_config,
            device=device,
            dtype=dtype,
        )
        self.model = loader.load_model()

        # Get actual dtype
        if dtype is None:
            dtype = next(self.model.parameters()).dtype

        # Create model runner
        self.model_runner = ModelRunner(
            model=self.model,
            model_config=self.model_config,
            cache_config=self.cache_config,
            device=device,
            dtype=dtype,
        )

        logger.info(f"Loaded model with {self.model_config.num_hidden_layers} layers")

    def _init_memory(self) -> None:
        """Initialize memory management."""
        # Profile memory to determine block counts
        num_gpu_blocks, num_cpu_blocks = self.model_runner.profile_memory()

        # Override if specified in config
        if self.cache_config.num_gpu_blocks:
            num_gpu_blocks = self.cache_config.num_gpu_blocks
        if self.cache_config.num_cpu_blocks:
            num_cpu_blocks = self.cache_config.num_cpu_blocks

        # Initialize block manager
        self.block_manager = BlockSpaceManager(
            block_size=self.cache_config.block_size,
            num_gpu_blocks=num_gpu_blocks,
            num_cpu_blocks=num_cpu_blocks,
            enable_caching=self.cache_config.enable_prefix_caching,
        )

        # Initialize KV cache
        self.model_runner.initialize_kv_cache(num_gpu_blocks, num_cpu_blocks)

        logger.info(
            f"Initialized memory: {num_gpu_blocks} GPU blocks, "
            f"{num_cpu_blocks} CPU blocks"
        )

    def _init_scheduler(self) -> None:
        """Initialize the scheduler."""
        self.scheduler = ContinuousBatchingScheduler(
            scheduler_config=self.scheduler_config,
            cache_config=self.cache_config,
            block_manager=self.block_manager,
        )

    def _init_sampler(self) -> None:
        """Initialize the sampler."""
        self.sampler = Sampler(
            vocab_size=self.tokenizer.vocab_size,
            device=str(self.config.device.value),
        )

    def _init_prefix_cache(self) -> None:
        """Initialize prefix cache."""
        self.prefix_cache = PrefixCacheManager(
            block_size=self.cache_config.block_size,
        )

    def generate(
        self,
        prompts: Optional[Union[str, List[str]]] = None,
        prompt_token_ids: Optional[List[List[int]]] = None,
        sampling_params: Optional[SamplingParams] = None,
        request_ids: Optional[List[str]] = None,
        use_tqdm: bool = False,
    ) -> List[RequestOutput]:
        """Generate completions for prompts.

        Args:
            prompts: Text prompts to complete.
            prompt_token_ids: Pre-tokenized prompts (alternative to prompts).
            sampling_params: Sampling parameters.
            request_ids: Optional custom request IDs.
            use_tqdm: Whether to show progress bar.

        Returns:
            List of RequestOutput for each prompt.
        """
        # Initialize if needed
        if not self.state.is_initialized:
            self.initialize()

        # Normalize inputs
        if prompts is None and prompt_token_ids is None:
            raise ValueError("Either prompts or prompt_token_ids must be provided")

        if prompts is not None:
            if isinstance(prompts, str):
                prompts = [prompts]
            prompt_token_ids = [
                self.tokenizer.encode(p, add_special_tokens=True)
                for p in prompts
            ]

        if sampling_params is None:
            sampling_params = SamplingParams()

        # Set seeds at the start of generation for determinism
        # This ensures the entire generation pipeline is deterministic
        if sampling_params.temperature == 0 or sampling_params.seed is not None:
            # Synchronize GPU to ensure previous operations are complete
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            seed = 0 if sampling_params.temperature == 0 else sampling_params.seed
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        # Generate request IDs
        num_requests = len(prompt_token_ids)
        if request_ids is None:
            request_ids = [self._generate_request_id() for _ in range(num_requests)]

        # Add requests to scheduler
        for req_id, token_ids in zip(request_ids, prompt_token_ids):
            self.scheduler.add_request(
                request_id=req_id,
                prompt_token_ids=token_ids,
                sampling_params=sampling_params,
            )

        # Run generation loop
        outputs: Dict[str, RequestOutput] = {}

        if use_tqdm:
            try:
                from tqdm import tqdm
                pbar = tqdm(total=num_requests, desc="Generating")
            except ImportError:
                pbar = None
        else:
            pbar = None

        while self.scheduler.has_unfinished_requests():
            step_outputs = self.step()

            for output in step_outputs:
                outputs[output.request_id] = output

                if output.finished and pbar:
                    pbar.update(1)

        if pbar:
            pbar.close()

        # Return in request order
        return [outputs[req_id] for req_id in request_ids]

    def step(self) -> List[RequestOutput]:
        """Execute one step of generation.

        Returns:
            List of RequestOutput for requests that produced output.
        """
        # Schedule batch
        scheduler_outputs = self.scheduler.schedule()

        if scheduler_outputs.is_empty:
            return []

        # Execute model
        batch = scheduler_outputs.scheduled_batch

        # Get block tables
        block_tables = {}
        for metadata in batch.seq_group_metadata_list:
            for seq_id in metadata.seq_data.keys():
                block_tables[seq_id] = self.block_manager.get_block_table_ids(seq_id)

        # Handle block operations
        if batch.blocks_to_swap_in:
            self.model_runner.swap_in(batch.blocks_to_swap_in)
        if batch.blocks_to_swap_out:
            self.model_runner.swap_out(batch.blocks_to_swap_out)
        if batch.blocks_to_copy:
            self.model_runner.copy_blocks(batch.blocks_to_copy)

        # Forward pass
        logits = self.model_runner.execute_model(batch, block_tables)

        # Sample tokens
        outputs = self._sample_and_update(batch, logits)

        # Update scheduler
        seq_groups = [
            self._get_seq_group(m.request_id)
            for m in batch.seq_group_metadata_list
        ]
        finished_groups, freed_block_ids = self.scheduler.update_after_step(seq_groups)

        # Clear KV cache for freed blocks (critical for deterministic greedy decoding)
        if freed_block_ids:
            self.model_runner.clear_gpu_blocks(freed_block_ids)

        # Create outputs for finished requests
        request_outputs = []
        for seq_group in finished_groups:
            output = self._create_request_output(seq_group)
            request_outputs.append(output)
            self.state.num_processed_requests += 1

        return request_outputs

    def _sample_and_update(
        self,
        batch: SchedulerBatch,
        logits: torch.Tensor,
    ) -> Dict[int, SamplingResult]:
        """Sample tokens and update sequences.

        Args:
            batch: Scheduler batch.
            logits: Model output logits.

        Returns:
            Mapping from seq_id to SamplingResult.
        """
        outputs = {}
        token_idx = 0

        for metadata in batch.seq_group_metadata_list:
            # Get sampling params
            sampling_params = self.scheduler.get_sampling_params(metadata.request_id)
            if sampling_params is None:
                sampling_params = SamplingParams()

            for seq_id, seq_data in metadata.seq_data.items():
                # Get logits for this sequence
                if metadata.is_prompt:
                    # For prefill, use last token's logits
                    if metadata.token_chunk_size:
                        num_tokens = metadata.token_chunk_size
                    else:
                        num_tokens = seq_data.get_prompt_len()
                    seq_logits = logits[token_idx + num_tokens - 1:token_idx + num_tokens]
                    token_idx += num_tokens
                else:
                    # For decode, single token
                    seq_logits = logits[token_idx:token_idx + 1]
                    token_idx += 1

                # Sample
                input_ids = torch.tensor(
                    seq_data.get_token_ids(),
                    device=logits.device,
                ).unsqueeze(0)

                result = self.sampler.sample(
                    seq_logits,
                    sampling_params,
                    input_ids,
                )

                # Update sequence
                token_id = result.token_ids[0].item()
                logprob = result.logprobs[0].item()

                seq_group = self._get_seq_group(metadata.request_id)
                seq = seq_group.find_seq(seq_id)
                if seq:
                    seq.append_token_id(token_id, logprob)

                    # Allocate new block if needed
                    self.block_manager.append_slot(seq, token_id)

                    # Check stopping conditions
                    self._check_stop(seq, sampling_params)

                outputs[seq_id] = result
                self.state.num_generated_tokens += 1

        return outputs

    def _check_stop(self, seq: Sequence, params: SamplingParams) -> None:
        """Check stopping conditions for a sequence."""
        # Check max tokens
        if params.max_tokens and seq.get_output_len() >= params.max_tokens:
            seq.status = SequenceStatus.FINISHED_LENGTH
            return

        # Check EOS
        last_token = seq.get_last_token_id()
        if not params.ignore_eos and last_token == self.tokenizer.eos_token_id:
            seq.status = SequenceStatus.FINISHED_STOPPED
            return

        # Check stop token IDs
        if params.stop_token_ids and last_token in params.stop_token_ids:
            seq.status = SequenceStatus.FINISHED_STOPPED
            return

        # Check stop strings
        if params.stop:
            output_text = self.tokenizer.decode(
                seq.data.output_token_ids,
                skip_special_tokens=True,
            )
            for stop_str in params.stop:
                if stop_str in output_text:
                    seq.status = SequenceStatus.FINISHED_STOPPED
                    return

    def _get_seq_group(self, request_id: str) -> Optional[SequenceGroup]:
        """Get sequence group by request ID."""
        # Check running
        for sg in self.scheduler.state.running:
            if sg.request_id == request_id:
                return sg
        # Check waiting
        for sg in self.scheduler.state.waiting:
            if sg.request_id == request_id:
                return sg
        return None

    def _create_request_output(self, seq_group: SequenceGroup) -> RequestOutput:
        """Create RequestOutput from a finished sequence group."""
        prompt_token_ids = seq_group.get_prompt_token_ids()
        prompt_text = self.tokenizer.decode(prompt_token_ids, skip_special_tokens=True)

        completion_outputs = []
        for i, seq in enumerate(seq_group.sequences):
            output_text = self.tokenizer.decode(
                seq.data.output_token_ids,
                skip_special_tokens=True,
            )
            completion_outputs.append(
                CompletionOutput(
                    index=i,
                    text=output_text,
                    token_ids=seq.data.output_token_ids,
                    cumulative_logprob=seq.data.cumulative_logprob,
                    finish_reason=SequenceStatus.get_finished_reason(seq.status),
                )
            )

        return RequestOutput(
            request_id=seq_group.request_id,
            prompt=prompt_text,
            prompt_token_ids=prompt_token_ids,
            outputs=completion_outputs,
            finished=True,
            arrival_time=seq_group.arrival_time,
            finish_time=time.time(),
            num_prompt_tokens=len(prompt_token_ids),
            num_generated_tokens=sum(
                len(out.token_ids) for out in completion_outputs
            ),
        )

    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        self._request_counter += 1
        return f"req-{self._request_counter}-{uuid.uuid4().hex[:8]}"

    def abort_request(self, request_id: str) -> None:
        """Abort a request."""
        self.scheduler.abort_request(request_id)

    def get_num_unfinished_requests(self) -> int:
        """Get number of unfinished requests."""
        return self.scheduler.get_num_unfinished_requests()

    @classmethod
    def from_model(
        cls,
        model_name_or_path: str,
        dtype: str = "auto",
        trust_remote_code: bool = False,
        gpu_memory_utilization: float = 0.9,
        max_model_len: Optional[int] = None,
        **kwargs,
    ) -> "InfernoEngine":
        """Create engine from model name.

        Args:
            model_name_or_path: HuggingFace model name or path.
            dtype: Data type for model weights.
            trust_remote_code: Whether to trust remote code.
            gpu_memory_utilization: Fraction of GPU memory for KV cache.
            max_model_len: Maximum sequence length.
            **kwargs: Additional configuration options.

        Returns:
            InfernoEngine instance.
        """
        config = EngineConfig.from_model_name(
            model_name_or_path=model_name_or_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            gpu_memory_utilization=gpu_memory_utilization,
            **kwargs,
        )

        if max_model_len:
            config.model_config.max_model_len = max_model_len

        return cls(config)
