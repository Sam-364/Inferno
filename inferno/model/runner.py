"""Model runner for executing forward passes.

Coordinates model execution with batching, KV cache management,
and attention metadata construction.
"""

from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass

import torch
import torch.nn as nn

from inferno.core.config import ModelConfig, CacheConfig, EngineConfig
from inferno.core.request import SequenceGroupMetadata
from inferno.scheduler.batch import SchedulerBatch
from inferno.memory.kv_cache import KVCacheManager
from inferno.attention.backend import AttentionMetadata
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ModelInput:
    """Input tensors for model execution."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attn_metadata: AttentionMetadata
    kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None


@dataclass
class ModelOutput:
    """Output from model execution."""

    logits: torch.Tensor
    hidden_states: Optional[torch.Tensor] = None


class ModelRunner:
    """Runs model forward passes.

    Handles:
    - Input preparation from scheduler batch
    - KV cache management
    - Attention metadata construction
    - Forward pass execution
    """

    def __init__(
        self,
        model: nn.Module,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        """Initialize model runner.

        Args:
            model: The loaded model.
            model_config: Model configuration.
            cache_config: Cache configuration.
            device: Execution device.
            dtype: Compute dtype.
        """
        self.model = model
        self.model_config = model_config
        self.cache_config = cache_config
        self.device = device
        self.dtype = dtype

        # KV cache manager
        self.kv_cache_manager: Optional[KVCacheManager] = None

        # Block size
        self.block_size = cache_config.block_size

        logger.info(f"Initialized ModelRunner on {device}")

    def initialize_kv_cache(
        self,
        num_gpu_blocks: int,
        num_cpu_blocks: int = 0,
    ) -> None:
        """Initialize KV cache.

        Args:
            num_gpu_blocks: Number of GPU blocks.
            num_cpu_blocks: Number of CPU blocks for swapping.
        """
        self.kv_cache_manager = KVCacheManager(
            num_layers=self.model_config.num_hidden_layers,
            num_kv_heads=self.model_config.num_kv_heads,
            head_dim=self.model_config.head_dim,
            num_gpu_blocks=num_gpu_blocks,
            num_cpu_blocks=num_cpu_blocks,
            block_size=self.block_size,
            dtype=self.dtype,
            device=self.device,
        )

        logger.info(
            f"Initialized KV cache: {num_gpu_blocks} GPU blocks, "
            f"{num_cpu_blocks} CPU blocks"
        )

    def execute_model(
        self,
        batch: SchedulerBatch,
        block_tables: Dict[int, List[int]],
    ) -> torch.Tensor:
        """Execute model forward pass on a batch.

        Args:
            batch: Scheduler batch with sequence metadata.
            block_tables: Block tables for each sequence.

        Returns:
            Logits tensor [num_tokens, vocab_size].
        """
        # Prepare model input
        model_input = self._prepare_input(batch, block_tables)

        # Get KV caches
        kv_caches = self._get_kv_caches()

        # Execute forward pass
        with torch.no_grad():
            logits = self.model(
                input_ids=model_input.input_ids,
                position_ids=model_input.position_ids,
                kv_caches=kv_caches,
                attn_metadata=model_input.attn_metadata,
            )

        return logits

    def _prepare_input(
        self,
        batch: SchedulerBatch,
        block_tables: Dict[int, List[int]],
    ) -> ModelInput:
        """Prepare model input tensors from batch.

        Args:
            batch: Scheduler batch.
            block_tables: Block tables.

        Returns:
            ModelInput with prepared tensors.
        """
        input_ids_list = []
        position_ids_list = []
        seq_lens = []
        context_lens = []
        block_table_list = []

        for metadata in batch.seq_group_metadata_list:
            for seq_id, seq_data in metadata.seq_data.items():
                if metadata.is_prompt:
                    # Prefill: all tokens
                    if metadata.token_chunk_size:
                        # Chunked prefill
                        num_tokens = metadata.token_chunk_size
                        start_pos = seq_data.num_computed_tokens
                        token_ids = seq_data.get_token_ids()[start_pos:start_pos + num_tokens]
                        positions = list(range(start_pos, start_pos + num_tokens))
                    else:
                        # Full prefill
                        token_ids = seq_data.get_token_ids()
                        positions = list(range(len(token_ids)))

                    input_ids_list.extend(token_ids)
                    position_ids_list.extend(positions)
                    seq_lens.append(len(token_ids))
                    context_lens.append(0)
                else:
                    # Decode: single token
                    token_id = seq_data.get_last_token_id()
                    position = seq_data.get_len() - 1

                    input_ids_list.append(token_id)
                    position_ids_list.append(position)
                    seq_lens.append(1)
                    context_lens.append(seq_data.get_len() - 1)

                # Get block table
                if seq_id in block_tables:
                    block_table_list.append(block_tables[seq_id])
                else:
                    block_table_list.append([])

        # Convert to tensors
        input_ids = torch.tensor(
            input_ids_list, dtype=torch.long, device=self.device
        )
        position_ids = torch.tensor(
            position_ids_list, dtype=torch.long, device=self.device
        )

        # Build attention metadata
        attn_metadata = self._build_attention_metadata(
            batch, seq_lens, context_lens, block_table_list
        )

        return ModelInput(
            input_ids=input_ids,
            position_ids=position_ids,
            attn_metadata=attn_metadata,
        )

    def _build_attention_metadata(
        self,
        batch: SchedulerBatch,
        seq_lens: List[int],
        context_lens: List[int],
        block_tables: List[List[int]],
    ) -> AttentionMetadata:
        """Build attention metadata from batch info.

        Args:
            batch: Scheduler batch.
            seq_lens: Sequence lengths.
            context_lens: Context lengths for decode.
            block_tables: Block tables per sequence.

        Returns:
            AttentionMetadata for attention computation.
        """
        is_prompt = batch.prompt_run

        # Pad block tables to same length
        if block_tables:
            max_blocks = max(len(bt) for bt in block_tables) if block_tables else 0
            padded_tables = []
            for bt in block_tables:
                padded = bt + [0] * (max_blocks - len(bt))
                padded_tables.append(padded)

            block_tables_tensor = torch.tensor(
                padded_tables, dtype=torch.int32, device=self.device
            )
        else:
            block_tables_tensor = None

        # Compute slot mapping for KV cache storage
        slot_mapping = self._compute_slot_mapping(
            seq_lens if is_prompt else [1] * len(seq_lens),
            context_lens,
            block_tables,
        )

        if is_prompt:
            return AttentionMetadata.for_prefill(
                seq_lens=seq_lens,
                block_tables=block_tables_tensor,
                slot_mapping=slot_mapping,
                device=self.device,
            )
        else:
            return AttentionMetadata.for_decode(
                context_lens=context_lens,
                block_tables=block_tables_tensor,
                slot_mapping=slot_mapping,
                device=self.device,
            )

    def _compute_slot_mapping(
        self,
        seq_lens: List[int],
        context_lens: List[int],
        block_tables: List[List[int]],
    ) -> torch.Tensor:
        """Compute slot mapping for KV cache storage.

        Args:
            seq_lens: Tokens to process per sequence.
            context_lens: Existing context per sequence.
            block_tables: Block tables.

        Returns:
            Slot mapping tensor.
        """
        slot_mapping = []

        for seq_idx, (seq_len, ctx_len, block_table) in enumerate(
            zip(seq_lens, context_lens, block_tables)
        ):
            for i in range(seq_len):
                pos = ctx_len + i
                block_idx = pos // self.block_size
                slot_in_block = pos % self.block_size

                if block_idx < len(block_table):
                    physical_block = block_table[block_idx]
                    slot = physical_block * self.block_size + slot_in_block
                else:
                    slot = 0  # Fallback

                slot_mapping.append(slot)

        return torch.tensor(
            slot_mapping, dtype=torch.long, device=self.device
        )

    def _get_kv_caches(
        self,
    ) -> Optional[List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Get KV cache tensors for all layers."""
        if self.kv_cache_manager is None:
            return None

        kv_caches = []
        for layer_idx in range(self.model_config.num_hidden_layers):
            cache = self.kv_cache_manager.get_kv_cache(layer_idx)
            kv_caches.append((cache.key_cache, cache.value_cache))

        return kv_caches

    def copy_blocks(self, src_to_dst: Dict[int, int]) -> None:
        """Copy blocks for copy-on-write."""
        if self.kv_cache_manager:
            self.kv_cache_manager.copy_blocks(src_to_dst)

    def swap_in(self, src_to_dst: Dict[int, int]) -> None:
        """Swap blocks from CPU to GPU."""
        if self.kv_cache_manager:
            self.kv_cache_manager.swap_in(src_to_dst)

    def swap_out(self, src_to_dst: Dict[int, int]) -> None:
        """Swap blocks from GPU to CPU."""
        if self.kv_cache_manager:
            self.kv_cache_manager.swap_out(src_to_dst)

    def clear_gpu_blocks(self, block_ids: List[int]) -> None:
        """Clear specific GPU blocks (for cache invalidation).

        This must be called when blocks are freed to ensure deterministic
        behavior in subsequent requests that reuse these blocks.

        Args:
            block_ids: List of block IDs to clear.
        """
        if self.kv_cache_manager and block_ids:
            self.kv_cache_manager.clear_gpu_blocks(block_ids)

    def clear_cpu_blocks(self, block_ids: List[int]) -> None:
        """Clear specific CPU blocks.

        Args:
            block_ids: List of block IDs to clear.
        """
        if self.kv_cache_manager and block_ids:
            self.kv_cache_manager.clear_cpu_blocks(block_ids)

    @torch.inference_mode()
    def profile_memory(self) -> Tuple[int, int]:
        """Profile memory to determine available blocks.

        Returns:
            Tuple of (num_gpu_blocks, num_cpu_blocks).
        """
        if not torch.cuda.is_available():
            logger.warning("CUDA not available for memory profiling")
            return 0, 0

        # Get total GPU memory
        total_memory = torch.cuda.get_device_properties(0).total_memory

        # Get currently allocated
        allocated = torch.cuda.memory_allocated()

        # Available for KV cache (using configured utilization)
        available = total_memory * self.cache_config.gpu_memory_utilization
        kv_cache_memory = available - allocated

        # Calculate blocks
        num_gpu_blocks = KVCacheManager.calculate_num_blocks(
            gpu_memory_bytes=int(kv_cache_memory),
            num_layers=self.model_config.num_hidden_layers,
            num_kv_heads=self.model_config.num_kv_heads,
            head_dim=self.model_config.head_dim,
            block_size=self.block_size,
            dtype=self.dtype,
        )

        # CPU blocks from swap space config
        cpu_memory = int(self.cache_config.swap_space_gb * 1024 ** 3)
        num_cpu_blocks = KVCacheManager.calculate_num_blocks(
            gpu_memory_bytes=cpu_memory,
            num_layers=self.model_config.num_hidden_layers,
            num_kv_heads=self.model_config.num_kv_heads,
            head_dim=self.model_config.head_dim,
            block_size=self.block_size,
            dtype=self.dtype,
        )

        logger.info(
            f"Memory profile: GPU blocks={num_gpu_blocks}, "
            f"CPU blocks={num_cpu_blocks}"
        )

        return num_gpu_blocks, num_cpu_blocks
