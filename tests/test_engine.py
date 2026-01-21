"""Tests for the Inferno engine components."""

import pytest
import torch

# Skip tests if torch is not available
pytest.importorskip("torch")


class TestSamplingParams:
    """Tests for SamplingParams."""

    def test_default_params(self):
        from inferno.sampling.params import SamplingParams

        params = SamplingParams()
        assert params.temperature == 1.0
        assert params.top_p == 1.0
        assert params.max_tokens == 16
        assert params.n == 1

    def test_greedy_params(self):
        from inferno.sampling.params import SamplingParams

        params = SamplingParams.greedy()
        assert params.temperature == 0
        assert params.do_sample is False

    def test_sample_params(self):
        from inferno.sampling.params import SamplingParams

        params = SamplingParams.sample(temperature=0.7, top_p=0.9)
        assert params.temperature == 0.7
        assert params.top_p == 0.9
        assert params.do_sample is True

    def test_invalid_temperature(self):
        from inferno.sampling.params import SamplingParams

        with pytest.raises(ValueError):
            SamplingParams(temperature=-1)

    def test_invalid_top_p(self):
        from inferno.sampling.params import SamplingParams

        with pytest.raises(ValueError):
            SamplingParams(top_p=1.5)


class TestBlockManager:
    """Tests for BlockSpaceManager."""

    def test_create_block_manager(self):
        from inferno.memory.block_manager import BlockSpaceManager

        manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
            num_cpu_blocks=50,
        )

        assert manager.get_num_free_gpu_blocks() == 100
        assert manager.get_num_free_cpu_blocks() == 50

    def test_allocate_blocks(self):
        from inferno.memory.block_manager import BlockSpaceManager
        from inferno.core.request import Sequence, SequenceGroup, SequenceData

        manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
            num_cpu_blocks=0,
        )

        # Create a sequence
        seq_data = SequenceData(prompt_token_ids=list(range(32)))
        seq = Sequence(seq_id=1, data=seq_data)
        seq_group = SequenceGroup(request_id="test", sequences=[seq])

        # Allocate
        initial_free = manager.get_num_free_gpu_blocks()
        manager.allocate(seq_group)

        # Should have allocated 2 blocks (32 tokens / 16 per block)
        assert manager.get_num_free_gpu_blocks() == initial_free - 2

    def test_free_blocks(self):
        from inferno.memory.block_manager import BlockSpaceManager
        from inferno.core.request import Sequence, SequenceGroup, SequenceData

        manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
            num_cpu_blocks=0,
        )

        seq_data = SequenceData(prompt_token_ids=list(range(32)))
        seq = Sequence(seq_id=1, data=seq_data)
        seq_group = SequenceGroup(request_id="test", sequences=[seq])

        manager.allocate(seq_group)
        manager.free_seq_group(seq_group)

        assert manager.get_num_free_gpu_blocks() == 100


class TestRadixTree:
    """Tests for RadixTree prefix caching."""

    def test_create_radix_tree(self):
        from inferno.cache.radix_tree import RadixTree

        tree = RadixTree(block_size=16)
        assert len(tree) == 1  # Root node

    def test_insert_and_match(self):
        from inferno.cache.radix_tree import RadixTree

        tree = RadixTree(block_size=16)

        # Insert sequence
        tokens = list(range(32))
        blocks = [0, 1]
        tree.insert(tokens, blocks)

        # Match prefix
        matched_blocks, matched_tokens, node = tree.match_prefix(tokens[:20])

        assert matched_tokens > 0
        assert len(matched_blocks) > 0

    def test_prefix_sharing(self):
        from inferno.cache.radix_tree import RadixTree

        tree = RadixTree(block_size=16)

        # Insert first sequence
        tokens1 = list(range(32))
        tree.insert(tokens1, [0, 1])

        # Insert second sequence with shared prefix
        tokens2 = list(range(16)) + list(range(100, 116))
        tree.insert(tokens2, [0, 2])

        # Match should find shared prefix
        matched_blocks, matched_tokens, _ = tree.match_prefix(tokens2)
        assert matched_tokens >= 16


class TestScheduler:
    """Tests for the scheduler."""

    def test_create_scheduler(self):
        from inferno.scheduler.scheduler import ContinuousBatchingScheduler
        from inferno.core.config import SchedulerConfig, CacheConfig
        from inferno.memory.block_manager import BlockSpaceManager

        scheduler_config = SchedulerConfig(max_num_seqs=10)
        cache_config = CacheConfig(block_size=16)
        block_manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
        )

        scheduler = ContinuousBatchingScheduler(
            scheduler_config=scheduler_config,
            cache_config=cache_config,
            block_manager=block_manager,
        )

        assert scheduler.get_num_unfinished_requests() == 0

    def test_add_request(self):
        from inferno.scheduler.scheduler import ContinuousBatchingScheduler
        from inferno.core.config import SchedulerConfig, CacheConfig
        from inferno.memory.block_manager import BlockSpaceManager
        from inferno.sampling.params import SamplingParams

        scheduler_config = SchedulerConfig(max_num_seqs=10)
        cache_config = CacheConfig(block_size=16)
        block_manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
        )

        scheduler = ContinuousBatchingScheduler(
            scheduler_config=scheduler_config,
            cache_config=cache_config,
            block_manager=block_manager,
        )

        scheduler.add_request(
            request_id="test",
            prompt_token_ids=list(range(32)),
            sampling_params=SamplingParams(),
        )

        assert scheduler.get_num_unfinished_requests() == 1
        assert scheduler.has_unfinished_requests()


class TestLogitsProcessors:
    """Tests for logits processors."""

    def test_temperature_processor(self):
        from inferno.sampling.logits_processor import TemperatureProcessor

        processor = TemperatureProcessor(temperature=0.5)

        logits = torch.randn(2, 100)
        input_ids = torch.tensor([1, 2, 3])

        processed = processor(input_ids, logits.clone())

        # Divided by temperature, so values should be 2x larger
        assert torch.allclose(processed, logits / 0.5)

    def test_top_k_processor(self):
        from inferno.sampling.logits_processor import TopKProcessor

        processor = TopKProcessor(top_k=10)

        logits = torch.randn(1, 100)
        input_ids = torch.tensor([1, 2, 3])

        processed = processor(input_ids, logits.clone())

        # Count non-inf values
        non_inf = (processed[0] != float("-inf")).sum().item()
        assert non_inf == 10

    def test_top_p_processor(self):
        from inferno.sampling.logits_processor import TopPProcessor

        processor = TopPProcessor(top_p=0.9)

        logits = torch.randn(1, 100)
        input_ids = torch.tensor([1, 2, 3])

        processed = processor(input_ids, logits.clone())

        # Should have filtered some tokens
        non_inf = (processed[0] != float("-inf")).sum().item()
        assert non_inf < 100


class TestSampler:
    """Tests for the sampler."""

    def test_greedy_sampling(self):
        from inferno.sampling.sampler import Sampler
        from inferno.sampling.params import SamplingParams

        sampler = Sampler(vocab_size=100, device="cpu")
        params = SamplingParams.greedy()

        logits = torch.randn(1, 100)
        result = sampler.sample(logits, params)

        # Greedy should pick argmax
        expected = torch.argmax(logits, dim=-1)
        assert result.token_ids[0] == expected[0]

    def test_random_sampling(self):
        from inferno.sampling.sampler import Sampler
        from inferno.sampling.params import SamplingParams

        sampler = Sampler(vocab_size=100, device="cpu")
        params = SamplingParams(temperature=1.0, seed=42)

        logits = torch.randn(1, 100)

        # Should be reproducible with same seed
        result1 = sampler.sample(logits, params)
        result2 = sampler.sample(logits, params)

        assert result1.token_ids[0] == result2.token_ids[0]


class TestAttention:
    """Tests for attention backends."""

    def test_paged_attention_init(self):
        from inferno.attention.paged_attention import PagedAttention

        attn = PagedAttention(
            num_heads=8,
            head_dim=64,
            num_kv_heads=8,
            block_size=16,
        )

        assert attn.num_heads == 8
        assert attn.head_dim == 64
        assert attn.block_size == 16


class TestModelRegistry:
    """Tests for model registry."""

    def test_register_model(self):
        from inferno.model.architectures.registry import ModelRegistry, register_model

        @register_model("test_model", architectures=["TestModelForCausalLM"])
        class TestModel:
            pass

        assert ModelRegistry.supports("TestModelForCausalLM")
        assert ModelRegistry.get_model_class("test_model") == TestModel

    def test_list_models(self):
        from inferno.model.architectures.registry import ModelRegistry

        # Import to trigger registration
        from inferno.model.architectures import llama, mistral, qwen, phi

        models = ModelRegistry.list_models()
        assert "llama" in models
        assert "mistral" in models


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
