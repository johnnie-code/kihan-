"""Unit tests for Pulse inference engine components."""

from pathlib import Path

import torch

from cortex.config import CortexConfig
from cortex.model.model import CortexModel
from inference import InferenceEngine, KVCache, Model, RuntimeConfig, RuntimeManager


def test_runtime_manager_and_config() -> None:
    """Verifies that RuntimeManager sets CPU thread configurations."""
    config = RuntimeConfig(num_threads=2)
    with RuntimeManager(config) as runtime:
        assert runtime.is_active
        assert torch.get_num_threads() == 2


def test_kv_cache_patching() -> None:
    """Verifies KVCache storage, updating, and clearing routines."""
    cache = KVCache()
    assert cache.is_empty

    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)

    # First update
    rk, rv = cache.update(0, k, v)
    assert not cache.is_empty
    assert torch.equal(rk, k)
    assert torch.equal(rv, v)

    # Secondary update concat along seq_len dimension (assumed to be 2)
    k2 = torch.randn(1, 2, 2, 8)
    v2 = torch.randn(1, 2, 2, 8)
    rk2, rv2 = cache.update(0, k2, v2)
    assert rk2.shape == (1, 2, 6, 8)
    assert rv2.shape == (1, 2, 6, 8)

    cache.clear()
    assert cache.is_empty


def test_inference_engine_generation() -> None:
    """Verifies greedy and temperature-based text generation."""
    config = CortexConfig(num_layers=1, hidden_size=64, num_heads=2, vocab_size=128)
    c_model = CortexModel(config)
    engine = InferenceEngine(c_model)

    logits = torch.randn(128)
    sampled_id = engine.sample(logits, temperature=0.0)
    assert 0 <= sampled_id < 128

    sampled_temp = engine.sample(logits, temperature=0.7, top_k=10, top_p=0.9)
    assert 0 <= sampled_temp < 128


def test_sdk_wrapper(tmp_path: Path) -> None:
    """Verifies SDK loading factories, generation, and streams."""
    checkpoint_path = tmp_path / "model.pt"

    # Save a minimal valid checkpoint dict
    dummy_state = {
        "embeddings.token_embeddings.weight": torch.randn(128, 64),
        "decoder.layers.0.input_layernorm.weight": torch.randn(64),
        "decoder.layers.0.post_attention_layernorm.weight": torch.randn(64),
        "decoder.norm.weight": torch.randn(64),
        "decoder.final_norm.norm.weight": torch.randn(64),
        "lm_head.weight": torch.randn(128, 64),
    }
    torch.save(
        {
            "state_dict": dummy_state,
            "metadata": {
                "config": {
                    "model": {
                        "num_layers": 1,
                        "hidden_size": 64,
                        "num_heads": 2,
                        "vocab_size": 128,
                        "max_seq_len": 512,
                    }
                }
            },
        },
        checkpoint_path,
    )

    model = Model.load(checkpoint_path, device="cpu", model_name="dummy")
    assert model.name == "dummy"

    # Complete text generation
    text = model.generate("Hello world", max_new_tokens=4, temperature=0.0)
    assert isinstance(text, str)

    # Streaming generation
    stream = list(model.generate_stream("Once upon", max_new_tokens=4, temperature=0.0))
    assert len(stream) > 0
    assert "token" in stream[0]
    assert "stats" in stream[0]
