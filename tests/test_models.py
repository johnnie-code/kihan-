"""Unit tests for generic Model Registry and Adapter mappings."""

from pathlib import Path

import pytest
import torch

from cortex.config import CortexConfig
from cortex.model.model import CortexModel
from models.adapter import ModelAdapter
from models.registry import registry


def test_registry_properties() -> None:
    """Verifies retrieval, list, and uninstall processes on registry."""
    all_models = registry.list_models()
    assert "dummy" in all_models
    assert "qwen2.5-coder" in all_models

    dummy_info = registry.get_model_info("dummy")
    assert dummy_info["tokenizer_backend"] == "char"
    assert dummy_info["context_length"] == 512
    assert dummy_info["license"] == "MIT"

    # Test raise on invalid model
    with pytest.raises(ValueError, match="Model 'nonexistent' not found"):
        registry.get_model_info("nonexistent")

    # Test temporary registration
    registry.register(
        name="temp-model",
        official_source="local",
        model_identifier="temp-v1",
        version="1.0.0",
        license_type="MIT",
        architecture="cortex",
        tokenizer_backend="char",
        context_length=512,
        checkpoint_format="pytorch",
        adapter="ModelAdapter",
        metadata={},
        integrity_verification_info={"sha256": "temp_hash"},
        memory_required_gb=1.0,
    )
    assert "temp-model" in registry.list_models()
    registry.uninstall("temp-model")
    assert "temp-model" not in registry.list_models()


def test_adapter_mapping_configs() -> None:
    """Verifies conversion of config keys to Cortex structures."""
    dummy_config = ModelAdapter.map_config_to_cortex("dummy")
    assert isinstance(dummy_config, CortexConfig)
    assert dummy_config.num_layers == 1
    assert dummy_config.vocab_size == 128

    qwen_config = ModelAdapter.map_config_to_cortex("qwen2.5-coder")
    assert qwen_config.num_layers == 2
    assert qwen_config.vocab_size == 151936


def test_adapter_load_adapted_model() -> None:
    """Verifies state dict translation rules match target shapes."""
    source_state = {
        "wte.weight": torch.randn(128, 64),
        "ln_f.weight": torch.randn(64),
        "lm_head.weight": torch.randn(128, 64),
    }

    adapted_model = ModelAdapter.load_adapted_model("dummy", source_state)
    assert isinstance(adapted_model, CortexModel)

    w_attr = "weight"
    token_emb = getattr(adapted_model.embeddings.token_embeddings, w_attr)
    final_norm_weight = getattr(adapted_model.decoder.final_norm.norm, w_attr)
    assert torch.equal(token_emb, source_state["wte.weight"])
    assert torch.equal(final_norm_weight, source_state["ln_f.weight"])


def test_registry_load_and_download(tmp_path: Path) -> None:
    """Verifies central ModelRegistry.load flow including download triggering and mapping."""
    checkpoint_path = tmp_path / "dummy_checkpoint.pt"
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
                    "num_layers": 1,
                    "hidden_size": 64,
                    "num_heads": 2,
                    "vocab_size": 128,
                    "max_seq_len": 512,
                }
            },
        },
        checkpoint_path,
    )

    # Load with direct path
    model = registry.load("dummy", checkpoint_path=checkpoint_path, device="cpu")
    assert model.name == "dummy"
    assert model.tokenizer is not None
