"""Unit and integration tests for integrated CortexModel."""

import pytest
import torch

from cortex.config import CortexConfig
from cortex.exceptions import CortexValidationError
from cortex.model.model import CortexModel


def test_model_construction_and_shapes() -> None:
    """Verifies that CortexModel instantiates and outputs correct logits and attention weights shapes."""
    config = CortexConfig(
        num_layers=2,
        hidden_size=64,
        num_heads=4,
        vocab_size=100,
        max_seq_len=128,
        activation="silu",
        norm_type="rmsnorm",
        tie_weights=True,
    )
    model = CortexModel(config)

    # Verify weights initialization and parameter tracking
    assert model.get_parameter_count() > 0
    assert model.get_trainable_parameter_count() == model.get_parameter_count()

    # Input tensor
    input_ids = torch.randint(0, 100, (2, 32))
    logits, attns = model(input_ids, is_causal=True)

    assert logits.shape == (2, 32, 100)
    assert len(attns) == 2  # 2 layers
    assert attns[0].shape == (2, 4, 32, 32)  # (batch, heads, seq, seq)


def test_weight_tying_effect() -> None:
    """Verifies that parameter count is reduced when weight tying is enabled."""
    config_tied = CortexConfig(hidden_size=128, vocab_size=1000, tie_weights=True)
    config_untied = CortexConfig(hidden_size=128, vocab_size=1000, tie_weights=False)

    model_tied = CortexModel(config_tied)
    model_untied = CortexModel(config_untied)

    # Untied model must have extra weights of shape (vocab_size, hidden_size)
    difference = model_untied.get_parameter_count() - model_tied.get_parameter_count()
    assert difference == 1000 * 128


def test_model_seq_len_validation() -> None:
    """Verifies sequence length validation behavior for absolute and learnable position encodings."""
    # Absolute (sinusoidal) positions: dynamic PE generation should handle sequences longer than max_seq_len
    config_abs = CortexConfig(pos_type="absolute", max_seq_len=16)
    model_abs = CortexModel(config_abs)
    input_ids_long = torch.randint(0, 50, (1, 24))
    logits, _ = model_abs(input_ids_long)
    assert logits.shape == (1, 24, config_abs.vocab_size)

    # Learned (learnable) positions: should raise ValidationError on sequences longer than max_seq_len
    config_learned = CortexConfig(pos_type="learned", max_seq_len=16)
    model_learned = CortexModel(config_learned)
    with pytest.raises(
        CortexValidationError, match="exceeds configured maximum sequence length"
    ):
        model_learned(input_ids_long)


def test_model_backward_and_optimization() -> None:
    """Verifies backpropagation through the whole Cortex model without NaNs."""
    config = CortexConfig(num_layers=2, hidden_size=32, num_heads=2, vocab_size=100)
    model = CortexModel(config)

    input_ids = torch.randint(0, 100, (2, 16))
    logits, _ = model(input_ids)

    # Dummy loss
    target = torch.randint(0, 100, (2, 16))
    loss_fn = torch.nn.CrossEntropyLoss()
    loss = loss_fn(logits.view(-1, 100), target.view(-1))

    loss.backward()

    # Check that gradients flow to embeddings and attention layers
    assert model.embeddings.token_embeddings.weight.grad is not None
    # Ensure gradients do not contain NaNs
    assert not torch.isnan(model.embeddings.token_embeddings.weight.grad).any()
