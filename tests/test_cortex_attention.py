"""Unit tests for Cortex attention mechanics and Transformer blocks."""

import pytest
import torch

from cortex.attention.attention import ScaledDotProductAttention
from cortex.attention.mha import MultiHeadAttention
from cortex.config import CortexConfig
from cortex.exceptions import CortexValidationError
from cortex.transformer_block import TransformerBlock


def test_scaled_dot_product_attention_shapes() -> None:
    """Verifies that ScaledDotProductAttention computes correct output and weight shapes."""
    q = torch.randn(2, 4, 10, 16)  # (batch, heads, seq_q, d_k)
    k = torch.randn(2, 4, 12, 16)  # (batch, heads, seq_k, d_k)
    v = torch.randn(2, 4, 12, 16)  # (batch, heads, seq_v, d_v)

    attn = ScaledDotProductAttention(dropout=0.0)
    out, probs = attn(q, k, v)

    assert out.shape == (2, 4, 10, 16)
    assert probs.shape == (2, 4, 10, 12)


def test_scaled_dot_product_attention_causal_masking() -> None:
    """Verifies causal mask correctly blanks out future tokens in ScaledDotProductAttention."""
    q = torch.randn(1, 1, 5, 8)
    k = torch.randn(1, 1, 5, 8)
    v = torch.randn(1, 1, 5, 8)

    attn = ScaledDotProductAttention(dropout=0.0)
    _, probs = attn(q, k, v, is_causal=True)

    # Upper triangular above main diagonal should be 0.0 (except numerical epsilons)
    for i in range(5):
        for j in range(i + 1, 5):
            assert probs[0, 0, i, j].item() == 0.0


def test_scaled_dot_product_attention_validation_raises() -> None:
    """Verifies shape mismatches raise CortexValidationError."""
    attn = ScaledDotProductAttention()

    # Non-4D tensors
    with pytest.raises(CortexValidationError, match="must be 4D"):
        attn(torch.randn(2, 8), torch.randn(2, 8), torch.randn(2, 8))

    # Mismatched key/value sequence lengths
    with pytest.raises(CortexValidationError, match="must match Value sequence length"):
        attn(torch.randn(2, 2, 4, 8), torch.randn(2, 2, 6, 8), torch.randn(2, 2, 5, 8))


def test_multi_head_attention_shapes_and_mask() -> None:
    """Tests MultiHeadAttention forward with different shapes, causal and bool masks."""
    config = CortexConfig(hidden_size=32, num_heads=4, dropout=0.0)
    mha = MultiHeadAttention(config)

    q = torch.randn(2, 8, 32)
    k = torch.randn(2, 10, 32)
    v = torch.randn(2, 10, 32)

    # Simple forward
    out, probs = mha(q, k, v)
    assert out.shape == (2, 8, 32)
    assert probs.shape == (2, 4, 8, 10)

    # Bool mask (shape batch, seq_q, seq_k)
    mask = torch.ones(2, 8, 10, dtype=torch.bool)
    mask[:, :, -2:] = False  # Mask out last 2 tokens
    out, probs = mha(q, k, v, mask=mask)
    assert out.shape == (2, 8, 32)
    assert (probs[:, :, :, -2:] == 0.0).all()


def test_mha_gradient_flow() -> None:
    """Ensures gradients propagate back through all projections in MHA."""
    config = CortexConfig(hidden_size=16, num_heads=2, dropout=0.0)
    mha = MultiHeadAttention(config)

    q = torch.randn(1, 5, 16, requires_grad=True)
    k = torch.randn(1, 5, 16)
    v = torch.randn(1, 5, 16)

    out, _ = mha(q, k, v)
    loss = out.sum()
    loss.backward()

    assert q.grad is not None
    assert mha.q_proj.weight.grad is not None
    assert mha.k_proj.weight.grad is not None
    assert mha.v_proj.weight.grad is not None
    assert mha.out_proj.weight.grad is not None


def test_transformer_block_options() -> None:
    """Tests TransformerBlock in Pre-LN/Post-LN and RMSNorm/LayerNorm modes."""
    x = torch.randn(2, 6, 32)

    # Pre-LN with LayerNorm
    config1 = CortexConfig(hidden_size=32, num_heads=4, norm_type="layernorm")
    block1 = TransformerBlock(config1, pre_ln=True)
    out1, probs1 = block1(x, is_causal=True)
    assert out1.shape == x.shape
    assert probs1.shape == (2, 4, 6, 6)

    # Post-LN with RMSNorm
    config2 = CortexConfig(hidden_size=32, num_heads=4, norm_type="rmsnorm")
    block2 = TransformerBlock(config2, pre_ln=False)
    out2, probs2 = block2(x, is_causal=True)
    assert out2.shape == x.shape
    assert probs2.shape == (2, 4, 6, 6)


def test_transformer_block_gradient_flow() -> None:
    """Ensures gradients propagate back to all components of a Transformer Block."""
    config = CortexConfig(hidden_size=16, num_heads=2)
    block = TransformerBlock(config, pre_ln=True)

    x = torch.randn(2, 4, 16, requires_grad=True)
    out, _ = block(x)
    loss = out.pow(2).sum()
    loss.backward()

    assert x.grad is not None
    # Ensure parameter gradients are updated
    for p in block.parameters():
        if p.requires_grad:
            assert p.grad is not None
