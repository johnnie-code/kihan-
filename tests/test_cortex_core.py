"""Unit tests for Cortex core neural components."""

import pytest
import torch

from cortex.config import CortexConfig
from cortex.embeddings.embeddings import CortexEmbeddings
from cortex.exceptions import CortexValidationError
from cortex.feedforward.ffn import FeedForward
from cortex.normalization.norm import LayerNorm, RMSNorm
from cortex.position.positional import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
)
from cortex.residual.residual import ResidualConnection


def test_normalization_shapes() -> None:
    """Verifies that normalization layers maintain exact input shapes."""
    x = torch.randn(2, 10, 32)

    # Test RMSNorm
    rmsnorm = RMSNorm(d_model=32)
    y_rms = rmsnorm(x)
    assert y_rms.shape == x.shape

    # Test LayerNorm
    layernorm = LayerNorm(d_model=32)
    y_ln = layernorm(x)
    assert y_ln.shape == x.shape


def test_rmsnorm_behavior() -> None:
    """Checks the mathematical scaling behavior of RMSNorm."""
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    rmsnorm = RMSNorm(d_model=3)

    # Keep weights at 1.0
    with torch.no_grad():
        rmsnorm.weight.fill_(1.0)

    y = rmsnorm(x)

    # Calculate root-mean-square manually
    rms_manual = torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6)
    expected = x / rms_manual
    assert torch.allclose(y, expected, atol=1e-5)


def test_position_encoding_shapes() -> None:
    """Verifies positional encoding outputs maintain dimensions."""
    x = torch.randn(4, 16, 64)

    sin_pe = SinusoidalPositionalEncoding(d_model=64, max_seq_len=32)
    y_sin = sin_pe(x)
    assert y_sin.shape == x.shape

    learned_pe = LearnedPositionalEncoding(d_model=64, max_seq_len=32)
    y_learned = learned_pe(x)
    assert y_learned.shape == x.shape


def test_dynamic_sinusoidal_pe() -> None:
    """Tests sinusoidal dynamic generation for sequences longer than max_seq_len."""
    x = torch.randn(2, 40, 64)  # Sequence length is 40, max_seq_len is 32
    sin_pe = SinusoidalPositionalEncoding(d_model=64, max_seq_len=32)
    y = sin_pe(x)
    assert y.shape == (2, 40, 64)


def test_cortex_embeddings() -> None:
    """Tests CortexEmbeddings under valid and invalid inputs."""
    config = CortexConfig(
        vocab_size=100, hidden_size=64, pos_type="absolute", dropout=0.0
    )
    embeddings = CortexEmbeddings(config)

    # Valid input
    input_ids = torch.randint(0, 100, (2, 10))
    out = embeddings(input_ids)
    assert out.shape == (2, 10, 64)

    # Invalid dimension (1D instead of 2D)
    with pytest.raises(CortexValidationError, match="must be a 2D tensor"):
        embeddings(torch.randint(0, 100, (10,)))


def test_feedforward_projection_shapes() -> None:
    """Verifies feedforward projection shapes for RELU, GELU, SiLU, SwiGLU."""
    x = torch.randn(2, 5, 64)

    for act in ["relu", "gelu", "silu", "swiglu"]:
        config = CortexConfig(hidden_size=64, activation=act)
        ffn = FeedForward(config)
        y = ffn(x)
        assert y.shape == x.shape


def test_residual_connection() -> None:
    """Tests residual connection addition and shape preservation."""
    x = torch.randn(3, 8, 16)
    sublayer_out = torch.randn(3, 8, 16)

    res = ResidualConnection(dropout=0.0)
    y = res(x, sublayer_out)
    assert y.shape == x.shape
    assert torch.allclose(y, x + sublayer_out)
