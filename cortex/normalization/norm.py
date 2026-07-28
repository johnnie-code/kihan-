"""Pluggable normalization layers for Cortex."""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root Mean Square Normalization (RMSNorm).

    A computationally efficient alternative to LayerNorm that scales activations
    by their root-mean-square without subtracting the mean.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        """Initializes the RMSNorm layer.

        Args:
            d_model: Hidden dimension.
            eps: Small value for numerical stability.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for RMSNorm.

        Args:
            x: Input tensor of shape (..., d_model).

        Returns:
            Normalized tensor of same shape.
        """
        # Calculate root mean square over the last dimension
        variance = x.pow(2).mean(-1, keepdim=True)
        # Apply normalization and scale by the learnable weight parameter
        x_normed = x * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed


class LayerNorm(nn.Module):
    """Standard Layer Normalization wrapper for pluggability."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        """Initializes LayerNorm.

        Args:
            d_model: Hidden dimension.
            eps: Small value for numerical stability.
        """
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for LayerNorm."""
        return self.norm(x)
