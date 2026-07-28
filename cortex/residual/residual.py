"""Reusable residual connection module for Cortex."""

import torch
from torch import nn


class ResidualConnection(nn.Module):
    """Handles residual connection with dropout.

    Calculates: x + Dropout(Sublayer(x))
    Supports future customizations such as stochastic depth or scaling.
    """

    def __init__(self, dropout: float = 0.0) -> None:
        """Initializes ResidualConnection.

        Args:
            dropout: Dropout probability to apply to the sublayer output.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer_output: torch.Tensor) -> torch.Tensor:
        """Applies residual connection: x + Dropout(sublayer_output).

        Args:
            x: Residual input tensor of shape (..., d_model).
            sublayer_output: Output of the sublayer of shape (..., d_model).

        Returns:
            Sum of residual input and dropped out sublayer output.
        """
        return x + self.dropout(sublayer_output)
