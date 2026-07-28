"""FeedForward Network (FFN) modules for Cortex."""

import torch
from torch import nn

from cortex.config import CortexConfig


class SwiGLU(nn.Module):
    """SwiGLU activation and projection block.

    SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down
    Commonly used in state-of-the-art transformer architectures like LLaMA.
    """

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        """Initializes the SwiGLU layer.

        Args:
            d_model: Hidden size of the model.
            intermediate_size: Dimension of intermediate representations.
        """
        super().__init__()
        self.w_gate = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_up = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, d_model, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for SwiGLU."""
        return self.w_down(self.silu(self.w_gate(x)) * self.w_up(x))


class FeedForward(nn.Module):
    """Position-wise FeedForward Network (FFN) used in Transformer layers."""

    def __init__(
        self, config: CortexConfig, intermediate_size: int | None = None
    ) -> None:
        """Initializes the FeedForward network.

        Args:
            config: Cortex configuration.
            intermediate_size: Optional intermediate projection dimension. Defaults to 4 * hidden_size.
        """
        super().__init__()
        d_model = config.hidden_size
        if intermediate_size is None:
            intermediate_size = 4 * d_model

        self.activation_name = config.activation.lower()

        if self.activation_name == "swiglu":
            self.net: nn.Module = SwiGLU(d_model, intermediate_size)
        else:
            act_module: nn.Module
            if self.activation_name == "relu":
                act_module = nn.ReLU()
            elif self.activation_name == "silu":
                act_module = nn.SiLU()
            else:
                act_module = nn.GELU()

            self.net = nn.Sequential(
                nn.Linear(d_model, intermediate_size),
                act_module,
                nn.Dropout(config.dropout),
                nn.Linear(intermediate_size, d_model),
                nn.Dropout(config.dropout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for FeedForward.

        Args:
            x: Input tensor of shape (..., d_model).

        Returns:
            Output tensor of shape (..., d_model).
        """
        return self.net(x)
