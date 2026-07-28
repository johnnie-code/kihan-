"""Decoder Stack module for Cortex."""

import torch
from torch import nn

from cortex.config import CortexConfig
from cortex.normalization.norm import LayerNorm, RMSNorm
from cortex.transformer_block import TransformerBlock


class DecoderStack(nn.Module):
    """A configurable stack of Transformer Blocks.

    Manages layers of transformer blocks and sequentially forwards inputs.
    Returns the final hidden representation and a list of all layer attention weights.
    """

    def __init__(self, config: CortexConfig) -> None:
        """Initializes the DecoderStack.

        Args:
            config: Cortex configuration determining layers, norm type, etc.
        """
        super().__init__()
        self.config = config

        # Stack of Transformer blocks
        self.layers = nn.ModuleList(
            [TransformerBlock(config, pre_ln=True) for _ in range(config.num_layers)]
        )

        # Final normalization layer (standard for Pre-LN architectures)
        norm_fn = RMSNorm if config.norm_type.lower() == "rmsnorm" else LayerNorm
        self.final_norm = norm_fn(config.hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass through all layers.

        Args:
            x: Hidden representation of shape (batch_size, seq_len, hidden_size).
            mask: Optional attention mask of shape (..., seq_len, seq_len).
            is_causal: If True, applies causal mask inside attention layers.

        Returns:
            A tuple of:
            - output: Normalized final representation of shape (batch_size, seq_len, hidden_size).
            - all_attn_probs: List of attention probability tensors from each layer.
        """
        all_attn_probs = []

        for layer in self.layers:
            x, attn_probs = layer(x, mask=mask, is_causal=is_causal)
            all_attn_probs.append(attn_probs)

        # Apply final normalization
        output = self.final_norm(x)

        return output, all_attn_probs
