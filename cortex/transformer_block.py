"""Transformer Block module for Cortex."""

import torch
from torch import nn

from cortex.attention.mha import MultiHeadAttention
from cortex.config import CortexConfig
from cortex.feedforward.ffn import FeedForward
from cortex.normalization.norm import LayerNorm, RMSNorm
from cortex.residual.residual import ResidualConnection


class TransformerBlock(nn.Module):
    """A single Transformer Block.

    Combines Multi-Head Attention, Feed-Forward Network, Layer/RMS Normalization,
    and Residual Connections. Supports Pre-LN (default/configurable) and Post-LN.
    """

    def __init__(self, config: CortexConfig, pre_ln: bool = True) -> None:
        """Initializes the TransformerBlock.

        Args:
            config: Cortex model configuration.
            pre_ln: If True, uses Pre-LayerNorm (Pre-LN). Otherwise Post-LN.
        """
        super().__init__()
        self.config = config
        self.pre_ln = pre_ln

        # Normalization type factory
        norm_fn = RMSNorm if config.norm_type.lower() == "rmsnorm" else LayerNorm

        self.norm1 = norm_fn(config.hidden_size)
        self.attn = MultiHeadAttention(config)
        self.residual1 = ResidualConnection(dropout=config.dropout)

        self.norm2 = norm_fn(config.hidden_size)
        self.ffn = FeedForward(config)
        self.residual2 = ResidualConnection(dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for the Transformer Block.

        Args:
            x: Input activations of shape (batch_size, seq_len, hidden_size).
            mask: Optional attention mask of shape (..., seq_len, seq_len).
            is_causal: If True, applies lower-triangular causal attention mask.

        Returns:
            A tuple of:
            - output: Hidden state representations of shape (batch_size, seq_len, hidden_size).
            - attn_probs: Attention weights of shape (batch_size, num_heads, seq_len, seq_len).
        """
        if self.pre_ln:
            # --- Pre-LN Pipeline ---
            # 1. Normalize and compute self-attention
            normed1 = self.norm1(x)
            attn_out, attn_probs = self.attn(
                q=normed1, k=normed1, v=normed1, mask=mask, is_causal=is_causal
            )
            # 2. Add residual connection
            x = self.residual1(x, attn_out)

            # 3. Normalize and compute FeedForward
            normed2 = self.norm2(x)
            ffn_out = self.ffn(normed2)
            # 4. Add residual connection
            output = self.residual2(x, ffn_out)
        else:
            # --- Post-LN Pipeline ---
            # 1. Compute self-attention and add residual
            attn_out, attn_probs = self.attn(
                q=x, k=x, v=x, mask=mask, is_causal=is_causal
            )
            x = self.residual1(x, attn_out)
            # 2. Normalize
            normed1 = self.norm1(x)

            # 3. Compute FeedForward and add residual
            ffn_out = self.ffn(normed1)
            x = self.residual2(normed1, ffn_out)
            # 4. Normalize
            output = self.norm2(x)

        return output, attn_probs
