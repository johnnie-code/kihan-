"""Multi-Head Attention (MHA) module for Cortex."""

import torch
from torch import nn

from cortex.attention.attention import ScaledDotProductAttention
from cortex.config import CortexConfig
from cortex.exceptions import CortexValidationError


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention layer.

    Splits hidden representations into multiple heads, performs Scaled Dot-Product
    Attention in parallel, and projects concatenated outputs back to the hidden size.
    """

    def __init__(self, config: CortexConfig) -> None:
        """Initializes the MultiHeadAttention layer.

        Args:
            config: Cortex configuration specifying hidden size, heads, and dropout.
        """
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.d_k = self.hidden_size // self.num_heads

        # Linear projections for Query, Key, and Value
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

        # Scaled Dot-Product Attention engine
        self.attention = ScaledDotProductAttention(dropout=config.dropout)

        # Output projection
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for Multi-Head Attention.

        Args:
            q: Query tensor of shape (batch_size, seq_len_q, hidden_size).
            k: Key tensor of shape (batch_size, seq_len_k, hidden_size).
            v: Value tensor of shape (batch_size, seq_len_v, hidden_size).
            mask: Optional attention mask of shape (..., seq_len_q, seq_len_k).
            is_causal: If True, applies lower-triangular causal attention mask.

        Returns:
            A tuple of:
            - output: Context representations of shape (batch_size, seq_len_q, hidden_size).
            - attn_probs: Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k).

        Raises:
            CortexValidationError: If inputs or dimensions are mismatched.
        """
        # Validate shapes are 3D
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            msg = (
                f"MultiHeadAttention inputs Q, K, V must be 3D, got shapes: "
                f"Q={list(q.shape)}, K={list(k.shape)}, V={list(v.shape)}"
            )
            raise CortexValidationError(msg)

        batch_size, seq_len_q, d_model = q.shape
        _, seq_len_k, _ = k.shape
        _, seq_len_v, _ = v.shape

        if (
            d_model != self.hidden_size
            or k.shape[-1] != self.hidden_size
            or v.shape[-1] != self.hidden_size
        ):
            msg = (
                f"Input hidden dimensions must match config hidden_size ({self.hidden_size}), "
                f"got Q_dim={d_model}, K_dim={k.shape[-1]}, V_dim={v.shape[-1]}"
            )
            raise CortexValidationError(msg)

        if seq_len_k != seq_len_v:
            msg = f"Key sequence length ({seq_len_k}) must match Value sequence length ({seq_len_v})."
            raise CortexValidationError(msg)

        # 1. Project inputs
        # Input tensor has dimensions of batch_size, seq_len, and hidden_size
        q_proj = self.q_proj(q)
        k_proj = self.k_proj(k)
        v_proj = self.v_proj(v)

        # 2. Reshape and transpose for multi-head attention
        q_split = q_proj.view(
            batch_size, seq_len_q, self.num_heads, self.d_k
        ).transpose(1, 2)
        k_split = k_proj.view(
            batch_size, seq_len_k, self.num_heads, self.d_k
        ).transpose(1, 2)
        v_split = v_proj.view(
            batch_size, seq_len_v, self.num_heads, self.d_k
        ).transpose(1, 2)

        # 3. Compute attention
        # out shape is batch_size, num_heads, seq_len_q, and d_k
        # attn_probs shape is batch_size, num_heads, seq_len_q, and seq_len_k
        out, attn_probs = self.attention(
            q_split, k_split, v_split, mask=mask, is_causal=is_causal
        )

        # 4. Transpose and concatenate back: (batch_size, seq_len_q, hidden_size)
        out_concat = (
            out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len_q, self.hidden_size)
        )

        # 5. Output projection with dropout
        output = self.dropout(self.out_proj(out_concat))

        return output, attn_probs
