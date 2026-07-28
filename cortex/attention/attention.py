"""Scaled Dot-Product Attention module for Cortex."""

import math

import torch
from torch import nn

from cortex.exceptions import CortexValidationError


class ScaledDotProductAttention(nn.Module):
    """Computes Scaled Dot-Product Attention.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """

    def __init__(self, dropout: float = 0.0) -> None:
        """Initializes ScaledDotProductAttention.

        Args:
            dropout: Dropout probability for attention weights.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for Scaled Dot-Product Attention.

        Expected shapes:
        - q: (batch_size, num_heads, seq_len_q, d_k)
        - k: (batch_size, num_heads, seq_len_k, d_k)
        - v: (batch_size, num_heads, seq_len_v, d_v) (usually d_v == d_k)

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            mask: Optional attention mask of shape (..., seq_len_q, seq_len_k).
            is_causal: If True, applies an autoregressive causal mask automatically.

        Returns:
            A tuple containing:
            - output: Attention context tensor of shape (batch_size, num_heads, seq_len_q, d_v).
            - attn_probs: Attention weights tensor of shape (batch_size, num_heads, seq_len_q, seq_len_k).

        Raises:
            CortexValidationError: If tensor shapes or masks are invalid or mismatched.
        """
        # Validate dimensions
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            msg = (
                f"Q, K, V must be 4D tensors, got shapes: "
                f"Q={list(q.shape)}, K={list(k.shape)}, V={list(v.shape)}"
            )
            raise CortexValidationError(msg)

        _batch_size, _num_heads, seq_len_q, d_k = q.shape
        _, _, seq_len_k, _ = k.shape
        _, _, seq_len_v, _d_v = v.shape

        if seq_len_k != seq_len_v:
            msg = f"Key sequence length ({seq_len_k}) must match Value sequence length ({seq_len_v})."
            raise CortexValidationError(msg)

        if k.shape[-1] != d_k:
            msg = f"Query dimension ({d_k}) must match Key dimension ({k.shape[-1]})."
            raise CortexValidationError(msg)

        # Compute dot-product attention scores: (batch_size, num_heads, seq_len_q, seq_len_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply causal masking if requested
        if is_causal:
            # Create a lower triangular mask of ones
            causal_mask = torch.triu(
                torch.full((seq_len_q, seq_len_k), float("-inf"), device=q.device),
                diagonal=1,
            )
            scores = scores + causal_mask

        # Apply user-defined attention mask if provided
        if mask is not None:
            # If mask is 3D (batch_size, seq_len_q, seq_len_k), unsqueeze to 4D to support head broadcasting
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            # Validate mask broadcast compatibility
            try:
                # Add check to prevent issues if mask contains booleans (convert to float additive)
                if mask.dtype == torch.bool:
                    additive_mask = torch.zeros_like(mask, dtype=scores.dtype)
                    additive_mask = additive_mask.masked_fill(~mask, float("-inf"))
                    scores = scores + additive_mask
                else:
                    scores = scores + mask
            except Exception as err:
                msg = (
                    f"Provided mask of shape {list(mask.shape)} is not compatible "
                    f"with attention scores of shape {list(scores.shape)}: {err}"
                )
                raise CortexValidationError(msg) from err

        # Softmax over the key dimension
        attn_probs = torch.softmax(scores, dim=-1)

        # Apply attention dropout
        attn_probs = self.dropout(attn_probs)

        # Weighted sum of values: (batch_size, num_heads, seq_len_q, d_v)
        output = torch.matmul(attn_probs, v)

        return output, attn_probs
