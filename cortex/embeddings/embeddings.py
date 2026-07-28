"""Embeddings module for Cortex."""

import torch
from torch import nn

from cortex.config import CortexConfig
from cortex.exceptions import CortexValidationError
from cortex.position.positional import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
)


class CortexEmbeddings(nn.Module):
    """Embeddings layer for Cortex.

    Combines token embeddings with pluggable positional encodings.
    """

    def __init__(self, config: CortexConfig) -> None:
        """Initializes CortexEmbeddings.

        Args:
            config: Cortex model configuration.
        """
        super().__init__()
        self.config = config
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)

        # Build positional encoding based on config
        pos_type = config.pos_type.lower()
        self.position_embeddings: nn.Module | None
        if pos_type == "absolute":
            self.position_embeddings = SinusoidalPositionalEncoding(
                config.hidden_size, config.max_seq_len
            )
        elif pos_type == "learned":
            self.position_embeddings = LearnedPositionalEncoding(
                config.hidden_size, config.max_seq_len
            )
        else:
            self.position_embeddings = None

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass for Embeddings.

        Args:
            input_ids: Input token ID tensor of shape (batch_size, seq_len).

        Returns:
            Combined embeddings of shape (batch_size, seq_len, hidden_size).

        Raises:
            CortexValidationError: If input shapes are invalid.
        """
        if input_ids.ndim != 2:
            msg = f"input_ids must be a 2D tensor of shape (batch_size, seq_len), got shape {list(input_ids.shape)}"
            raise CortexValidationError(msg)

        # Extract embeddings
        embeddings = self.token_embeddings(input_ids)

        # Apply positional encoding if present
        if self.position_embeddings is not None:
            embeddings = self.position_embeddings(embeddings)

        embeddings = self.dropout(embeddings)

        # Validate final dimension matches config
        expected_shape = (*input_ids.shape, self.config.hidden_size)
        if embeddings.shape != expected_shape:
            msg = f"Expected embeddings shape {expected_shape}, got {list(embeddings.shape)}"
            raise CortexValidationError(msg)

        return embeddings
