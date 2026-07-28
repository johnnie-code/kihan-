"""Language Model Head module for Cortex."""

import torch
from torch import nn

from cortex.config import CortexConfig


class LanguageModelHead(nn.Module):
    """Language Modeling Head.

    Projects final hidden states to vocabulary logits.
    Supports weight-tying with token embeddings to reduce parameter counts.
    """

    def __init__(self, config: CortexConfig) -> None:
        """Initializes the LanguageModelHead.

        Args:
            config: Cortex configuration determining hidden size and vocab size.
        """
        super().__init__()
        self.config = config
        self.proj = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def tie_weights(self, token_embeddings: nn.Embedding) -> None:
        """Ties weights of the projection layer to the provided token embeddings.

        Args:
            token_embeddings: nn.Embedding instance whose weights will be shared.
        """
        self.proj.weight = token_embeddings.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the Language Model Head.

        Args:
            x: Input hidden states of shape (batch_size, seq_len, hidden_size).

        Returns:
            Logits tensor of shape (batch_size, seq_len, vocab_size).
        """
        return self.proj(x)
