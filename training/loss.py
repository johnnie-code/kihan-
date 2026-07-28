"""Modular loss functions for Forge."""

import torch
from torch import nn


class CausalLMLoss(nn.Module):
    """Modular cross-entropy loss for Causal Language Modeling.

    Supports custom ignored tokens (such as padding tokens), sequence-level masks,
    and label smoothing.
    """

    def __init__(self, ignore_index: int = -100, label_smoothing: float = 0.0) -> None:
        """Initializes the loss module.

        Args:
            ignore_index: Token ID to ignore in loss calculation (e.g., padding token).
            label_smoothing: Amount of label smoothing to apply (0.0 means none).
        """
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes the loss.

        Args:
            logits: Logits output from the model of shape (batch_size, seq_len, vocab_size).
            targets: Target token IDs of shape (batch_size, seq_len).
            mask: Optional binary mask of shape (batch_size, seq_len) indicating
                which positions to include (1) or exclude (0) from the loss.

        Returns:
            The scalar loss tensor.
        """
        # Flat shapes: (batch_size * seq_len, vocab_size) and (batch_size * seq_len)
        vocab_size = logits.size(-1)
        flat_logits = logits.view(-1, vocab_size)
        flat_targets = targets.clone().view(-1)

        if mask is not None:
            # Apply mask by setting masked-out targets to the ignore_index
            flat_mask = mask.view(-1)
            flat_targets = torch.where(
                flat_mask.bool(),
                flat_targets,
                torch.tensor(self.ignore_index, device=targets.device),
            )

        # PyTorch cross_entropy natively handles ignore_index and label_smoothing
        return nn.functional.cross_entropy(
            flat_logits,
            flat_targets,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
