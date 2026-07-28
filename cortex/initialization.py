"""Weight initialization utilities for Cortex neural layers."""

import torch
from torch import nn

from cortex.config import CortexConfig


def init_weights(module: nn.Module, config: CortexConfig) -> None:
    """Recursively initializes neural network parameters according to CortexConfig.

    Standard transformer initialization:
    - Linear: normal distribution (mean=0.0, std=initializer_range). Bias is set to 0.
    - Embedding: normal distribution (mean=0.0, std=initializer_range).
    - LayerNorm/RMSNorm: weights (gain) set to 1.0, bias (if exists) set to 0.0.

    Args:
        module: The torch module to initialize.
        config: The Cortex configuration specifying standard deviation.
    """
    std = config.initializer_range

    if isinstance(module, nn.Linear):
        # Initialize weights with standard normal distribution
        torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Embedding):
        # Initialize embeddings
        torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        if (
            hasattr(module, "padding_idx")
            and module.padding_idx is not None
            and 0 <= module.padding_idx < module.weight.size(0)
        ):
            torch.nn.init.zeros_(module.weight[module.padding_idx])

    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
        if hasattr(module, "weight") and module.weight is not None:
            torch.nn.init.ones_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            torch.nn.init.zeros_(module.bias)
