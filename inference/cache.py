"""Dynamic Key-Value (KV) Cache module for Kihan OS (Pulse).

Provides structured dynamic caching of KV tensor projection matrices during autoregressive
decoding steps, skipping O(N) calculations and preserving edge execution battery life.
"""

import torch


class KVCache:
    """Manages cached self-attention projections for decoded sequences."""

    def __init__(self) -> None:
        # Cache dict structured as: {layer_idx: (key_states, value_states)}
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def is_empty(self) -> bool:
        """Checks if the cache is currently unpopulated."""
        return len(self._cache) == 0

    def update(
        self, layer_idx: int, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Appends new key-value matrices to the current layer cache and returns merged keys/values."""
        if layer_idx not in self._cache:
            self._cache[layer_idx] = (key, value)
            return key, value

        cached_key, cached_value = self._cache[layer_idx]
        # Concat along seq_len dimension (assumed to be dimension 2 in standard [B, H, S, D] structure)
        updated_key = torch.cat([cached_key, key], dim=2)
        updated_value = torch.cat([cached_value, value], dim=2)

        self._cache[layer_idx] = (updated_key, updated_value)
        return updated_key, updated_value

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Retrieves cached key and value states for a specific layer."""
        return self._cache.get(layer_idx)

    def clear(self) -> None:
        """Flushes all keys and values from memory."""
        self._cache.clear()
