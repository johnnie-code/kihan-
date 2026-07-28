"""Pluggable position encoding modules for Cortex."""

import math
from abc import ABC, abstractmethod

import torch
from torch import nn


class BasePositionalEncoding(nn.Module, ABC):
    """Abstract base class for positional encodings in Cortex."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for positional encoding.

        Args:
            x: Input token embeddings of shape (batch_size, seq_len, d_model).

        Returns:
            Embeddings with positional information applied or encoded.
        """


class SinusoidalPositionalEncoding(BasePositionalEncoding):
    """Classic Sinusoidal Positional Encoding.

    Calculates fixed sinusoidal position embeddings and adds them to token embeddings.
    """

    def __init__(self, d_model: int, max_seq_len: int = 512) -> None:
        """Initializes SinusoidalPositionalEncoding.

        Args:
            d_model: Dimension of the model embeddings.
            max_seq_len: Maximum length of sequences.
        """
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Create positional encoding matrix
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        # Handle odd d_model dimension safely
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        # Register buffer to prevent registering it as a parameter
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds fixed sinusoidal position embeddings to the input embeddings.

        Args:
            x: Input embeddings of shape (batch_size, seq_len, d_model).

        Returns:
            Tensor of same shape with position embeddings added.
        """
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            pe = self._generate_dynamic_pe(seq_len, x.device)
            return x + pe
        pe_tensor = self.pe
        assert isinstance(pe_tensor, torch.Tensor)
        return x + pe_tensor[:, :seq_len, :]

    def _generate_dynamic_pe(self, seq_len: int, device: torch.device) -> torch.Tensor:
        pe = torch.zeros(seq_len, self.d_model, device=device)
        position = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(
            1
        )
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float, device=device)
            * -(math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if self.d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[: self.d_model // 2])
        return pe.unsqueeze(0)


class LearnedPositionalEncoding(BasePositionalEncoding):
    """Learned Absolute Positional Encoding."""

    def __init__(self, d_model: int, max_seq_len: int = 512) -> None:
        """Initializes LearnedPositionalEncoding.

        Args:
            d_model: Dimension of the model embeddings.
            max_seq_len: Maximum length of sequences.
        """
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pe = nn.Embedding(max_seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds learned positional embeddings to input embeddings.

        Args:
            x: Input embeddings of shape (batch_size, seq_len, d_model).

        Returns:
            Tensor of same shape with position embeddings added.

        Raises:
            CortexValidationError: If sequence length exceeds max_seq_len.
        """
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            from cortex.exceptions import CortexValidationError

            msg = (
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len} "
                f"of LearnedPositionalEncoding."
            )
            raise CortexValidationError(msg)
        positions = torch.arange(
            0, seq_len, dtype=torch.long, device=x.device
        ).unsqueeze(0)
        return x + self.pe(positions)
