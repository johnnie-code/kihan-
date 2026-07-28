"""Cortex Main Model Module."""

import torch
from torch import nn

from cortex.config import CortexConfig
from cortex.decoder.decoder_stack import DecoderStack
from cortex.embeddings.embeddings import CortexEmbeddings
from cortex.exceptions import CortexValidationError
from cortex.heads.lm_head import LanguageModelHead
from cortex.initialization import init_weights


class CortexModel(nn.Module):
    """The core Cortex Transformer model.

    Integrates CortexEmbeddings, DecoderStack, and LanguageModelHead into
    a complete, research-grade, production-ready Decoder-Only Transformer.
    """

    def __init__(self, config: CortexConfig) -> None:
        """Initializes the Cortex model.

        Args:
            config: Cortex model configuration.
        """
        super().__init__()
        self.config = config

        # 1. Initialize embeddings (Token + Position)
        self.embeddings = CortexEmbeddings(config)

        # 2. Initialize decoder layers
        self.decoder = DecoderStack(config)

        # 3. Initialize Language Model Head
        self.lm_head = LanguageModelHead(config)

        # 4. Tie weights if configured
        if config.tie_weights:
            self.lm_head.tie_weights(self.embeddings.token_embeddings)

        # 5. Initialize weights recursively
        self.apply(self._init_model_weights)

    def _init_model_weights(self, module: nn.Module) -> None:
        """Helper to initialize module weights."""
        init_weights(module, self.config)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass for the Cortex Transformer.

        Args:
            input_ids: Integer token IDs of shape (batch_size, seq_len).
            mask: Optional attention mask of shape (..., seq_len, seq_len).
            is_causal: If True, applies lower-triangular causal attention mask.

        Returns:
            A tuple containing:
            - logits: Vocabulary prediction logits of shape (batch_size, seq_len, vocab_size).
            - attention_weights: List of layer attention probability tensors of shape
              (batch_size, num_heads, seq_len, seq_len).

        Raises:
            CortexValidationError: If input tensors are invalid or sequence length exceeds bounds.
        """
        # Validate inputs
        if input_ids.ndim != 2:
            msg = f"input_ids must be a 2D tensor of shape (batch_size, seq_len), got shape {list(input_ids.shape)}"
            raise CortexValidationError(msg)

        _batch_size, seq_len = input_ids.shape
        if (
            seq_len > self.config.max_seq_len
            and self.config.pos_type.lower() == "learned"
        ):
            msg = (
                f"Input sequence length ({seq_len}) exceeds configured maximum "
                f"sequence length ({self.config.max_seq_len}) with learnable positional encoding."
            )
            raise CortexValidationError(msg)

        # 1. Extract embeddings
        x = self.embeddings(input_ids)

        # 2. Pass through decoder layers
        hidden_states, attention_weights = self.decoder(
            x, mask=mask, is_causal=is_causal
        )

        # 3. Project to vocabulary logits
        logits = self.lm_head(hidden_states)

        return logits, attention_weights

    def get_parameter_count(self) -> int:
        """Calculates total parameter count of the model (both trainable and non-trainable)."""
        return sum(p.numel() for p in self.parameters())

    def get_trainable_parameter_count(self) -> int:
        """Calculates total trainable parameter count of the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
