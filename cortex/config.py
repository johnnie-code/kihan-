"""Configuration management for the Cortex neural package."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cortex.exceptions import CortexConfigError
from utils.helpers import load_yaml_safe, save_yaml_safe


@dataclass
class CortexConfig:
    """Hyperparameter configuration for Cortex models."""

    num_layers: int = 6
    hidden_size: int = 384
    num_heads: int = 6
    vocab_size: int = 256
    max_seq_len: int = 512
    activation: str = "gelu"
    dropout: float = 0.1
    initializer_range: float = 0.02
    norm_type: str = "layernorm"
    attn_type: str = "scaled_dot_product"
    pos_type: str = "absolute"
    tie_weights: bool = True

    def validate(self) -> None:
        """Validates the configuration parameters strictly.

        Raises:
            CortexConfigError: If any of the configurations are invalid.
        """
        if not isinstance(self.num_layers, int) or self.num_layers <= 0:
            msg = f"num_layers must be a positive integer, got {self.num_layers}"
            raise CortexConfigError(msg)

        if not isinstance(self.hidden_size, int) or self.hidden_size <= 0:
            msg = f"hidden_size must be a positive integer, got {self.hidden_size}"
            raise CortexConfigError(msg)

        if not isinstance(self.num_heads, int) or self.num_heads <= 0:
            msg = f"num_heads must be a positive integer, got {self.num_heads}"
            raise CortexConfigError(msg)

        if self.hidden_size % self.num_heads != 0:
            msg = (
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
            raise CortexConfigError(msg)

        if not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
            msg = f"vocab_size must be a positive integer, got {self.vocab_size}"
            raise CortexConfigError(msg)

        if not isinstance(self.max_seq_len, int) or self.max_seq_len <= 0:
            msg = f"max_seq_len must be a positive integer, got {self.max_seq_len}"
            raise CortexConfigError(msg)

        supported_activations = {"relu", "gelu", "silu", "swiglu"}
        if self.activation.lower() not in supported_activations:
            msg = f"Unsupported activation: '{self.activation}'. Supported: {supported_activations}"
            raise CortexConfigError(msg)

        if not isinstance(self.dropout, (int, float)) or not (
            0.0 <= self.dropout < 1.0
        ):
            msg = f"dropout must be a float between 0.0 and 1.0, got {self.dropout}"
            raise CortexConfigError(msg)

        if (
            not isinstance(self.initializer_range, (int, float))
            or self.initializer_range <= 0
        ):
            msg = f"initializer_range must be a positive float, got {self.initializer_range}"
            raise CortexConfigError(msg)

        supported_norms = {"layernorm", "rmsnorm"}
        if self.norm_type.lower() not in supported_norms:
            msg = f"Unsupported norm_type: '{self.norm_type}'. Supported: {supported_norms}"
            raise CortexConfigError(msg)

        supported_attns = {"scaled_dot_product"}
        if self.attn_type.lower() not in supported_attns:
            msg = f"Unsupported attn_type: '{self.attn_type}'. Supported: {supported_attns}"
            raise CortexConfigError(msg)

        supported_positions = {"absolute", "none", "rope", "alibi"}
        if self.pos_type.lower() not in supported_positions:
            msg = f"Unsupported pos_type: '{self.pos_type}'. Supported: {supported_positions}"
            raise CortexConfigError(msg)

        if not isinstance(self.tie_weights, bool):
            msg = f"tie_weights must be a boolean, got {self.tie_weights}"
            raise CortexConfigError(msg)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CortexConfig":
        """Creates and validates a CortexConfig instance from a dictionary."""
        try:
            cleaned = {k: v for k, v in data.items() if v is not None}
            config = cls(**cleaned)
            config.validate()
            return config
        except CortexConfigError:
            raise
        except Exception as err:
            msg = f"Failed to instantiate CortexConfig from dict: {err}"
            raise CortexConfigError(msg) from err

    def to_dict(self) -> dict[str, Any]:
        """Serializes the configuration to a dictionary."""
        return asdict(self)

    @classmethod
    def load_from_yaml(cls, filepath: str | Path) -> "CortexConfig":
        """Loads and validates a CortexConfig from a YAML file."""
        data = load_yaml_safe(filepath)
        return cls.from_dict(data)

    def save_to_yaml(self, filepath: str | Path) -> None:
        """Saves the current configuration to a YAML file."""
        save_yaml_safe(filepath, self.to_dict())
