"""Checkpoint management and serialization system for Cortex."""

import time
from pathlib import Path
from typing import Any

import torch

from cortex.config import CortexConfig
from cortex.exceptions import CortexConfigError, CortexValidationError
from cortex.model.model import CortexModel


def save_checkpoint(
    model: CortexModel,
    filepath: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """Saves a model checkpoint including state_dict, config, and metadata.

    Args:
        model: CortexModel instance to save.
        filepath: Target destination for the checkpoint.
        extra_metadata: Optional dictionary of supplementary metadata to persist.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "version": "1.0.0",
        "timestamp": time.time(),
        "config": model.config.to_dict(),
        "total_params": model.get_parameter_count(),
    }
    if extra_metadata is not None:
        metadata.update(extra_metadata)

    checkpoint = {
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }

    torch.save(checkpoint, path)


def load_checkpoint(
    filepath: str | Path,
    strict: bool = True,
) -> tuple[CortexModel, dict[str, Any]]:
    """Loads a saved checkpoint, validates its config, and returns the instantiated model.

    Args:
        filepath: Path to the checkpoint file.
        strict: If True, strictly validates parameter shapes match configuration.

    Returns:
        A tuple of:
        - model: Instantiated CortexModel loaded with weights.
        - metadata: Dictionary containing persisted metadata.

    Raises:
        CortexValidationError: If the checkpoint is corrupted or structurally invalid.
        CortexConfigError: If config parsing fails.
    """
    path = Path(filepath)
    if not path.exists():
        msg = f"Checkpoint file not found: {path}"
        raise FileNotFoundError(msg)

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as err:
        msg = f"Failed to load checkpoint file {path}: {err}"
        raise CortexValidationError(msg) from err

    if "state_dict" not in checkpoint or "metadata" not in checkpoint:
        msg = (
            "Invalid checkpoint format: 'state_dict' and 'metadata' are required keys."
        )
        raise CortexValidationError(msg)

    metadata = checkpoint["metadata"]
    config_dict = metadata.get("config")
    if not config_dict:
        msg = "Missing model configuration inside checkpoint metadata."
        raise CortexValidationError(msg)

    # 1. Parse and validate config
    try:
        config = CortexConfig.from_dict(config_dict)
    except Exception as err:
        msg = f"Incompatible or invalid config in checkpoint metadata: {err}"
        raise CortexConfigError(msg) from err

    # 2. Re-instantiate model
    model = CortexModel(config)

    # 3. Load state dict
    try:
        model.load_state_dict(checkpoint["state_dict"], strict=strict)
    except Exception as err:
        msg = f"Failed to load state_dict into model: {err}"
        raise CortexValidationError(msg) from err

    return model, metadata
