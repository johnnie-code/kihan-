"""Model Loader and checkpoint verify component for Kihan OS (Pulse).

Coordinates low-memory state-dict bindings, device alignment, and schema verification.
"""

from pathlib import Path
from typing import Any

import torch

from cortex.model.model import CortexModel
from models.adapter import ModelAdapter


class ModelLoader:
    """Safely loads models and state dictionaries with memory constraints in mind."""

    @staticmethod
    def verify_checkpoint_integrity(checkpoint_path: Path | str) -> bool:
        """Runs basic schema checks on target weights file to verify it's a valid PyTorch checkpoint."""
        path = Path(checkpoint_path)
        if not path.exists():
            return False
        try:
            # Load with map_location="cpu" to inspect
            data = torch.load(path, map_location="cpu")
            if not isinstance(data, dict):
                return False
            # Check for standard state dict presence or direct state dict keys
            return "state_dict" in data or any("weight" in k for k in data.keys())
        except Exception:
            return False

    @staticmethod
    def load_model(
        checkpoint_path: Path | str,
        device: str = "cpu",
        model_name: str = "qwen2.5-coder",
    ) -> CortexModel:
        """Instantiates CortexModel, adapts weights from HF/checkpoint, and transfers to target device."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {path}")

        # Determine if it's a state dict directly or a wrapped train checkpoint
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )

        # Get adapted model config mapping
        # Supports overrides stored in metadata if any
        overrides: dict[str, Any] = {}
        if isinstance(checkpoint, dict) and "metadata" in checkpoint:
            metadata = checkpoint["metadata"]
            if "config" in metadata:
                # If a config dictionary was saved (e.g. by Forge), reuse its properties
                conf_dict = metadata["config"]
                if "model" in conf_dict:
                    overrides = conf_dict["model"]
                else:
                    overrides = conf_dict

        # Utilize ModelAdapter to construct and fill the neural core model
        model = ModelAdapter.load_adapted_model(
            model_name=model_name,
            state_dict=state_dict,
            overrides=overrides,
        )

        model.to(device)
        return model
