"""Generic Model Registry for Kihan OS.

Provides registry management for multiple foundation models and local checkpoints,
supporting dynamic metadata lookup, download triggers, integrity verification,
and automatic model instantiation/loading.
"""

from pathlib import Path
from typing import Any


class ModelRegistry:
    """A generic, model-agnostic registry capable of managing multiple foundation models."""

    def __init__(self) -> None:
        self._models: dict[str, dict[str, Any]] = {}
        # Register default models
        self.register(
            name="dummy",
            official_source="local",
            model_identifier="dummy-v1",
            version="1.0.0",
            license_type="MIT",
            architecture="cortex",
            tokenizer_backend="char",
            context_length=512,
            checkpoint_format="pytorch",
            adapter="ModelAdapter",
            metadata={
                "description": "Dummy character-level model for local testing and validation."
            },
            integrity_verification_info={"sha256": "dummy_hash"},
            memory_required_gb=0.1,
        )
        self.register(
            name="qwen2.5-coder",
            official_source="https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B",
            model_identifier="Qwen/Qwen2.5-Coder-0.5B",
            version="2.5.0",
            license_type="Apache-2.0",
            architecture="qwen",
            tokenizer_backend="bpe",
            context_length=4096,
            checkpoint_format="pytorch",
            adapter="ModelAdapter",
            metadata={
                "description": "State-of-the-art open-weight coding foundation model optimized for edge inference."
            },
            integrity_verification_info={"sha256": "qwen_0.5b_sha256_placeholder"},
            memory_required_gb=1.5,
        )
        self.register(
            name="kihan-nano-alpha",
            official_source="local",
            model_identifier="kihan-nano-alpha-v1",
            version="0.1.0",
            license_type="MIT",
            architecture="cortex",
            tokenizer_backend="bpe",
            context_length=512,
            checkpoint_format="pytorch",
            adapter="ModelAdapter",
            metadata={
                "description": "The first true Kihan model, optimized for edge devices."
            },
            integrity_verification_info={"sha256": "kihan_nano_alpha_sha256"},
            memory_required_gb=0.1,
            capabilities=["text-generation", "coding", "instruction-tuning"],
        )

    def register(
        self,
        name: str,
        official_source: str,
        model_identifier: str,
        version: str,
        license_type: str,
        architecture: str,
        tokenizer_backend: str,
        context_length: int,
        checkpoint_format: str,
        adapter: str,
        metadata: dict[str, Any],
        integrity_verification_info: dict[str, str],
        memory_required_gb: float = 1.0,
        capabilities: list[str] | None = None,
    ) -> None:
        """Registers a foundation model in the registry."""
        self._models[name.lower()] = {
            "name": name,
            "official_source": official_source,
            "model_identifier": model_identifier,
            "version": version,
            "license": license_type,
            "architecture": architecture,
            "tokenizer_backend": tokenizer_backend,
            "context_length": context_length,
            "checkpoint_format": checkpoint_format,
            "adapter": adapter,
            "metadata": metadata,
            "integrity_verification_info": integrity_verification_info,
            "memory_required_gb": memory_required_gb,
            "capabilities": capabilities or ["text-generation", "coding"],
            "installed": True,
        }

    def list_models(self) -> dict[str, dict[str, Any]]:
        """Lists all registered models."""
        return self._models

    def get_model_info(self, name: str) -> dict[str, Any]:
        """Gets information for a specific model."""
        model_key = name.lower()
        if model_key not in self._models:
            msg = f"Model '{name}' not found in registry."
            raise ValueError(msg)
        return self._models[model_key]

    def uninstall(self, name: str) -> None:
        """Uninstalls/deletes a model from the registry."""
        model_key = name.lower()
        if model_key not in self._models:
            msg = f"Model '{name}' not found in registry."
            raise ValueError(msg)
        del self._models[model_key]

    def load(
        self, name: str, checkpoint_path: str | Path | None = None, device: str = "cpu"
    ) -> Any:
        """Resolves metadata, downloads if missing, verifies integrity, loads tokenizer & adapter, and returns model."""
        model_info = self.get_model_info(name)

        # Determine checkpoint path (or fetch/locate via DownloadManager)
        from models.download import download_manager

        path = checkpoint_path or download_manager.get_cached_path(name)

        # Trigger download manager if checkpoint doesn't exist locally
        if not path or not Path(path).exists():
            path = download_manager.download_model(name)

        # Verify integrity
        if not download_manager.verify_integrity(
            path, model_info["integrity_verification_info"]
        ):
            msg = f"Integrity check failed for model '{name}' at checkpoint: {path}"
            raise ValueError(msg)

        # Load correct architecture adapter and construct CortexModel
        from inference.loader import ModelLoader
        from inference.sdk import Model

        model_instance = ModelLoader.load_model(
            checkpoint_path=path,
            device=device,
            model_name=name,
        )

        return Model(model_instance, model_name=name)


# Global Registry Instance
registry = ModelRegistry()
