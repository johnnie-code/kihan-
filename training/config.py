"""Configuration dataclasses, validation, and serialization/deserialization for Forge."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cortex.config import CortexConfig
from utils.helpers import ConfigError, load_yaml_safe, save_yaml_safe


@dataclass
class ForgeDatasetConfig:
    """Configuration for Forge data pipelines."""

    paths: list[str] = field(default_factory=list)
    extensions: list[str] = field(
        default_factory=lambda: [
            ".py",
            ".js",
            ".ts",
            ".html",
            ".css",
            ".json",
            ".md",
            ".yaml",
            ".yml",
        ]
    )
    ignore_patterns: list[str] = field(default_factory=list)
    val_ratio: float = 0.1
    chunk_mode: bool = True
    max_seq_len: int = 512

    def validate(self) -> None:
        """Validates the dataset configuration."""
        if not isinstance(self.paths, list) or not all(
            isinstance(p, str) for p in self.paths
        ):
            msg = "dataset.paths must be a list of strings"
            raise ConfigError(msg)
        if not isinstance(self.extensions, list) or not all(
            isinstance(e, str) for e in self.extensions
        ):
            msg = "dataset.extensions must be a list of strings"
            raise ConfigError(msg)
        if not isinstance(self.ignore_patterns, list) or not all(
            isinstance(ip, str) for ip in self.ignore_patterns
        ):
            msg = "dataset.ignore_patterns must be a list of strings"
            raise ConfigError(msg)
        if not (0.0 <= self.val_ratio < 1.0):
            msg = f"dataset.val_ratio must be between 0.0 and 1.0, got {self.val_ratio}"
            raise ConfigError(msg)
        if not isinstance(self.chunk_mode, bool):
            msg = "dataset.chunk_mode must be a boolean"
            raise ConfigError(msg)
        if self.max_seq_len <= 0:
            msg = f"dataset.max_seq_len must be a positive integer, got {self.max_seq_len}"
            raise ConfigError(msg)


@dataclass
class ForgeOptimizerConfig:
    """Configuration for Forge training optimizers."""

    type: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    momentum: float = 0.9

    def validate(self) -> None:
        """Validates the optimizer configuration."""
        supported = {"adamw", "sgd"}
        if self.type.lower() not in supported:
            msg = f"Unsupported optimizer type: {self.type}. Supported: {supported}"
            raise ConfigError(msg)
        if self.lr <= 0:
            msg = f"optimizer.lr must be a positive float, got {self.lr}"
            raise ConfigError(msg)
        if self.weight_decay < 0:
            msg = (
                f"optimizer.weight_decay must be non-negative, got {self.weight_decay}"
            )
            raise ConfigError(msg)
        if not (0.0 <= self.beta1 < 1.0):
            msg = "optimizer.beta1 must be between 0.0 and 1.0"
            raise ConfigError(msg)
        if not (0.0 <= self.beta2 < 1.0):
            msg = "optimizer.beta2 must be between 0.0 and 1.0"
            raise ConfigError(msg)
        if self.epsilon <= 0:
            msg = "optimizer.epsilon must be a positive float"
            raise ConfigError(msg)
        if not (0.0 <= self.momentum < 1.0):
            msg = "optimizer.momentum must be between 0.0 and 1.0"
            raise ConfigError(msg)


@dataclass
class ForgeSchedulerConfig:
    """Configuration for learning rate schedulers."""

    type: str = "cosine"
    warmup_steps: int = 0
    warmup_ratio: float = 0.0
    min_lr_ratio: float = 0.0

    def validate(self) -> None:
        """Validates the scheduler configuration."""
        supported = {"cosine", "linear", "constant"}
        if self.type.lower() not in supported:
            msg = f"Unsupported scheduler type: {self.type}. Supported: {supported}"
            raise ConfigError(msg)
        if self.warmup_steps < 0:
            msg = (
                f"scheduler.warmup_steps must be non-negative, got {self.warmup_steps}"
            )
            raise ConfigError(msg)
        if not (0.0 <= self.warmup_ratio < 1.0):
            msg = (
                f"scheduler.warmup_ratio must be in [0.0, 1.0), got {self.warmup_ratio}"
            )
            raise ConfigError(msg)
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            msg = (
                f"scheduler.min_lr_ratio must be in [0.0, 1.0], got {self.min_lr_ratio}"
            )
            raise ConfigError(msg)


@dataclass
class ForgeLoggingConfig:
    """Configuration for Forge training logging."""

    log_interval: int = 10
    use_console: bool = True
    log_file: str | None = None

    def validate(self) -> None:
        """Validates the logging configuration."""
        if self.log_interval <= 0:
            msg = f"logging.log_interval must be positive, got {self.log_interval}"
            raise ConfigError(msg)


@dataclass
class ForgeCheckpointConfig:
    """Configuration for model checkpoint saving and loading."""

    save_dir: str = "checkpoints"
    save_interval_epochs: int = 1
    save_interval_steps: int | None = None
    save_best: bool = True
    keep_last_n: int = 5
    resume_path: str | None = None

    def validate(self) -> None:
        """Validates the checkpoint configuration."""
        if self.save_interval_epochs <= 0:
            msg = f"checkpoint.save_interval_epochs must be positive, got {self.save_interval_epochs}"
            raise ConfigError(msg)
        if self.save_interval_steps is not None and self.save_interval_steps <= 0:
            msg = f"checkpoint.save_interval_steps must be positive, got {self.save_interval_steps}"
            raise ConfigError(msg)
        if self.keep_last_n <= 0:
            msg = f"checkpoint.keep_last_n must be positive, got {self.keep_last_n}"
            raise ConfigError(msg)


@dataclass
class ForgeEarlyStoppingConfig:
    """Configuration for early stopping."""

    patience: int = 5
    min_delta: float = 1e-4
    monitor: str = "val_loss"
    enabled: bool = False

    def validate(self) -> None:
        """Validates the early stopping configuration."""
        if self.patience <= 0:
            msg = f"early_stopping.patience must be positive, got {self.patience}"
            raise ConfigError(msg)
        if self.min_delta < 0:
            msg = f"early_stopping.min_delta must be non-negative, got {self.min_delta}"
            raise ConfigError(msg)


@dataclass
class ForgeTrainingConfig:
    """General training parameters."""

    epochs: int = 3
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    grad_clip: float | None = 1.0
    mixed_precision: str = "fp32"
    device: str = "auto"
    seed: int = 42

    def validate(self) -> None:
        """Validates general training settings."""
        if self.epochs <= 0:
            msg = f"training.epochs must be positive, got {self.epochs}"
            raise ConfigError(msg)
        if self.batch_size <= 0:
            msg = f"training.batch_size must be positive, got {self.batch_size}"
            raise ConfigError(msg)
        if self.gradient_accumulation_steps <= 0:
            msg = "training.gradient_accumulation_steps must be positive"
            raise ConfigError(msg)
        if self.grad_clip is not None and self.grad_clip <= 0:
            msg = "training.grad_clip must be positive"
            raise ConfigError(msg)

        supported_precisions = {"fp32", "fp16", "bf16"}
        if self.mixed_precision.lower() not in supported_precisions:
            msg = (
                f"Unsupported mixed precision: {self.mixed_precision}. "
                f"Supported: {supported_precisions}"
            )
            raise ConfigError(msg)


@dataclass
class ForgeConfig:
    """Unified configuration for Epic 4 - Forge Training Platform."""

    model: CortexConfig = field(default_factory=CortexConfig)
    dataset: ForgeDatasetConfig = field(default_factory=ForgeDatasetConfig)
    optimizer: ForgeOptimizerConfig = field(default_factory=ForgeOptimizerConfig)
    scheduler: ForgeSchedulerConfig = field(default_factory=ForgeSchedulerConfig)
    logging: ForgeLoggingConfig = field(default_factory=ForgeLoggingConfig)
    checkpoint: ForgeCheckpointConfig = field(default_factory=ForgeCheckpointConfig)
    early_stopping: ForgeEarlyStoppingConfig = field(
        default_factory=ForgeEarlyStoppingConfig
    )
    training: ForgeTrainingConfig = field(default_factory=ForgeTrainingConfig)
    run_name: str = "forge_run"

    def validate(self) -> None:
        """Recursively validates all configuration blocks."""
        self.model.validate()
        self.dataset.validate()
        self.optimizer.validate()
        self.scheduler.validate()
        self.logging.validate()
        self.checkpoint.validate()
        self.early_stopping.validate()
        self.training.validate()

        if not isinstance(self.run_name, str) or not self.run_name.strip():
            msg = "run_name must be a non-empty string"
            raise ConfigError(msg)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the configuration into a nested dictionary."""
        return {
            "model": self.model.to_dict(),
            "dataset": asdict(self.dataset),
            "optimizer": asdict(self.optimizer),
            "scheduler": asdict(self.scheduler),
            "logging": asdict(self.logging),
            "checkpoint": asdict(self.checkpoint),
            "early_stopping": asdict(self.early_stopping),
            "training": asdict(self.training),
            "run_name": self.run_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ForgeConfig":
        """Deserializes and populates a ForgeConfig instance from a dictionary."""
        try:
            model_dict = data.get("model", {})
            model_cfg = (
                CortexConfig.from_dict(model_dict) if model_dict else CortexConfig()
            )

            dataset_cfg = ForgeDatasetConfig(**data.get("dataset", {}))
            optimizer_cfg = ForgeOptimizerConfig(**data.get("optimizer", {}))
            scheduler_cfg = ForgeSchedulerConfig(**data.get("scheduler", {}))
            logging_cfg = ForgeLoggingConfig(**data.get("logging", {}))
            checkpoint_cfg = ForgeCheckpointConfig(**data.get("checkpoint", {}))
            early_stopping_cfg = ForgeEarlyStoppingConfig(
                **data.get("early_stopping", {})
            )
            training_cfg = ForgeTrainingConfig(**data.get("training", {}))
            run_name = data.get("run_name", "forge_run")

            config = cls(
                model=model_cfg,
                dataset=dataset_cfg,
                optimizer=optimizer_cfg,
                scheduler=scheduler_cfg,
                logging=logging_cfg,
                checkpoint=checkpoint_cfg,
                early_stopping=early_stopping_cfg,
                training=training_cfg,
                run_name=run_name,
            )
            config.validate()
            return config
        except ConfigError:
            raise
        except Exception as err:
            msg = f"Failed to instantiate ForgeConfig from dict: {err}"
            raise ConfigError(msg) from err

    @classmethod
    def load_from_yaml(cls, filepath: str | Path) -> "ForgeConfig":
        """Loads, parses, and validates a ForgeConfig from a YAML file."""
        data = load_yaml_safe(filepath)
        return cls.from_dict(data)

    def save_to_yaml(self, filepath: str | Path) -> None:
        """Saves the current config to a YAML file."""
        save_yaml_safe(filepath, self.to_dict())
