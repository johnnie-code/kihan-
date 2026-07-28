"""Kihan Configuration Management.

Defines the structure, defaults, validation, and serialization/deserialization
for Kihan's configuration system.
"""

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from utils.helpers import ConfigError, load_yaml_safe, save_yaml_safe


@dataclass
class DatasetConfig:
    """Configuration for dataset scanning and pipelines."""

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
            ".mq5",
            ".mqh",
        ]
    )
    ignore_patterns: list[str] = field(
        default_factory=lambda: [
            "**/.*",  # Hidden files/directories
            "**/venv/**",
            "**/.venv/**",
            "**/env/**",
            "**/build/**",
            "**/dist/**",
            "**/out/**",
            "**/__pycache__/**",
            "**/.pytest_cache/**",
            "**/.mypy_cache/**",
        ]
    )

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


@dataclass
class TokenizerConfig:
    """Configuration for the character-level tokenizer and vocabulary."""

    type: str = "character"
    vocab_path: str | None = None
    special_tokens: dict[str, int] = field(
        default_factory=lambda: {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3,
        }
    )

    def validate(self) -> None:
        """Validates the tokenizer configuration."""
        if self.type != "character":
            msg = f"Unsupported tokenizer type: {self.type}. Currently only 'character' is supported."
            raise ConfigError(msg)

        if not isinstance(self.special_tokens, dict):
            msg = "tokenizer.special_tokens must be a dictionary"
            raise ConfigError(msg)

        # Validate core special tokens
        for token, expected_id in [
            ("<PAD>", 0),
            ("<UNK>", 1),
            ("<BOS>", 2),
            ("<EOS>", 3),
        ]:
            if token not in self.special_tokens:
                msg = f"Missing required special token: '{token}'"
                raise ConfigError(msg)
            if self.special_tokens[token] != expected_id:
                msg = f"Special token '{token}' must map to ID {expected_id}, got {self.special_tokens[token]}"
                raise ConfigError(msg)


@dataclass
class LoggingConfig:
    """Configuration for Kihan's logging system."""

    level: str = "INFO"
    log_file: str | None = None
    max_bytes: int = 10 * 1024 * 1024  # 10 MB
    backup_count: int = 5

    def validate(self) -> None:
        """Validates the logging configuration."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level.upper() not in valid_levels:
            msg = f"Invalid log level: {self.level}. Must be one of {valid_levels}"
            raise ConfigError(msg)
        if not isinstance(self.max_bytes, int) or self.max_bytes <= 0:
            msg = "logging.max_bytes must be a positive integer"
            raise ConfigError(msg)
        if not isinstance(self.backup_count, int) or self.backup_count < 0:
            msg = "logging.backup_count must be a non-negative integer"
            raise ConfigError(msg)


@dataclass
class TrainingConfig:
    """Placeholder configuration for future training epics."""

    batch_size: int = 32
    learning_rate: float = 1e-4
    epochs: int = 5
    max_seq_len: int = 512

    def validate(self) -> None:
        """Validates the training placeholders."""
        if self.batch_size <= 0:
            msg = "training.batch_size must be a positive integer"
            raise ConfigError(msg)
        if self.learning_rate <= 0:
            msg = "training.learning_rate must be a positive float"
            raise ConfigError(msg)
        if self.epochs <= 0:
            msg = "training.epochs must be a positive integer"
            raise ConfigError(msg)
        if self.max_seq_len <= 0:
            msg = "training.max_seq_len must be a positive integer"
            raise ConfigError(msg)


@dataclass
class EnvironmentConfig:
    """Auto-detected and manual environment settings."""

    platform: str = "desktop"
    is_mobile: bool = False

    def __post_init__(self) -> None:
        """Automatically detects mobile platform environments."""
        # Auto-detect Android
        is_android = sys.platform == "android" or "ANDROID_ROOT" in os.environ
        if is_android:
            self.platform = "android"
            self.is_mobile = True

    def validate(self) -> None:
        """Validates the environment settings."""
        if not isinstance(self.is_mobile, bool):
            msg = "environment.is_mobile must be a boolean"
            raise ConfigError(msg)


@dataclass
class KihanConfig:
    """Main configuration class holding all Kihan settings."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)

    def validate(self) -> None:
        """Recursively validates all configuration sections."""
        self.dataset.validate()
        self.tokenizer.validate()
        self.logging.validate()
        self.training.validate()
        self.environment.validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KihanConfig":
        """Creates a KihanConfig instance from a dictionary.

        Args:
            data: A nested dictionary representing the configuration.

        Returns:
            A populated KihanConfig instance.

        Raises:
            ConfigError: If configuration contains malformed values.
        """
        try:
            dataset_data = data.get("dataset", {})
            tokenizer_data = data.get("tokenizer", {})
            logging_data = data.get("logging", {})
            training_data = data.get("training", {})
            env_data = data.get("environment", {})

            # Clean null/empty values and map keys
            # to preserve dataclass defaults when keys are missing.
            dataset = DatasetConfig(**dataset_data) if dataset_data else DatasetConfig()
            tokenizer = (
                TokenizerConfig(**tokenizer_data)
                if tokenizer_data
                else TokenizerConfig()
            )
            logging = LoggingConfig(**logging_data) if logging_data else LoggingConfig()
            training = (
                TrainingConfig(**training_data) if training_data else TrainingConfig()
            )
            environment = (
                EnvironmentConfig(**env_data) if env_data else EnvironmentConfig()
            )

            config = cls(
                dataset=dataset,
                tokenizer=tokenizer,
                logging=logging,
                training=training,
                environment=environment,
            )
            config.validate()
            return config
        except ConfigError:
            raise
        except Exception as err:
            msg = f"Failed to instantiate KihanConfig from dict: {err}"
            raise ConfigError(msg) from err

    @classmethod
    def load_from_yaml(cls, filepath: str | Path) -> "KihanConfig":
        """Loads and validates a KihanConfig from a YAML file.

        Args:
            filepath: Path to the YAML configuration file.

        Returns:
            A validated KihanConfig instance.

        Raises:
            ConfigError: If the file is missing or has invalid configuration.
        """
        data = load_yaml_safe(filepath)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the configuration to a dictionary."""
        return asdict(self)

    def save_to_yaml(self, filepath: str | Path) -> None:
        """Saves the current configuration to a YAML file.

        Args:
            filepath: Destination file path.
        """
        save_yaml_safe(filepath, self.to_dict())
