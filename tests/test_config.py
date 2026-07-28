"""Unit tests for Kihan's configuration system."""

from pathlib import Path

import pytest

from configs.config import KihanConfig
from utils.helpers import ConfigError


def test_config_defaults() -> None:
    """Verify that KihanConfig initializes with correct, robust default values."""
    config = KihanConfig()
    config.validate()

    assert config.tokenizer.type == "character"
    assert "<PAD>" in config.tokenizer.special_tokens
    assert config.logging.level == "INFO"
    assert config.training.batch_size == 32
    assert config.environment.platform in ("desktop", "android")


def test_config_from_dict_and_to_dict() -> None:
    """Verify KihanConfig serialization and deserialization via dictionaries."""
    custom_data = {
        "dataset": {
            "paths": ["/workspace/kihan"],
            "extensions": [".py", ".ts"],
            "ignore_patterns": ["**/dist/**"],
        },
        "tokenizer": {
            "type": "character",
            "vocab_path": "/workspace/kihan/vocab.json",
        },
        "logging": {
            "level": "DEBUG",
            "max_bytes": 1024,
            "backup_count": 2,
        },
        "training": {
            "batch_size": 64,
            "learning_rate": 0.01,
            "epochs": 10,
            "max_seq_len": 256,
        },
        "environment": {
            "platform": "android",
            "is_mobile": True,
        },
    }

    config = KihanConfig.from_dict(custom_data)
    assert config.dataset.paths == ["/workspace/kihan"]
    assert config.dataset.extensions == [".py", ".ts"]
    assert config.tokenizer.vocab_path == "/workspace/kihan/vocab.json"
    assert config.logging.level == "DEBUG"
    assert config.logging.max_bytes == 1024
    assert config.training.batch_size == 64
    assert config.environment.is_mobile is True

    # Validate back to dict
    serialized = config.to_dict()
    assert serialized["dataset"]["paths"] == ["/workspace/kihan"]
    assert serialized["tokenizer"]["type"] == "character"


def test_config_yaml_file_loading_saving(tmp_path: Path) -> None:
    """Verify that configuration saving and loading to/from YAML works perfectly."""
    config_file = tmp_path / "kihan_conf.yaml"
    config = KihanConfig()
    config.training.batch_size = 128
    config.save_to_yaml(config_file)

    assert config_file.is_file()

    loaded = KihanConfig.load_from_yaml(config_file)
    assert loaded.training.batch_size == 128


def test_config_validation_errors() -> None:
    """Verify that KihanConfig correctly detects and raises validation errors."""
    # 1. Invalid dataset path
    with pytest.raises(ConfigError, match="dataset.paths must be a list of strings"):
        KihanConfig.from_dict({"dataset": {"paths": "not_a_list"}})

    # 2. Unsupported tokenizer type
    with pytest.raises(ConfigError, match="Unsupported tokenizer type"):
        KihanConfig.from_dict({"tokenizer": {"type": "bpe"}})

    # 3. Missing special token
    with pytest.raises(ConfigError, match="Missing required special token"):
        KihanConfig.from_dict({"tokenizer": {"special_tokens": {"<PAD>": 0}}})

    # 4. Invalid log level
    with pytest.raises(ConfigError, match="Invalid log level"):
        KihanConfig.from_dict({"logging": {"level": "SUPER_WARNING"}})

    # 5. Invalid training epochs
    with pytest.raises(ConfigError, match="training.epochs must be a positive integer"):
        KihanConfig.from_dict({"training": {"epochs": -5}})
