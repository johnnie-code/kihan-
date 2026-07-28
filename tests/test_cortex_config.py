"""Unit tests for Cortex configuration system."""

import tempfile
from pathlib import Path

import pytest

from cortex.config import CortexConfig
from cortex.exceptions import CortexConfigError


def test_default_config_valid() -> None:
    """Tests that default config is valid."""
    config = CortexConfig()
    config.validate()
    assert config.hidden_size == 384
    assert config.num_layers == 6
    assert config.num_heads == 6


def test_invalid_num_layers() -> None:
    """Tests that invalid num_layers raises config error."""
    with pytest.raises(CortexConfigError, match="num_layers"):
        CortexConfig(num_layers=0).validate()
    with pytest.raises(CortexConfigError, match="num_layers"):
        CortexConfig(num_layers=-1).validate()


def test_invalid_hidden_size_or_heads() -> None:
    """Tests that hidden_size divisibility by num_heads is checked."""
    with pytest.raises(CortexConfigError, match="divisible by num_heads"):
        CortexConfig(hidden_size=100, num_heads=3).validate()


def test_invalid_activations() -> None:
    """Tests that unsupported activation raises config error."""
    with pytest.raises(CortexConfigError, match="activation"):
        CortexConfig(activation="invalid_act").validate()


def test_invalid_dropout() -> None:
    """Tests that invalid dropout ranges are rejected."""
    with pytest.raises(CortexConfigError, match="dropout"):
        CortexConfig(dropout=-0.1).validate()
    with pytest.raises(CortexConfigError, match="dropout"):
        CortexConfig(dropout=1.1).validate()


def test_invalid_norms_or_positions() -> None:
    """Tests that unsupported norms or position encodings raise config error."""
    with pytest.raises(CortexConfigError, match="norm_type"):
        CortexConfig(norm_type="invalid_norm").validate()
    with pytest.raises(CortexConfigError, match="pos_type"):
        CortexConfig(pos_type="invalid_pos").validate()


def test_serialization_dict() -> None:
    """Tests that dictionary serialization and deserialization works."""
    config = CortexConfig(hidden_size=256, num_heads=4, activation="silu")
    config.validate()

    cfg_dict = config.to_dict()
    assert cfg_dict["hidden_size"] == 256
    assert cfg_dict["num_heads"] == 4
    assert cfg_dict["activation"] == "silu"

    new_config = CortexConfig.from_dict(cfg_dict)
    assert new_config.hidden_size == 256
    assert new_config.num_heads == 4
    assert new_config.activation == "silu"


def test_serialization_yaml() -> None:
    """Tests that YAML saving and loading works."""
    config = CortexConfig(hidden_size=128, num_heads=2, activation="silu")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "cortex_config.yaml"
        config.save_to_yaml(path)

        loaded = CortexConfig.load_from_yaml(path)
        assert loaded.hidden_size == 128
        assert loaded.num_heads == 2
        assert loaded.activation == "silu"
        loaded.validate()
