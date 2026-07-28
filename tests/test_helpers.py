"""Unit tests for Kihan's utility helpers."""

from pathlib import Path

import pytest

from utils.helpers import (
    ConfigError,
    DatasetError,
    is_binary_file,
    is_valid_path,
    load_json_safe,
    load_yaml_safe,
    read_text_safe,
    save_json_safe,
    save_yaml_safe,
    write_text_safe,
)


def test_safe_text_read_write(tmp_path: Path) -> None:
    """Verify that safe text reading and writing work correctly."""
    filepath = tmp_path / "subdir" / "test.txt"
    content = "Hello, Kihan! 🚀"

    write_text_safe(filepath, content)
    assert filepath.is_file()

    read_back = read_text_safe(filepath)
    assert read_back == content


def test_read_text_safe_errors() -> None:
    """Verify read_text_safe raises DatasetError on failure."""
    with pytest.raises(DatasetError, match="File not found"):
        read_text_safe("nonexistent_path_abc_123.txt")


def test_safe_json_load_save(tmp_path: Path) -> None:
    """Verify that safe JSON load and save functions work as expected."""
    filepath = tmp_path / "test.json"
    data = {"project": "Kihan", "version": 0.1, "features": ["tokenizer", "dataset"]}

    save_json_safe(filepath, data)
    assert filepath.is_file()

    loaded = load_json_safe(filepath)
    assert loaded == data


def test_load_json_safe_errors(tmp_path: Path) -> None:
    """Verify that load_json_safe raises DatasetError on malformed JSON."""
    filepath = tmp_path / "bad.json"
    filepath.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(DatasetError, match="Failed to parse JSON"):
        load_json_safe(filepath)


def test_safe_yaml_load_save(tmp_path: Path) -> None:
    """Verify that safe YAML load and save functions work as expected."""
    filepath = tmp_path / "test.yaml"
    data = {"dataset": {"paths": ["/data"], "extensions": [".py"]}}

    save_yaml_safe(filepath, data)
    assert filepath.is_file()

    loaded = load_yaml_safe(filepath)
    assert loaded == data


def test_load_yaml_safe_errors(tmp_path: Path) -> None:
    """Verify that load_yaml_safe raises ConfigError on malformed YAML or non-dict root."""
    filepath_bad = tmp_path / "bad.yaml"
    filepath_bad.write_text("dataset:\n  paths: [", encoding="utf-8")

    with pytest.raises(ConfigError, match="Failed to parse YAML"):
        load_yaml_safe(filepath_bad)

    filepath_list = tmp_path / "list.yaml"
    filepath_list.write_text("- item1\n- item2", encoding="utf-8")

    with pytest.raises(ConfigError, match="must be a dictionary"):
        load_yaml_safe(filepath_list)


def test_is_valid_path(tmp_path: Path) -> None:
    """Verify path validation checks."""
    assert is_valid_path(str(tmp_path))
    assert not is_valid_path("/nonexistent_directory/abc/xyz")


def test_is_binary_file(tmp_path: Path) -> None:
    """Verify binary detection behaves correctly on text vs binary."""
    # Write a clean text file
    txt_file = tmp_path / "clean.txt"
    txt_file.write_text(
        "Just standard characters and a few emojis 👾", encoding="utf-8"
    )
    assert not is_binary_file(txt_file)

    # Write a binary file (containing null bytes)
    bin_file = tmp_path / "binary.bin"
    with bin_file.open("wb") as f:
        f.write(b"Kihan\x00\x01\x02")
    assert is_binary_file(bin_file)

    # Nonexistent files are not binary
    assert not is_binary_file(tmp_path / "nonexistent.bin")
