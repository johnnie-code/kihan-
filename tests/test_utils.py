"""Tests for utility functions in tokenizer.utils."""

from pathlib import Path

import pytest

from tokenizer.utils import load_json_file


def test_load_json_file_valid(tmp_path: Path) -> None:
    """Verify loading a valid JSON file."""
    filepath = tmp_path / "valid.json"
    filepath.write_text('{"a": 1, "b": 2}', encoding="utf-8")
    data = load_json_file(filepath)
    assert data == {"a": 1, "b": 2}


def test_load_json_file_nonexistent() -> None:
    """Verify loading a nonexistent JSON file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="File not found at"):
        load_json_file("nonexistent_file_1234.json")


def test_load_json_file_invalid(tmp_path: Path) -> None:
    """Verify loading an invalid JSON file raises ValueError."""
    filepath = tmp_path / "invalid.json"
    filepath.write_text("{ invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse JSON file"):
        load_json_file(filepath)


def test_load_json_file_not_dict(tmp_path: Path) -> None:
    """Verify loading a JSON file that is not a dict raises ValueError."""
    filepath = tmp_path / "list.json"
    filepath.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON file must be a JSON object mapping"):
        load_json_file(filepath)
