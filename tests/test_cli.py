"""Unit tests for the Kihan OS Unified Command Line Interface (CLI)."""

import argparse
from unittest.mock import MagicMock, patch

import pytest

from tools import cli


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies display formatting of version command."""
    cli.show_version()
    captured = capsys.readouterr()
    assert "Kihan OS — Version 0.1.0" in captured.out


def test_cli_status(capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies display formatting of status command."""
    cli.show_status()
    captured = capsys.readouterr()
    assert "=== KIHAN OS SYSTEM STATUS ===" in captured.out


@patch("models.registry.registry.list_models")
def test_models_list(mock_list: MagicMock, capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies display formatting of models list command."""
    mock_list.return_value = {
        "dummy": {
            "name": "dummy",
            "license": "MIT",
            "context_length": 512,
            "memory_required_gb": 0.1,
            "metadata": {"description": "Dummy model"},
        }
    }
    cli.handle_models_list()
    captured = capsys.readouterr()
    assert "KIHAN REGISTERED FOUNDATION MODELS" in captured.out
    assert "dummy" in captured.out


@patch("models.registry.registry.get_model_info")
def test_models_info(mock_info: MagicMock, capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies display formatting of models info command."""
    mock_info.return_value = {
        "name": "dummy",
        "version": "1.0.0",
        "license": "MIT",
        "context_length": 512,
        "memory_required_gb": 0.1,
        "metadata": {"description": "Dummy model description."},
        "capabilities": ["text-generation", "coding"],
    }
    args = argparse.Namespace(model_id="dummy")
    cli.handle_models_info(args)
    captured = capsys.readouterr()
    assert "=== Model Info: dummy ===" in captured.out
    assert "Dummy model description." in captured.out
    assert "text-generation, coding" in captured.out
