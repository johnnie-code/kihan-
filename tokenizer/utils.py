"""Utility functions for Kihan's tokenizer package."""

import json
from pathlib import Path
from typing import Any


def load_json_file(filepath: str | Path) -> dict[str, Any]:
    """Helper utility to load and parse a JSON file with utf-8 encoding.

    Args:
        filepath: The path to the JSON file.

    Returns:
        The parsed JSON data.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid JSON or not a dictionary.
    """
    path = Path(filepath)
    if not path.is_file():
        msg = f"File not found at: {path}"
        raise FileNotFoundError(msg)

    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as err:
        msg = f"Failed to parse JSON file: {path}"
        raise ValueError(msg) from err

    if not isinstance(data, dict):
        msg = "JSON file must be a JSON object mapping."
        raise ValueError(msg)  # noqa: TRY004

    return data
