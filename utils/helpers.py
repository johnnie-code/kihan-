"""Helper functions and exception hierarchy for Kihan."""

import json
from pathlib import Path
from typing import Any

import yaml

# --- Custom Exception Hierarchy ---


class KihanError(Exception):
    """Base exception for all Kihan-related errors."""


class ConfigError(KihanError):
    """Exception raised for configuration-related errors."""


class DatasetError(KihanError):
    """Exception raised for dataset loading and processing errors."""


class PreprocessingError(KihanError):
    """Exception raised for preprocessing errors."""


class TokenizerError(KihanError):
    """Exception raised for tokenizer and vocabulary errors."""


# --- File Helpers ---


def read_text_safe(filepath: str | Path, encoding: str = "utf-8") -> str:
    """Safely reads a text file and returns its content.

    Args:
        filepath: Path to the file.
        encoding: Text encoding to use. Defaults to "utf-8".

    Returns:
        The text content of the file.

    Raises:
        DatasetError: If file not found, permission denied, or decoding fails.
    """
    path = Path(filepath)
    try:
        return path.read_text(encoding=encoding)
    except FileNotFoundError as err:
        msg = f"File not found: {path}"
        raise DatasetError(msg) from err
    except PermissionError as err:
        msg = f"Permission denied: {path}"
        raise DatasetError(msg) from err
    except UnicodeDecodeError as err:
        msg = f"Unicode decoding failed for file: {path}"
        raise DatasetError(msg) from err
    except Exception as err:
        msg = f"Failed to read file {path}: {err}"
        raise DatasetError(msg) from err


def write_text_safe(
    filepath: str | Path, content: str, encoding: str = "utf-8"
) -> None:
    """Safely writes content to a text file.

    Args:
        filepath: Path to the file.
        content: String content to write.
        encoding: Text encoding to use. Defaults to "utf-8".

    Raises:
        DatasetError: If writing to the file fails.
    """
    path = Path(filepath)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding=encoding)
    except Exception as err:
        msg = f"Failed to write file {path}: {err}"
        raise DatasetError(msg) from err


# --- JSON Helpers ---


def load_json_safe(filepath: str | Path) -> Any:
    """Safely loads a JSON file.

    Args:
        filepath: Path to the JSON file.

    Returns:
        The parsed JSON data.

    Raises:
        DatasetError: If reading/parsing fails.
    """
    path = Path(filepath)
    content = read_text_safe(path)
    try:
        return json.loads(content)
    except json.JSONDecodeError as err:
        msg = f"Failed to parse JSON file {path}: {err}"
        raise DatasetError(msg) from err


def save_json_safe(filepath: str | Path, data: Any, indent: int = 4) -> None:
    """Safely saves data to a JSON file.

    Args:
        filepath: Path to the JSON file.
        data: Data to write.
        indent: Indentation spaces. Defaults to 4.

    Raises:
        DatasetError: If saving fails.
    """
    path = Path(filepath)
    try:
        content = json.dumps(data, ensure_ascii=False, indent=indent)
        write_text_safe(path, content)
    except Exception as err:
        msg = f"Failed to serialize JSON for {path}: {err}"
        raise DatasetError(msg) from err


# --- YAML Helpers ---


def load_yaml_safe(filepath: str | Path) -> dict[str, Any]:
    """Safely loads a YAML file.

    Args:
        filepath: Path to the YAML file.

    Returns:
        The parsed YAML document as a dictionary.

    Raises:
        ConfigError: If reading/parsing fails.
    """
    path = Path(filepath)
    try:
        content = read_text_safe(path)
        data = yaml.safe_load(content)
        if data is None:
            return {}
        if not isinstance(data, dict):
            msg = f"YAML root in {path} must be a dictionary, got {type(data).__name__}"
            raise ConfigError(msg)
        return data
    except DatasetError as err:
        raise ConfigError(str(err)) from err
    except yaml.YAMLError as err:
        msg = f"Failed to parse YAML file {path}: {err}"
        raise ConfigError(msg) from err


def save_yaml_safe(filepath: str | Path, data: dict[str, Any]) -> None:
    """Safely saves data to a YAML file.

    Args:
        filepath: Path to the YAML file.
        data: Dictionary data to write.

    Raises:
        ConfigError: If writing/serializing fails.
    """
    path = Path(filepath)
    try:
        content = yaml.safe_dump(data, default_flow_style=False, allow_unicode=True)
        write_text_safe(path, content)
    except Exception as err:
        msg = f"Failed to serialize YAML for {path}: {err}"
        raise ConfigError(msg) from err


# --- Path & Validation Utilities ---


def is_valid_path(path_str: str) -> bool:
    """Checks if a string is a valid, existing path (file or directory).

    Args:
        path_str: String representation of a path.

    Returns:
        True if the path exists, False otherwise.
    """
    try:
        return Path(path_str).exists()
    except Exception:
        return False


def is_binary_file(filepath: str | Path, blocksize: int = 1024) -> bool:
    """Checks if a file is a binary file.

    We read a small block of the file and check for null bytes or a high proportion
    of control/non-text characters.

    Args:
        filepath: Path to the file.
        blocksize: Number of bytes to read for checks. Defaults to 1024.

    Returns:
        True if the file is binary, False otherwise.
    """
    path = Path(filepath)
    if not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            chunk = f.read(blocksize)
            if b"\x00" in chunk:
                return True
            # Also check if it's text, if we can decode it with a few common codecs
            try:
                chunk.decode("utf-8")
                return False
            except UnicodeDecodeError:
                try:
                    chunk.decode("latin-1")
                    # Even latin-1 might succeed on raw bytes, so we check for
                    # control characters
                    control_chars = sum(
                        1 for byte in chunk if byte < 32 and byte not in (9, 10, 13)
                    )
                    if chunk and (control_chars / len(chunk)) > 0.3:
                        return True
                    return False
                except Exception:
                    return True
    except Exception:
        return True
