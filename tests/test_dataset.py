"""Unit tests for Kihan's dataset engine."""

from pathlib import Path

import pytest

from datasets.engine import DatasetEngine
from utils.helpers import DatasetError


def test_dataset_engine_scans_correctly(tmp_path: Path) -> None:
    """Verify that DatasetEngine recursively scans and matches valid files."""
    # Create sample folder hierarchy
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')", encoding="utf-8")
    (tmp_path / "src" / "index.js").write_text("console.log('hello')", encoding="utf-8")
    (tmp_path / "src" / "style.css").write_text(
        "body { color: red; }", encoding="utf-8"
    )

    # This file has unsupported extension, should be ignored
    (tmp_path / "src" / "image.png").write_text("not_a_real_image", encoding="utf-8")

    engine = DatasetEngine()
    results = engine.scan(tmp_path)

    assert results["metadata"]["total_files_scanned"] == 3

    # Check languages are mapped properly
    matched_files = {f["path"]: f for f in results["files"]}
    assert "src/main.py" in matched_files
    assert matched_files["src/main.py"]["language"] == "python"
    assert "src/index.js" in matched_files
    assert matched_files["src/index.js"]["language"] == "javascript"
    assert "src/style.css" in matched_files
    assert matched_files["src/style.css"]["language"] == "css"

    # Statistics check
    stats = results["statistics"]
    assert stats["total_files"] == 3
    assert stats["language_distribution"]["python"]["file_count"] == 1
    assert stats["language_distribution"]["javascript"]["file_count"] == 1


def test_dataset_engine_ignores_correctly(tmp_path: Path) -> None:
    """Verify that DatasetEngine correctly respects directories and patterns in ignore list."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('main')", encoding="utf-8")

    # 1. Virtual Environment folder - should be ignored
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / "lib.py").write_text("print('lib')", encoding="utf-8")

    # 2. Hidden file - should be ignored
    (tmp_path / "src" / ".secret.py").write_text("print('secret')", encoding="utf-8")

    # 3. Custom pattern ignore
    custom_dir = tmp_path / "tests_temp"
    custom_dir.mkdir()
    (custom_dir / "test_a.py").write_text("print('test')", encoding="utf-8")

    engine = DatasetEngine(ignore_patterns=["**/tests_temp/**"])
    results = engine.scan(tmp_path)

    # Should only find src/main.py
    assert results["metadata"]["total_files_scanned"] == 1
    assert results["files"][0]["path"] == "src/main.py"


def test_dataset_engine_empty_scans(tmp_path: Path) -> None:
    """Verify scanning an empty directory behaves gracefully."""
    engine = DatasetEngine()
    results = engine.scan(tmp_path)

    assert results["metadata"]["total_files_scanned"] == 0
    assert results["statistics"]["total_files"] == 0
    assert results["statistics"]["total_size_bytes"] == 0


def test_dataset_engine_invalid_target() -> None:
    """Verify scanning raises DatasetError on nonexistent/invalid targets."""
    engine = DatasetEngine()
    with pytest.raises(DatasetError, match="Scan target does not exist"):
        engine.scan("/nonexistent_path/123_abc_xyz")
