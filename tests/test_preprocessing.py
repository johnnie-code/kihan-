"""Unit tests for Kihan's Preprocessing Pipeline."""

from pathlib import Path

import pytest

from preprocessing.processor import Preprocessor
from utils.helpers import PreprocessingError


def test_unicode_normalization() -> None:
    """Verify that Unicode normalization works correctly (e.g. mapping NFKC)."""
    # Character 'e' with acute accent in combined form vs separate form
    combined = "\u00e9"
    separated = "e\u0301"

    preprocessor = Preprocessor(unicode_norm="NFKC")
    normalized_comb = preprocessor.process(combined)
    normalized_sep = preprocessor.process(separated)

    assert normalized_comb == normalized_sep


def test_line_ending_normalization() -> None:
    """Verify line ending normalization mapping \r\n and \r to \n."""
    text = "line1\r\nline2\rline3\n"
    preprocessor = Preprocessor(line_ending_norm=True)
    processed = preprocessor.process(text)
    assert processed == "line1\nline2\nline3\n"


def test_whitespace_normalization() -> None:
    """Verify whitespace stripping and collapsing."""
    text = "  line1  \n  line2\t  "

    # Strategy 1: strip_trailing (default)
    p1 = Preprocessor(whitespace_norm="strip_trailing")
    assert p1.process(text) == "  line1\n  line2"

    # Strategy 2: collapse
    p2 = Preprocessor(whitespace_norm="collapse")
    assert p2.process("multiple     spaces") == "multiple spaces"

    # Strategy 3: trim
    p3 = Preprocessor(whitespace_norm="trim")
    assert p3.process("  trimmed  ") == "trimmed"


def test_source_comment_removal() -> None:
    """Verify source comment stripping for Python, JS/TS, CSS, and HTML."""
    p = Preprocessor(remove_comments=True)

    # Python/YAML
    py_text = "x = 42  # inline comment\n# whole line comment\ny = 100"
    assert "inline comment" not in p.process(py_text, "python")
    assert "whole line" not in p.process(py_text, "python")

    # JS/TS/JSON
    js_text = "const x = 42; // single inline\n/* multi-line\ncomment */\nlet y = 10;"
    processed_js = p.process(js_text, "javascript")
    assert "single inline" not in processed_js
    assert "multi-line" not in processed_js

    # HTML
    html_text = "<div><!-- comment --><span>hello</span></div>"
    assert "comment" not in p.process(html_text, "html")


def test_load_safe_checks(tmp_path: Path) -> None:
    """Verify load_safe enforces size constraints, binary checks, empty checks."""
    p_size = Preprocessor(max_file_size_bytes=100)

    # 1. File too large
    large_file = tmp_path / "large.txt"
    large_file.write_text("A" * 150, encoding="utf-8")
    with pytest.raises(PreprocessingError, match="exceeds maximum allowed size"):
        p_size.load_safe(large_file)

    # 2. File empty
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(PreprocessingError, match="is empty"):
        p_size.load_safe(empty_file)

    # 3. File binary
    binary_file = tmp_path / "bin.o"
    with binary_file.open("wb") as f:
        f.write(b"\x00\x01\x02\x03")
    with pytest.raises(PreprocessingError, match="appears to be binary"):
        p_size.load_safe(binary_file)


def test_preprocess_file_pipeline(tmp_path: Path) -> None:
    """Verify high-level process_file cleans and processes files properly."""
    filepath = tmp_path / "sample.py"
    filepath.write_text("x = 42  # comment\n", encoding="utf-8")

    p = Preprocessor(remove_comments=True, whitespace_norm="strip_trailing")
    processed = p.process_file(filepath, "python")
    assert processed.strip() == "x = 42"
