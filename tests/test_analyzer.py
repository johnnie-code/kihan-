"""Unit tests for Kihan's vocabulary and dataset analyzer."""

import json
from pathlib import Path

from tokenizer.analyzer import VocabularyAnalyzer
from tokenizer.tokenizer import CharacterTokenizer


def test_analyzer_calculates_correct_metrics() -> None:
    """Verify that VocabularyAnalyzer computes precise stats and Shannon entropy."""
    # Build a simple vocabulary
    tokenizer = CharacterTokenizer()
    tokenizer.build("abcde")

    analyzer = VocabularyAnalyzer(tokenizer)

    # Let's test with a small known corpus: "abc", "bcd", "cde"
    texts = ["abc", "bcd", "cde"]
    report = analyzer.analyze(texts, languages=["python", "typescript", "python"])

    # Basic counts
    assert report["total_files"] == 3
    assert report["dataset_size_chars"] == 9

    # Characters in "abc", "bcd", "cde" are:
    # 'a':1, 'b':2, 'c':3, 'd':2, 'e':1
    assert report["unique_characters_count"] == 5

    # Check top characters
    top_chars = {
        entry["char"]: entry["frequency"] for entry in report["top_100_characters"]
    }
    assert top_chars["c"] == 3
    assert top_chars["b"] == 2
    assert top_chars["a"] == 1

    # Check Shannon entropy (non-zero positive value)
    assert report["shannon_entropy"] > 0.0

    # Check language counts
    assert report["language_distribution"]["python"] == 2
    assert report["language_distribution"]["typescript"] == 1


def test_analyzer_unicode_blocks() -> None:
    """Verify Unicode block mapping correctly segments characters."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("hello 🌍 こんにちは")

    analyzer = VocabularyAnalyzer(tokenizer)
    report = analyzer.analyze(["hello 🌍 こんにちは"])

    coverage = report["unicode_coverage"]
    assert "Basic Latin" in coverage
    assert "Hiragana" in coverage
    # Verify emoticon/pictograph range block exists
    has_symbols = any("Symbols" in k or "Emoticons" in k for k in coverage)
    assert has_symbols


def test_analyzer_reports_generation(tmp_path: Path) -> None:
    """Verify console output formatting and JSON report writing."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("hello")

    analyzer = VocabularyAnalyzer(tokenizer)
    report = analyzer.analyze(["hello", "world"])

    # Generate console summary
    summary = analyzer.generate_console_summary(report)
    assert "KIHAN VOCABULARY ANALYSIS SUMMARY" in summary
    assert "Total Files Scanned:       2" in summary

    # Save JSON report
    report_file = tmp_path / "vocab_report.json"
    analyzer.save_json_report(report, report_file)

    assert report_file.is_file()
    # Ensure it's valid JSON
    with report_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_files"] == 2
    # Ensure token keys were correctly serialized as strings in JSON
    assert "token_id_distribution" in data
    assert all(isinstance(k, str) for k in data["token_id_distribution"])
