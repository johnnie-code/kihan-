"""Vocabulary Analyzer for Kihan.

Provides a research tool to analyze character/token distributions, sequence lengths,
dataset entropy, Unicode coverage, and generates reports.
"""

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from tokenizer.tokenizer import CharacterTokenizer


class VocabularyAnalyzer:
    """Analyzes character and token distributions of a text corpus or scanned dataset."""

    def __init__(self, tokenizer: CharacterTokenizer) -> None:
        """Initializes the VocabularyAnalyzer.

        Args:
            tokenizer: The CharacterTokenizer instance containing the vocabulary to analyze.
        """
        self.tokenizer = tokenizer

    def analyze(
        self,
        texts: list[str],
        file_sizes: list[int] | None = None,
        languages: list[str] | None = None,
    ) -> dict[str, Any]:
        """Analyzes a collection of text strings and computes comprehensive statistics.

        Args:
            texts: A list of text strings representing the corpus.
            file_sizes: Optional list of sizes of the source files.
            languages: Optional list of languages associated with the texts.

        Returns:
            A dictionary containing all calculated metrics.
        """
        total_files = len(texts)
        total_chars = sum(len(t) for t in texts)
        total_bytes = sum(len(t.encode("utf-8")) for t in texts)

        # Average and max sequence/file lengths
        seq_lengths = [len(t) for t in texts]
        avg_seq_len = sum(seq_lengths) / total_files if total_files > 0 else 0.0
        max_seq_len = max(seq_lengths) if seq_lengths else 0

        # Character/Token Frequencies
        char_counter: Counter[str] = Counter()
        for text in texts:
            char_counter.update(text)

        unique_char_count = len(char_counter)

        # Token Distribution (IDs mapped to frequencies)
        token_distribution = {}
        for char, freq in char_counter.items():
            token_id = self.tokenizer.vocab.get_id(char)
            token_distribution[token_id] = freq

        # Sorted characters by frequency
        sorted_chars = char_counter.most_common()

        # Top 100 characters
        top_100 = [
            {"char": char, "id": self.tokenizer.vocab.get_id(char), "frequency": freq}
            for char, freq in sorted_chars[:100]
        ]

        # Rare characters (frequency < 5, or bottom 10%)
        rare_chars = [
            {"char": char, "id": self.tokenizer.vocab.get_id(char), "frequency": freq}
            for char, freq in sorted_chars
            if freq <= 2
        ]

        # Dataset Entropy Estimate
        entropy = 0.0
        if total_chars > 0:
            for _, freq in sorted_chars:
                prob = freq / total_chars
                if prob > 0:
                    entropy -= prob * math.log2(prob)

        # Unicode Coverage
        unicode_blocks: dict[str, int] = {}
        for char, freq in char_counter.items():
            block_name = self._get_unicode_block_name(char)
            unicode_blocks[block_name] = unicode_blocks.get(block_name, 0) + freq

        # Language distribution
        lang_dist: dict[str, int] = {}
        if languages:
            for lang in languages:
                lang_dist[lang] = lang_dist.get(lang, 0) + 1

        # File size distribution
        avg_file_size = 0.0
        if file_sizes:
            avg_file_size = sum(file_sizes) / len(file_sizes)
        else:
            avg_file_size = total_bytes / total_files if total_files > 0 else 0.0

        return {
            "dataset_size_chars": total_chars,
            "dataset_size_bytes": total_bytes,
            "total_files": total_files,
            "average_file_size_bytes": round(avg_file_size, 2),
            "average_sequence_length": round(avg_seq_len, 2),
            "maximum_sequence_length": max_seq_len,
            "unique_characters_count": unique_char_count,
            "shannon_entropy": round(entropy, 4),
            "language_distribution": lang_dist,
            "unicode_coverage": unicode_blocks,
            "top_100_characters": top_100,
            "rare_characters_count": len(rare_chars),
            "rare_characters_sample": rare_chars[
                :50
            ],  # sample first 50 rare characters
            "token_id_distribution": token_distribution,
        }

    def _get_unicode_block_name(self, char: str) -> str:
        """Determines the Unicode block name of a given character."""
        if not char:
            return "Unknown"
        cp = ord(char[0])
        # Define basic Unicode blocks
        if 0x0000 <= cp <= 0x007F:
            return "Basic Latin"
        if 0x0080 <= cp <= 0x00FF:
            return "Latin-1 Supplement"
        if 0x0100 <= cp <= 0x017F:
            return "Latin Extended-A"
        if 0x0400 <= cp <= 0x04FF:
            return "Cyrillic"
        if 0x3040 <= cp <= 0x309F:
            return "Hiragana"
        if 0x30A0 <= cp <= 0x30FF:
            return "Katakana"
        if 0x4E00 <= cp <= 0x9FFF:
            return "CJK Unified Ideographs"
        if 0x1F600 <= cp <= 0x1F64F:
            return "Emoticons (Emojis)"
        if 0x1F300 <= cp <= 0x1F5FF:
            return "Miscellaneous Symbols and Pictographs"

        # General fallbacks by range
        return f"U+{cp:04X} Range"

    def generate_console_summary(self, report: dict[str, Any]) -> str:
        """Formats the analysis report into a highly readable console string summary."""
        lines = [
            "=" * 60,
            "                   KIHAN VOCABULARY ANALYSIS SUMMARY",
            "=" * 60,
            f"Total Files Scanned:       {report['total_files']}",
            f"Dataset Size (Chars):      {report['dataset_size_chars']}",
            f"Dataset Size (Bytes):      {report['dataset_size_bytes']}",
            f"Average File Size (Bytes): {report['average_file_size_bytes']}",
            f"Unique Characters:         {report['unique_characters_count']}",
            f"Shannon Entropy (bits):    {report['shannon_entropy']}",
            f"Avg Sequence Length:       {report['average_sequence_length']}",
            f"Max Sequence Length:       {report['maximum_sequence_length']}",
            "-" * 60,
            "LANGUAGE DISTRIBUTION:",
        ]
        for lang, count in report["language_distribution"].items():
            lines.append(f"  - {lang}: {count} files")

        lines.append("-" * 60)
        lines.append("UNICODE COVERAGE (CHAR COUNTS):")
        for block, count in sorted(
            report["unicode_coverage"].items(), key=lambda x: x[1], reverse=True
        )[:5]:
            lines.append(f"  - {block}: {count} characters")

        lines.append("-" * 60)
        lines.append("TOP 15 CHARACTERS:")
        lines.append(f"  {'Char':<10} | {'ID':<6} | {'Frequency':<12}")
        lines.append("  " + "-" * 34)
        for entry in report["top_100_characters"][:15]:
            char_repr = repr(entry["char"])
            lines.append(
                f"  {char_repr:<10} | {entry['id']:<6} | {entry['frequency']:<12}"
            )

        lines.append("-" * 60)
        lines.append(
            f"Rare Characters Count (freq <= 2): {report['rare_characters_count']}"
        )
        lines.append("=" * 60)

        return "\n".join(lines)

    def save_json_report(self, report: dict[str, Any], filepath: str | Path) -> None:
        """Saves the complete analysis report to a JSON file.

        Args:
            report: The analysis report dictionary.
            filepath: Destination file path.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Convert token distribution keys to strings for JSON compatibility
        report_copy = dict(report)
        report_copy["token_id_distribution"] = {
            str(k): v for k, v in report["token_id_distribution"].items()
        }

        with path.open("w", encoding="utf-8") as f:
            json.dump(report_copy, f, ensure_ascii=False, indent=4)
