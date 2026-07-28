"""Preprocessing Pipeline for Kihan.

Provides text cleaning, normalization, safe loading, and configurable comment removal
for various source code and markup languages.
"""

import re
import unicodedata
from pathlib import Path

from utils.helpers import PreprocessingError, is_binary_file


class Preprocessor:
    """Preprocesses and cleans source code files for tokenization and model training."""

    def __init__(
        self,
        unicode_norm: str | None = "NFKC",
        line_ending_norm: bool = True,
        whitespace_norm: str | None = "strip_trailing",
        remove_comments: bool = False,
        max_file_size_bytes: int = 5 * 1024 * 1024,  # 5 MB default limit
    ) -> None:
        """Initializes the Preprocessor.

        Args:
            unicode_norm: Type of Unicode normalization (e.g., 'NFKC', 'NFC').
                Use None to skip.
            line_ending_norm: If True, normalizes all line endings to \\n.
            whitespace_norm: Strategy for whitespace normalization. Options:
                - 'strip_trailing': Strips trailing spaces from each line.
                - 'collapse': Collapses multiple consecutive spaces.
                - 'trim': Trims overall leading and trailing spaces.
                - None: Do nothing.
            remove_comments: If True, attempts to remove comments.
            max_file_size_bytes: Maximum size of file allowed.
        """
        self.unicode_norm = unicode_norm
        self.line_ending_norm = line_ending_norm
        self.whitespace_norm = whitespace_norm
        self.remove_comments = remove_comments
        self.max_file_size_bytes = max_file_size_bytes

    def load_safe(self, filepath: str | Path) -> str:
        """Safely loads text from a file with size filtering.

        Args:
            filepath: Path to the file.

        Returns:
            The raw string content.

        Raises:
            PreprocessingError: If file is too large, empty, or fails decode.
        """
        path = Path(filepath)

        # 1. Path existence and type validation
        if not path.is_file():
            msg = f"Path is not a valid file: {path}"
            raise PreprocessingError(msg)

        # 2. Size checking
        try:
            file_size = path.stat().st_size
        except Exception as err:
            msg = f"Failed to get file stats for {path}: {err}"
            raise PreprocessingError(msg) from err

        if file_size > self.max_file_size_bytes:
            msg = (
                f"File {path} exceeds maximum allowed size "
                f"of {self.max_file_size_bytes} bytes."
            )
            raise PreprocessingError(msg)
        if file_size == 0:
            msg = f"File {path} is empty."
            raise PreprocessingError(msg)

        # 3. Binary file checking
        if is_binary_file(path):
            msg = f"File {path} appears to be binary."
            raise PreprocessingError(msg)

        # 4. Safe Encoding Detection & Decoding
        encodings = ["utf-8", "latin-1", "utf-16", "cp1252"]
        content = None
        for enc in encodings:
            try:
                with path.open("r", encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if content is None:
            msg = f"Failed to decode file {path} with common encodings."
            raise PreprocessingError(msg)

        if not content.strip():
            msg = f"File {path} is empty or contains only whitespace."
            raise PreprocessingError(msg)

        return content

    def remove_source_comments(self, text: str, language: str) -> str:
        """Removes single-line and multi-line comments based on language syntax."""
        lang = language.lower()

        if lang in ("python", "yaml", "yml"):
            # Remove full-line comments starting with #
            text = re.sub(r"^[ \t]*#.*(?:\n|$)", "", text, flags=re.MULTILINE)
            # Remove inline comments (simple regex, avoiding URL/string heuristics)
            text = re.sub(r"[ \t]+#(?![^\"']*['\"]).*$", "", text, flags=re.MULTILINE)

        elif lang in ("javascript", "typescript", "css", "json", "mql5"):
            # CSS/JS multi-line comments
            text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
            if lang != "css":
                # JS/TS/JSON/MQL5 single-line comments
                text = re.sub(r"^[ \t]*//.*(?:\n|$)", "", text, flags=re.MULTILINE)
                text = re.sub(
                    r"[ \t]+//(?![^\"']*['\"]).*$", "", text, flags=re.MULTILINE
                )

        elif lang == "html":
            # HTML comments
            text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

        return text

    def process(self, text: str, language: str = "unknown") -> str:
        """Preprocesses the input text based on configurated pipelines.

        Args:
            text: The text string to clean.
            language: The programming language of the text.

        Returns:
            The processed and cleaned string.
        """
        if not text:
            return ""

        # 1. Unicode normalization
        if self.unicode_norm:
            text = unicodedata.normalize(self.unicode_norm, text)  # type: ignore[arg-type]

        # 2. Line ending normalization
        if self.line_ending_norm:
            text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Comment removal (if configured)
        if self.remove_comments:
            text = self.remove_source_comments(text, language)

        # 4. Whitespace normalization
        if self.whitespace_norm == "strip_trailing":
            # Strip trailing space/tabs from each line but keep line structures
            text = "\n".join(line.rstrip() for line in text.split("\n"))
        elif self.whitespace_norm == "collapse":
            # Collapse multiple spaces to single, preserving newlines
            text = re.sub(r"[ \t]+", " ", text)
        elif self.whitespace_norm == "trim":
            # Trim overall start and end
            text = text.strip()

        return text

    def process_file(self, filepath: str | Path, language: str = "unknown") -> str:
        """Loads and preprocesses a file's content in a single operation.

        Args:
            filepath: Path to the target file.
            language: Optional language string. If 'unknown', will attempt to infer
                the language based on file extension.

        Returns:
            The processed text string.

        Raises:
            PreprocessingError: If loading, reading, or processing fails.
        """
        path = Path(filepath)
        if language == "unknown":
            # Simple extension-based inference
            from datasets.engine import DatasetEngine

            language = DatasetEngine.LANGUAGE_MAPPING.get(
                path.suffix.lower(), "unknown"
            )

        content = self.load_safe(path)
        return self.process(content, language)
