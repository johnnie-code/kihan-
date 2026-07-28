"""Dataset Engine for Kihan.

Scans directories for code repositories, handles ignore rules, and generates
metadata/statistics for the discovered datasets.
"""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from utils.helpers import DatasetError, is_binary_file, read_text_safe


class DatasetEngine:
    """Scans and manages datasets from local directories."""

    # Supported language mapping
    LANGUAGE_MAPPING: ClassVar[dict[str, str]] = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".html": "html",
        ".htm": "html",
        ".css": "css",
        ".json": "json",
        ".md": "markdown",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".mq5": "mql5",
        ".mqh": "mql5",
    }

    def __init__(
        self,
        extensions: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
    ) -> None:
        """Initializes the DatasetEngine.

        Args:
            extensions: Optional list of file extensions to include (e.g., ['.py', '.js']).
                If None, uses all supported extensions.
            ignore_patterns: Optional list of glob patterns to ignore during scanning.
        """
        self.extensions = (
            [ext.lower() for ext in extensions]
            if extensions is not None
            else list(self.LANGUAGE_MAPPING.keys())
        )
        self.ignore_patterns = ignore_patterns or []

    def _is_ignored(self, path: Path, root: Path) -> bool:
        """Determines if a given path should be ignored.

        Prunes paths based on common ignore directories, binary detection,
        and ignore_patterns configurations.
        """
        # Relative path from root
        try:
            rel_path = path.relative_to(root)
        except ValueError:
            rel_path = path

        # Prune based on path segments (fast checks)
        for part in rel_path.parts:
            # Ignore hidden files/folders (starting with '.')
            if part.startswith("."):
                return True
            # Ignore standard virtual envs, build, and cache folders
            if part in (
                "venv",
                "env",
                ".venv",
                "build",
                "dist",
                "out",
                "__pycache__",
                ".pytest_cache",
                ".mypy_cache",
                "node_modules",
            ):
                return True

        # Check configured glob patterns
        for pattern in self.ignore_patterns:
            if path.match(pattern) or rel_path.match(pattern):
                return True

        # Check binary file extension patterns directly
        binary_extensions = {
            ".exe",
            ".dll",
            ".so",
            ".pyc",
            ".o",
            ".bin",
            ".tar",
            ".gz",
            ".zip",
        }
        if path.suffix.lower() in binary_extensions:
            return True

        return False

    def scan(self, directory: str | Path) -> dict[str, Any]:
        """Scans the specified directory recursively for supported code files.

        Applies ignore patterns, and parses files into dataset structure.

        Args:
            directory: Directory path to scan.

        Returns:
            A dictionary containing:
                - 'metadata': Information about the scan.
                - 'files': List of dicts representing matched files (path, content, etc.).
                - 'statistics': Computed statistics of the dataset.

        Raises:
            DatasetError: If the directory does not exist or is not a directory.
        """
        root_path = Path(directory).resolve()
        if not root_path.exists():
            msg = f"Scan target does not exist: {root_path}"
            raise DatasetError(msg)
        if not root_path.is_dir():
            msg = f"Scan target is not a directory: {root_path}"
            raise DatasetError(msg)

        scanned_files: list[dict[str, Any]] = []

        # Recursively walk directories, pruning ignored directories to optimize speed
        for root, dirs, files in os.walk(root_path):
            current_dir_path = Path(root)

            # Prune directories in-place so os.walk does not descend into them
            pruned_dirs: list[str] = []
            for d in dirs:
                dir_path = current_dir_path / d
                if not self._is_ignored(dir_path, root_path):
                    pruned_dirs.append(d)
            dirs[:] = pruned_dirs  # Mutates dirs to skip ignored directories

            for file_name in files:
                file_path = current_dir_path / file_name

                # Check ignore patterns and hidden files
                if self._is_ignored(file_path, root_path):
                    continue

                # Check extension filter
                ext = file_path.suffix.lower()
                if ext not in self.extensions:
                    continue

                # Perform binary detection via read-block analysis
                if is_binary_file(file_path):
                    continue

                # Safe load file text
                try:
                    content = read_text_safe(file_path)
                except DatasetError:
                    # Skip files that we fail to read (e.g. permission or decode errors)
                    continue

                # Gather basic metrics
                lines = content.splitlines()
                scanned_files.append(
                    {
                        "path": str(file_path.relative_to(root_path)),
                        "full_path": str(file_path),
                        "language": self.LANGUAGE_MAPPING.get(ext, "unknown"),
                        "extension": ext,
                        "size_bytes": file_path.stat().st_size,
                        "line_count": len(lines),
                        "char_count": len(content),
                        "content": content,
                    }
                )

        # Compute statistics
        stats = self._compute_statistics(scanned_files)

        # Package results
        return {
            "metadata": {
                "scan_time": datetime.now(UTC).isoformat(),
                "root_directory": str(root_path),
                "extensions_scanned": self.extensions,
                "ignore_patterns": self.ignore_patterns,
                "total_files_scanned": len(scanned_files),
            },
            "files": scanned_files,
            "statistics": stats,
        }

    def _compute_statistics(self, files: list[dict[str, Any]]) -> dict[str, Any]:
        """Computes comprehensive dataset metrics and statistics."""
        total_files = len(files)
        if total_files == 0:
            return {
                "total_files": 0,
                "total_size_bytes": 0,
                "total_lines": 0,
                "total_chars": 0,
                "average_file_size_bytes": 0.0,
                "language_distribution": {},
            }

        total_size = sum(f["size_bytes"] for f in files)
        total_lines = sum(f["line_count"] for f in files)
        total_chars = sum(f["char_count"] for f in files)

        # Language distribution
        lang_counts: dict[str, dict[str, Any]] = {}
        for f in files:
            lang = f["language"]
            if lang not in lang_counts:
                lang_counts[lang] = {
                    "count": 0,
                    "size_bytes": 0,
                    "lines": 0,
                    "chars": 0,
                }
            lang_counts[lang]["count"] += 1
            lang_counts[lang]["size_bytes"] += f["size_bytes"]
            lang_counts[lang]["lines"] += f["line_count"]
            lang_counts[lang]["chars"] += f["char_count"]

        # Calculate percentages
        lang_distribution: dict[str, dict[str, Any]] = {}
        for lang, metrics in lang_counts.items():
            lang_distribution[lang] = {
                "file_count": metrics["count"],
                "file_percentage": round((metrics["count"] / total_files) * 100, 2),
                "total_size_bytes": metrics["size_bytes"],
                "total_lines": metrics["lines"],
                "total_chars": metrics["chars"],
            }

        return {
            "total_files": total_files,
            "total_size_bytes": total_size,
            "total_lines": total_lines,
            "total_chars": total_chars,
            "average_file_size_bytes": round(total_size / total_files, 2),
            "language_distribution": lang_distribution,
        }
