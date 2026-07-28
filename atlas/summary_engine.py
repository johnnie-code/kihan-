"""Project Summary Engine for Kihan Atlas.

Aggregates project-level metrics, architecture entry points, file sizes, import degrees,
and dependency summary, exporting machine-readable JSON reports.
"""

import json
from pathlib import Path
from typing import Any

from atlas.graphs import ImportGraph
from atlas.symbol_index import SymbolIndex


class ProjectSummaryEngine:
    """Computes project architecture overviews and exports JSON reports."""

    def __init__(self, symbol_index: SymbolIndex, import_graph: ImportGraph) -> None:
        """Initializes the summary engine with code symbol and import indexes."""
        self.symbol_index = symbol_index
        self.import_graph = import_graph

    def generate_summary(self, root_dir: str | Path) -> dict[str, Any]:
        """Computes comprehensive repository architecture and structural summaries.

        Args:
            root_dir: Root directory of the scanned repository.

        Returns:
            A dictionary summary of the project containing:
                - 'overview': overall file/size totals and language statistics.
                - 'folder_stats': lists of directories and file distribution.
                - 'largest_files': files sorted descending by size.
                - 'most_connected_files': files sorted by import degrees.
                - 'entry_points': files that represent project entry points.
                - 'dependency_summary': count of internal & external dependencies.
        """
        root_path = Path(root_dir)
        all_symbols = self.symbol_index.get_all_symbols()

        # Gather files and sizes
        files_data: dict[str, int] = {}
        languages: dict[str, int] = {}
        for sym in all_symbols:
            if sym.file_path not in files_data:
                full_path = root_path / sym.file_path
                size = (
                    full_path.stat().st_size if full_path.is_file() else 1000
                )  # fallback
                files_data[sym.file_path] = size

            languages[sym.language] = languages.get(sym.language, 0) + 1

        total_files = len(files_data)
        total_size = sum(files_data.values())

        # Folder stats
        folder_stats: dict[str, int] = {}
        for file_path in files_data:
            parent_dir = str(Path(file_path).parent)
            folder_stats[parent_dir] = folder_stats.get(parent_dir, 0) + 1

        # Largest files
        sorted_by_size = sorted(files_data.items(), key=lambda x: x[1], reverse=True)
        largest_files = [
            {"file": path, "size_bytes": size} for path, size in sorted_by_size[:10]
        ]

        # Most connected files (using ImportGraph degree)
        import_degrees: dict[str, int] = {}
        for file_path in self.import_graph.nodes:
            # degree = in-degree (who imports this) + out-degree (who this imports)
            out_degree = len(self.import_graph.edges.get(file_path, set()))
            in_degree = 0
            for dests in self.import_graph.edges.values():
                if file_path in dests:
                    in_degree += 1
            import_degrees[file_path] = in_degree + out_degree

        sorted_by_connections = sorted(
            import_degrees.items(), key=lambda x: x[1], reverse=True
        )
        most_connected = [
            {"file": path, "connection_count": deg}
            for path, deg in sorted_by_connections[:10]
        ]

        # Entry point detection
        entry_points = []
        for file_path in files_data:
            path = root_path / file_path
            if path.is_file():
                content = path.read_text(encoding="utf-8")
                # Heuristic: matches if __name__ == '__main__' or main() at file root
                if (
                    '__name__ == "__main__"' in content
                    or "__name__ == '__main__'" in content
                ) or (
                    path.name in ("main.py", "app.py", "index.js", "index.ts")
                    and file_path not in entry_points
                ):
                    entry_points.append(file_path)

        # Internal/External dependency counts
        internal_count = sum(len(dests) for dests in self.import_graph.edges.values())
        # We can extract all symbol list to count unique dependencies
        external_count = 0
        for sym in all_symbols:
            if sym.type in {"import", "import_from"}:
                # If the import module starts with a local folder or matches local files, it's internal.
                # Otherwise, it's external.
                module_name = sym.extra.get("module", sym.name)
                is_internal = any(
                    file_path.startswith(module_name)
                    or Path(file_path).stem == module_name
                    for file_path in files_data
                )
                if not is_internal:
                    external_count += 1

        return {
            "overview": {
                "total_files": total_files,
                "total_size_bytes": total_size,
                "languages_used": languages,
            },
            "folder_stats": folder_stats,
            "largest_files": largest_files,
            "most_connected_files": most_connected,
            "entry_points": entry_points,
            "dependency_summary": {
                "internal_dependencies_count": internal_count,
                "external_packages_count": external_count,
            },
        }

    def export_summary_json(
        self, summary: dict[str, Any], filepath: str | Path
    ) -> None:
        """Saves the computed project summary dictionary to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=4)
