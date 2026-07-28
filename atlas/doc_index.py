"""Documentation Index for Kihan Atlas.

Indexes files such as READMEs, docstrings, and markdown guides, linking them
to relevant code symbols for AI context loading and retrieval.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DocChunk:
    """Represents a documentation entry (e.g. from README, docstring, or comments)."""

    source_file: str
    content: str
    type: str  # 'readme', 'markdown', 'docstring', 'comment'
    associated_symbol_id: str | None = None
    title: str | None = None


class DocumentationIndex:
    """Manages and searches developer documentation, markdown files, and docstrings."""

    def __init__(self) -> None:
        """Initializes an empty DocumentationIndex."""
        self.chunks: list[DocChunk] = []
        # Mapping from symbol_id -> DocChunk
        self.symbol_docs: dict[str, list[DocChunk]] = {}

    def add_chunk(self, chunk: DocChunk) -> None:
        """Registers a documentation chunk in the index."""
        self.chunks.append(chunk)

        if chunk.associated_symbol_id:
            if chunk.associated_symbol_id not in self.symbol_docs:
                self.symbol_docs[chunk.associated_symbol_id] = []
            self.symbol_docs[chunk.associated_symbol_id].append(chunk)

    def load_markdown_file(self, filepath: str | Path) -> None:
        """Reads and indexes a markdown or README file.

        Args:
            filepath: Path to the markdown file.
        """
        path = Path(filepath)
        if not path.is_file():
            return

        content = path.read_text(encoding="utf-8")
        title = path.name
        # Look for the first H1 header in markdown to use as title
        for line in content.splitlines():
            if line.startswith("# "):
                title = line.replace("# ", "").strip()
                break

        doc_type = "readme" if "readme" in path.name.lower() else "markdown"
        chunk = DocChunk(
            source_file=str(filepath),
            content=content,
            type=doc_type,
            title=title,
        )
        self.add_chunk(chunk)

    def get_symbol_docs(self, symbol_id: str) -> list[DocChunk]:
        """Retrieves documentation associated with a registered code symbol."""
        return self.symbol_docs.get(symbol_id, [])

    def search_docs(self, query: str) -> list[DocChunk]:
        """Performs a text search across all indexed documentation chunks."""
        query_lower = query.lower()
        results = []

        for chunk in self.chunks:
            if query_lower in chunk.content.lower() or (
                chunk.title and query_lower in chunk.title.lower()
            ):
                results.append(chunk)

        return results

    def clear(self) -> None:
        """Clears all documentation chunks."""
        self.chunks.clear()
        self.symbol_docs.clear()
