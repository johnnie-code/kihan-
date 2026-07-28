"""Search Engine for Kihan Atlas.

Provides query APIs to search files, symbols, documentation, relationships,
and references across the registered repository.
"""

from typing import Any

from atlas.doc_index import DocChunk, DocumentationIndex
from atlas.graphs import ProjectKnowledgeGraph
from atlas.symbol_index import Symbol, SymbolIndex


class SearchEngine:
    """Fast search query APIs for repository structures and docs."""

    def __init__(
        self,
        symbol_index: SymbolIndex,
        doc_index: DocumentationIndex,
        knowledge_graph: ProjectKnowledgeGraph,
    ) -> None:
        """Initializes SearchEngine with symbol index, doc index, and knowledge graph."""
        self.symbol_index = symbol_index
        self.doc_index = doc_index
        self.knowledge_graph = knowledge_graph

    def search_symbols(
        self, query: str, symbol_type: str | None = None
    ) -> list[Symbol]:
        """Searches registered symbols matching a substring pattern with optional type filter."""
        return self.symbol_index.search_symbols(query, symbol_type)

    def search_files(self, query: str) -> list[str]:
        """Searches files registered in the symbol database matching a substring."""
        query_lower = query.lower()
        unique_files = set()
        for sym in self.symbol_index.get_all_symbols():
            if query_lower in sym.file_path.lower():
                unique_files.add(sym.file_path)
        return list(unique_files)

    def search_docs(self, query: str) -> list[DocChunk]:
        """Performs a substring search over indexed markdown documentation, readmes, and docstrings."""
        return self.doc_index.search_docs(query)

    def find_references(self, symbol_name: str) -> list[dict[str, Any]]:
        """Finds usage locations (references) matching a symbol name."""
        references = []
        matching_symbols = self.symbol_index.get_symbol_by_name(symbol_name)
        for sym in matching_symbols:
            references.extend(sym.references)
        return references

    def find_related_symbols(self, symbol_id: str, rel_type: str) -> list[Symbol]:
        """Returns registered symbols related to symbol_id by a specific relationship."""
        related_ids = self.knowledge_graph.get_related_nodes(symbol_id, rel_type)
        results = []
        for rid in related_ids:
            sym = self.symbol_index.get_symbol(rid)
            if sym:
                results.append(sym)
        return results
