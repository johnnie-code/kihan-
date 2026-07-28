"""Context Builder for Kihan Atlas.

Given a developer query, heuristic-based algorithms scan the symbol index,
documentation, dependency, and call graphs to assemble a structured context
optimized for subsequent LLM consumption.
"""

from typing import Any

from atlas.graphs import ProjectKnowledgeGraph
from atlas.symbol_index import Symbol, SymbolIndex


class ContextBuilder:
    """Intelligently gathers minimal, high-relevance structural context for developer tasks."""

    def __init__(
        self,
        symbol_index: SymbolIndex,
        knowledge_graph: ProjectKnowledgeGraph,
    ) -> None:
        """Initializes the ContextBuilder."""
        self.symbol_index = symbol_index
        self.knowledge_graph = knowledge_graph

    def build_context(self, query: str) -> dict[str, Any]:
        """Collects files, classes, documentation, and tests related to a developer query.

        Algorithm:
        1. Query-match symbol names and docstrings to find core starting symbols.
        2. Walk the knowledge graph from core symbols to pull related symbols (e.g., imports, calls, parent/child).
        3. Identify matching source files and associate relevant test files (heuristic search).
        4. Assemble all collected components into a structured context payload.

        Args:
            query: The developer query string (e.g., "Fix login.").

        Returns:
            A dictionary carrying:
                - 'relevant_files': set of file paths.
                - 'matched_symbols': list of Symbol dicts.
                - 'related_symbols': list of adjacent Symbol dicts.
                - 'associated_tests': list of test file paths.
                - 'dependency_closure': list of imported module names.
        """
        query_words = [w.lower().strip(".,?!") for w in query.split() if len(w) > 2]
        if not query_words:
            query_words = [query.lower()]

        matched_symbols: list[Symbol] = []
        # Find starting core symbols by word matches
        for word in query_words:
            matched_symbols.extend(self.symbol_index.search_symbols(word))

        # Deduplicate matched starting symbols
        seen_ids = set()
        unique_matches = []
        for sym in matched_symbols:
            if sym.id not in seen_ids:
                seen_ids.add(sym.id)
                unique_matches.append(sym)

        relevant_files: set[str] = set()
        related_symbols: list[Symbol] = []
        dependency_closure: set[str] = set()

        # Traverse relationships on the KnowledgeGraph for matches
        for sym in unique_matches:
            relevant_files.add(sym.file_path)

            # 1. Parents and Children
            if sym.parent_id:
                parent_sym = self.symbol_index.get_symbol(sym.parent_id)
                if parent_sym and parent_sym.id not in seen_ids:
                    related_symbols.append(parent_sym)
                    seen_ids.add(parent_sym.id)

            for cid in sym.child_ids:
                child_sym = self.symbol_index.get_symbol(cid)
                if child_sym and child_sym.id not in seen_ids:
                    related_symbols.append(child_sym)
                    seen_ids.add(child_sym.id)

            # 2. Transitive 'calls' relationships
            called_ids = self.knowledge_graph.get_related_nodes(sym.id, "calls")
            for rid in called_ids:
                called_sym = self.symbol_index.get_symbol(rid)
                if called_sym and called_sym.id not in seen_ids:
                    related_symbols.append(called_sym)
                    seen_ids.add(called_sym.id)

            # 3. Transitive 'imports' relationships
            imported_files = self.knowledge_graph.get_related_nodes(
                sym.file_path, "imports"
            )
            for imp_file in imported_files:
                relevant_files.add(imp_file)

        # Heuristic: Associate test files
        # Find files carrying the word 'test' and check if they map to our relevant_files
        associated_tests: set[str] = set()
        for sym in self.symbol_index.get_all_symbols():
            fp = sym.file_path
            if "test" in fp.lower() or "test" in sym.name.lower():
                # If a test file has imports or symbols overlapping with relevant_files, associate it
                is_related_test = False
                for rel_f in relevant_files:
                    stem = rel_f.split(".")[0]
                    if stem in fp or stem in sym.name:
                        is_related_test = True
                        break
                if is_related_test:
                    associated_tests.add(fp)

        # Serialize Symbols to dictionaries for safe, portable consumption
        def serialize_sym(s: Symbol) -> dict[str, Any]:
            return {
                "id": s.id,
                "name": s.name,
                "type": s.type,
                "file_path": s.file_path,
                "line_no": s.line_no,
                "visibility": s.visibility,
                "docstring": s.docstring,
            }

        return {
            "query": query,
            "relevant_files": list(relevant_files),
            "matched_symbols": [serialize_sym(s) for s in unique_matches],
            "related_symbols": [serialize_sym(s) for s in related_symbols],
            "associated_tests": list(associated_tests),
            "dependency_closure": list(dependency_closure),
        }
