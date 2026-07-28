"""Graph Structures for Kihan Atlas.

Implements the Import Graph, Call Graph, Dependency Graph, and unified
Project Knowledge Graph with dependency-checking algorithms.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphNode:
    """Represents a unified node in a knowledge graph."""

    id: str
    name: str
    type: str  # 'folder', 'file', 'class', 'function', 'method', 'package'
    properties: dict[str, Any] = field(default_factory=dict)


class ImportGraph:
    """Directed graph representing import relationships between files."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        # adjacency list mapping: file_path -> set of imported file_paths
        self.edges: dict[str, set[str]] = {}

    def add_file(self, file_path: str) -> None:
        """Adds a file node to the graph if not already present."""
        if file_path not in self.nodes:
            self.nodes[file_path] = GraphNode(id=file_path, name=file_path, type="file")
            self.edges[file_path] = set()

    def add_import(self, from_file: str, to_file: str) -> None:
        """Adds a directed import edge: from_file imports to_file."""
        self.add_file(from_file)
        self.add_file(to_file)
        self.edges[from_file].add(to_file)

    def get_imports(self, file_path: str) -> list[str]:
        """Returns the list of files imported by the specified file."""
        return list(self.edges.get(file_path, set()))


class CallGraph:
    """Directed graph representing invocation relationships between functions/methods."""

    def __init__(self) -> None:
        # map of symbol_id -> GraphNode
        self.nodes: dict[str, GraphNode] = {}
        # symbol_id -> set of called symbol_ids/names
        self.edges: dict[str, set[str]] = {}

    def add_function(
        self, symbol_id: str, name: str, node_type: str = "function"
    ) -> None:
        """Adds a function or method node to the call graph."""
        if symbol_id not in self.nodes:
            self.nodes[symbol_id] = GraphNode(id=symbol_id, name=name, type=node_type)
            self.edges[symbol_id] = set()

    def add_call(self, caller_id: str, callee: str) -> None:
        """Adds an edge representing caller_id calling callee (name or ID)."""
        if caller_id in self.edges:
            self.edges[caller_id].add(callee)

    def get_calls(self, caller_id: str) -> list[str]:
        """Returns list of symbols/functions called by caller_id."""
        return list(self.edges.get(caller_id, set()))


class DependencyGraph:
    """Detects internal/external packages, circular imports, and unused modules."""

    def __init__(self, import_graph: ImportGraph) -> None:
        self.import_graph = import_graph

    def detect_circular_dependencies(self) -> list[list[str]]:
        """Detects circular import cycles using a Depth-First Search cycle detection algorithm.

        Returns:
            A list of lists, where each list is a circular import cycle.
        """
        cycles: list[list[str]] = []
        visited: dict[str, int] = {}  # 0 = unvisited, 1 = visiting, 2 = fully visited

        for node in self.import_graph.nodes:
            visited[node] = 0

        def dfs(curr: str, path: list[str]) -> None:
            visited[curr] = 1  # visiting
            path.append(curr)

            for neighbor in self.import_graph.edges.get(curr, set()):
                if visited.get(neighbor, 0) == 1:
                    # Cycle detected! Extract the cycle path
                    cycle_start = path.index(neighbor)
                    cycle_path = [*path[cycle_start:], neighbor]
                    if cycle_path not in cycles:
                        cycles.append(cycle_path)
                elif visited.get(neighbor, 0) == 0:
                    dfs(neighbor, list(path))

            visited[curr] = 2  # fully visited

        for node in self.import_graph.nodes:
            if visited[node] == 0:
                dfs(node, [])

        return cycles

    def find_unused_imports(
        self,
        filepath_to_symbols: dict[str, list[str]],
        filepath_to_code: dict[str, str],
    ) -> dict[str, list[str]]:
        """Detects declared imports that are never referenced in the source file.

        Args:
            filepath_to_symbols: Dict mapping files to their imported names/symbols.
            filepath_to_code: Dict mapping files to their raw source code.

        Returns:
            A dictionary mapping file paths to lists of unused imported names.
        """
        unused: dict[str, list[str]] = {}

        for file_path, imported_names in filepath_to_symbols.items():
            code = filepath_to_code.get(file_path, "")
            if not code:
                continue

            file_unused = []
            for name in imported_names:
                # Simple reference check: if the name is not found as a separate token,
                # it is unused. (Avoid matching substrings using boundaries)
                import re

                pattern = rf"\b{re.escape(name)}\b"
                # Exclude the import line itself when checking
                lines = code.splitlines()
                matching_lines_count = 0
                for line in lines:
                    # Ignore lines that start with import or carry import
                    if "import " in line and name in line:
                        continue
                    if re.search(pattern, line):
                        matching_lines_count += 1

                if matching_lines_count == 0:
                    file_unused.append(name)

            if file_unused:
                unused[file_path] = file_unused

        return unused


class ProjectKnowledgeGraph:
    """Unified representational graph carrying classes, files, calls, and inheritances."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        # Multi-relationship adjacency dict: node_id -> relationship_type -> set of destination node_ids
        self.edges: dict[str, dict[str, set[str]]] = {}

    def add_node(self, node: GraphNode) -> None:
        """Registers a node in the Project Knowledge Graph."""
        if node.id not in self.nodes:
            self.nodes[node.id] = node
            self.edges[node.id] = {}

    def add_relationship(self, from_id: str, to_id: str, rel_type: str) -> None:
        """Registers a typed directed relationship between two nodes.

        Supported relationship types:
        - 'imports' (file -> file)
        - 'calls' (function -> function)
        - 'inherits' (class -> class)
        - 'contains' (folder -> file, file -> class, class -> method)
        - 'defines' (file -> function)
        """
        if from_id not in self.nodes:
            # Auto-create file nodes if they represent paths
            self.add_node(GraphNode(id=from_id, name=from_id, type="file"))
        if to_id not in self.nodes:
            self.add_node(GraphNode(id=to_id, name=to_id, type="file"))

        if rel_type not in self.edges[from_id]:
            self.edges[from_id][rel_type] = set()

        self.edges[from_id][rel_type].add(to_id)

    def get_related_nodes(self, node_id: str, rel_type: str) -> list[str]:
        """Returns the list of node IDs related to the given node ID by a specific relationship."""
        if node_id in self.edges and rel_type in self.edges[node_id]:
            return list(self.edges[node_id][rel_type])
        return []

    def get_incoming_relationships(self, node_id: str, rel_type: str) -> list[str]:
        """Finds incoming edges of a specific type (e.g. who calls this function)."""
        incoming = []
        for src_id, rels in self.edges.items():
            if rel_type in rels and node_id in rels[rel_type]:
                incoming.append(src_id)
        return incoming
