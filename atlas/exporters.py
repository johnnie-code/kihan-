"""Exporters for Kihan Atlas.

Supports exporting Symbol Indexes, Knowledge Graphs, and combined structural
schemas to JSON and standard node-link graph database formats.
"""

import json
from pathlib import Path

from atlas.graphs import ProjectKnowledgeGraph
from atlas.symbol_index import SymbolIndex


class JSONExporter:
    """Serializes Atlas project indices and knowledge graphs to JSON."""

    @staticmethod
    def export_symbol_index(symbol_index: SymbolIndex, filepath: str | Path) -> None:
        """Serializes and exports the entire symbol index database to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        serialized_symbols = []
        for sym in symbol_index.get_all_symbols():
            serialized_symbols.append(
                {
                    "id": sym.id,
                    "name": sym.name,
                    "type": sym.type,
                    "language": sym.language,
                    "file_path": sym.file_path,
                    "line_no": sym.line_no,
                    "col_offset": sym.col_offset,
                    "visibility": sym.visibility,
                    "parent_id": sym.parent_id,
                    "child_ids": sym.child_ids,
                    "docstring": sym.docstring,
                    "references": sym.references,
                    "extra": sym.extra,
                }
            )

        with path.open("w", encoding="utf-8") as f:
            json.dump(serialized_symbols, f, ensure_ascii=False, indent=4)

    @staticmethod
    def export_knowledge_graph(kg: ProjectKnowledgeGraph, filepath: str | Path) -> None:
        """Serializes the Project Knowledge Graph to standard Node-Link JSON schema.

        Compatible with Neo4j, Cytoscape, and D3 graph visualization libraries.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        nodes = []
        for node in kg.nodes.values():
            nodes.append(
                {
                    "id": node.id,
                    "name": node.name,
                    "type": node.type,
                    "properties": node.properties,
                }
            )

        links = []
        for src_id, rels in kg.edges.items():
            for rel_type, dest_ids in rels.items():
                for dest_id in dest_ids:
                    links.append(
                        {
                            "source": src_id,
                            "target": dest_id,
                            "type": rel_type,
                        }
                    )

        graph_data = {
            "nodes": nodes,
            "links": links,
        }

        with path.open("w", encoding="utf-8") as f:
            json.dump(graph_data, f, ensure_ascii=False, indent=4)

    @classmethod
    def export_combined_atlas(
        cls,
        symbol_index: SymbolIndex,
        kg: ProjectKnowledgeGraph,
        filepath: str | Path,
    ) -> None:
        """Exports symbol mappings and unified knowledge graphs together."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Build symbol mapping
        symbols_serialized = {}
        for sym in symbol_index.get_all_symbols():
            symbols_serialized[sym.id] = {
                "name": sym.name,
                "type": sym.type,
                "file_path": sym.file_path,
                "line_no": sym.line_no,
            }

        # Build knowledge graph mapping
        nodes = [
            {"id": node.id, "name": node.name, "type": node.type}
            for node in kg.nodes.values()
        ]
        links = []
        for src, rels in kg.edges.items():
            for rel_type, dest_ids in rels.items():
                for dest_id in dest_ids:
                    links.append({"source": src, "target": dest_id, "type": rel_type})

        combined = {
            "symbols": symbols_serialized,
            "graph": {
                "nodes": nodes,
                "links": links,
            },
        }

        with path.open("w", encoding="utf-8") as f:
            json.dump(combined, f, ensure_ascii=False, indent=4)
