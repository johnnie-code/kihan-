"""Kihan Atlas — Project Intelligence & Knowledge Graph package.

This package converts raw source code repositories into structured knowledge
graphs, symbol indices, call graphs, and import dependencies for AI analysis.
"""

from atlas.ast_engine import ASTParser, PythonParser
from atlas.context_builder import ContextBuilder
from atlas.doc_index import DocumentationIndex
from atlas.exporters import JSONExporter
from atlas.graphs import (
    CallGraph,
    DependencyGraph,
    GraphNode,
    ImportGraph,
    ProjectKnowledgeGraph,
)
from atlas.search import SearchEngine
from atlas.summary_engine import ProjectSummaryEngine
from atlas.symbol_index import Symbol, SymbolIndex

__all__ = [
    "ASTParser",
    "CallGraph",
    "ContextBuilder",
    "DependencyGraph",
    "DocumentationIndex",
    "GraphNode",
    "ImportGraph",
    "JSONExporter",
    "ProjectKnowledgeGraph",
    "ProjectSummaryEngine",
    "PythonParser",
    "SearchEngine",
    "Symbol",
    "SymbolIndex",
]
