"""Kihan Atlas — Project Intelligence & Knowledge Graph package.

This package converts raw source code repositories into structured knowledge
graphs, symbol indices, call graphs, and import dependencies for AI analysis.
"""

from atlas.ast_engine import PythonParser, ASTParser
from atlas.symbol_index import Symbol, SymbolIndex
from atlas.graphs import (
    ImportGraph,
    CallGraph,
    DependencyGraph,
    ProjectKnowledgeGraph,
    GraphNode,
)
from atlas.doc_index import DocumentationIndex
from atlas.summary_engine import ProjectSummaryEngine
from atlas.search import SearchEngine
from atlas.context_builder import ContextBuilder
from atlas.exporters import JSONExporter

__all__ = [
    "PythonParser",
    "ASTParser",
    "Symbol",
    "SymbolIndex",
    "ImportGraph",
    "CallGraph",
    "DependencyGraph",
    "ProjectKnowledgeGraph",
    "GraphNode",
    "DocumentationIndex",
    "ProjectSummaryEngine",
    "SearchEngine",
    "ContextBuilder",
    "JSONExporter",
]
