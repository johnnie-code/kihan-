"""Unit and integration tests for Kihan Atlas Project Intelligence."""

import json
from pathlib import Path

from atlas.ast_engine import PythonParser
from atlas.context_builder import ContextBuilder
from atlas.doc_index import DocumentationIndex
from atlas.exporters import JSONExporter
from atlas.graphs import (
    DependencyGraph,
    GraphNode,
    ImportGraph,
    ProjectKnowledgeGraph,
)
from atlas.summary_engine import ProjectSummaryEngine
from atlas.symbol_index import Symbol, SymbolIndex


def test_ast_parser_extracts_correct_components(tmp_path: Path) -> None:
    """Verify that PythonParser parses and extracts complete code structure."""
    code = (
        "import os\n"
        "from typing import Any\n\n"
        "MY_CONSTANT = 42\n"
        "my_var = 'hello'\n\n"
        "@my_decorator\n"
        "class MyTestClass:\n"
        '    """This is a test class."""\n'
        "    def method_one(self, arg1: int):\n"
        '        """Method docstring."""\n'
        "        return arg1\n\n"
        "def global_func():\n"
        "    # This is a sample comment\n"
        "    return 1\n"
    )

    filepath = tmp_path / "test_module.py"
    filepath.write_text(code, encoding="utf-8")

    parser = PythonParser()
    meta = parser.parse_file(filepath, include_comments=True)

    # 1. Imports
    assert len(meta["imports"]) == 2
    assert "os" in meta["imports"][0]["names"]
    assert "Any" in meta["imports"][1]["names"]

    # 2. Globals & Constants
    assert len(meta["globals"]) == 2
    assert meta["globals"][0]["name"] == "MY_CONSTANT"
    assert meta["globals"][0]["type"] == "constant"
    assert meta["globals"][1]["name"] == "my_var"
    assert meta["globals"][1]["type"] == "variable"

    # 3. Classes & Methods
    assert len(meta["classes"]) == 1
    cl = meta["classes"][0]
    assert cl["name"] == "MyTestClass"
    assert cl["docstring"] == "This is a test class."
    assert "my_decorator" in cl["decorators"]
    assert len(cl["methods"]) == 1
    assert cl["methods"][0]["name"] == "method_one"
    assert cl["methods"][0]["docstring"] == "Method docstring."

    # 4. Functions
    assert len(meta["functions"]) == 1
    assert meta["functions"][0]["name"] == "global_func"

    # 5. Comments
    assert len(meta["comments"]) >= 1
    assert "# This is a sample comment" in [c["text"] for c in meta["comments"]]


def test_symbol_index_operations() -> None:
    """Verify SymbolIndex registers, searches, and tracks symbol relationships."""
    index = SymbolIndex()

    class_sym = Symbol(
        name="UserManager",
        type="class",
        language="python",
        file_path="auth.py",
        line_no=10,
        col_offset=0,
        docstring="Manages users.",
    )
    class_id = index.add_symbol(class_sym)

    method_sym = Symbol(
        name="login",
        type="method",
        language="python",
        file_path="auth.py",
        line_no=15,
        col_offset=4,
        parent_id=class_id,
        docstring="Logins user.",
    )
    method_id = index.add_symbol(method_sym)

    # Verify lookups
    assert index.get_symbol(class_id) == class_sym
    assert method_id in class_sym.child_ids

    # Search symbols
    matches = index.search_symbols("login")
    assert len(matches) == 1
    assert matches[0].id == method_id

    # References
    index.add_reference(method_id, "main.py", 100)
    assert {"file": "main.py", "line": 100} in method_sym.references


def test_graph_and_dependency_operations() -> None:
    """Verify ImportGraph, CallGraph, and cycle/unused detection routines."""
    # ImportGraph
    ig = ImportGraph()
    ig.add_import("main.py", "auth.py")
    ig.add_import("auth.py", "db.py")

    assert "auth.py" in ig.get_imports("main.py")

    # DependencyGraph Cycle Detection
    dg = DependencyGraph(ig)
    assert len(dg.detect_circular_dependencies()) == 0

    # Add cycle
    ig.add_import("db.py", "main.py")
    cycles = dg.detect_circular_dependencies()
    assert len(cycles) > 0
    assert "main.py" in cycles[0]

    # Unused imports check
    filepath_to_symbols = {"main.py": ["auth_module", "unused_module"]}
    filepath_to_code = {
        "main.py": "import auth_module\nimport unused_module\nauth_module.login()\n"
    }
    unused = dg.find_unused_imports(filepath_to_symbols, filepath_to_code)
    assert "main.py" in unused
    assert "unused_module" in unused["main.py"]
    assert "auth_module" not in unused["main.py"]


def test_documentation_index_and_search(tmp_path: Path) -> None:
    """Verify markdown/docstring indexing and searching."""
    doc_file = tmp_path / "README.md"
    doc_file.write_text(
        "# Kihan OS\nThis is the core operating system framework.",
        encoding="utf-8",
    )

    index = DocumentationIndex()
    index.load_markdown_file(doc_file)

    # Search
    matches = index.search_docs("framework")
    assert len(matches) == 1
    assert matches[0].title == "Kihan OS"


def test_project_summary_engine(tmp_path: Path) -> None:
    """Verify statistics aggregation and JSON summary export."""
    # Write a dummy workspace
    (tmp_path / "main.py").write_text(
        "import auth\nif __name__ == '__main__':\n    print('Hello')\n",
        encoding="utf-8",
    )
    (tmp_path / "auth.py").write_text("def login(): pass\n", encoding="utf-8")

    symbol_index = SymbolIndex()
    symbol_index.add_symbol(Symbol("main", "function", "python", "main.py", 1, 0))
    symbol_index.add_symbol(Symbol("login", "function", "python", "auth.py", 1, 0))

    ig = ImportGraph()
    ig.add_import("main.py", "auth.py")

    engine = ProjectSummaryEngine(symbol_index, ig)
    summary = engine.generate_summary(tmp_path)

    assert summary["overview"]["total_files"] == 2
    assert "main.py" in summary["entry_points"]
    assert summary["dependency_summary"]["internal_dependencies_count"] == 1


def test_search_and_context_builder() -> None:
    """Verify multi-hop context retrieval and relevant file assembly."""
    symbol_index = SymbolIndex()
    auth_id = symbol_index.add_symbol(
        Symbol(
            "AuthManager",
            "class",
            "python",
            "auth.py",
            5,
            0,
            docstring="Handles user logins.",
        )
    )
    login_id = symbol_index.add_symbol(
        Symbol(
            "login",
            "method",
            "python",
            "auth.py",
            10,
            4,
            parent_id=auth_id,
            docstring="Executes user logins.",
        )
    )

    # Related test symbol
    symbol_index.add_symbol(
        Symbol("test_auth_login", "function", "python", "tests/test_auth.py", 1, 0)
    )

    kg = ProjectKnowledgeGraph()
    kg.add_node(GraphNode(id=auth_id, name="AuthManager", type="class"))
    kg.add_node(GraphNode(id=login_id, name="login", type="method"))
    kg.add_relationship(auth_id, login_id, "defines")

    cb = ContextBuilder(symbol_index, kg)
    context = cb.build_context("Fix login")

    assert "auth.py" in context["relevant_files"]
    assert "tests/test_auth.py" in context["associated_tests"]
    assert any(sym["name"] == "login" for sym in context["matched_symbols"])


def test_json_exporters(tmp_path: Path) -> None:
    """Verify indexing data can be cleanly serialized to JSON files."""
    symbol_index = SymbolIndex()
    symbol_index.add_symbol(Symbol("my_sym", "function", "python", "foo.py", 1, 0))

    kg = ProjectKnowledgeGraph()
    kg.add_node(GraphNode(id="foo.py", name="foo.py", type="file"))
    kg.add_node(GraphNode(id="bar.py", name="bar.py", type="file"))
    kg.add_relationship("foo.py", "bar.py", "imports")

    export_file = tmp_path / "combined_atlas.json"
    JSONExporter.export_combined_atlas(symbol_index, kg, export_file)

    assert export_file.is_file()
    with export_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert "symbols" in data
    assert "graph" in data
    assert len(data["graph"]["links"]) == 1
    assert data["graph"]["links"][0]["source"] == "foo.py"
