"""AST Engine for Kihan Atlas.

Provides language-agnostic base parser and a concrete Python parser using
the standard `ast` and `tokenize` libraries to extract detailed structural metadata.
"""

import ast
import tokenize
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, NamedTuple


class ASTParser(ABC):
    """Abstract Base Class for language-specific AST Parsers."""

    @abstractmethod
    def parse_file(
        self, filepath: str | Path, include_comments: bool = True
    ) -> dict[str, Any]:
        """Parses a source file and extracts structured metadata.

        Args:
            filepath: Path to the source file.
            include_comments: Whether to extract comments from the file.

        Returns:
            A dictionary containing parsed structural metadata.
        """


class ParsedImport(NamedTuple):
    """Represents an imported module or symbol."""

    module: str
    names: list[str]
    line_no: int


class ParsedSymbolInfo(NamedTuple):
    """Represents temporary symbol info extracted from AST."""

    name: str
    type: str
    line_no: int
    col_offset: int
    docstring: str | None
    decorators: list[str]
    parent: str | None
    extra: dict[str, Any]


class PythonParser(ASTParser):
    """Converts a Python source file into rich structural metadata using standard AST."""

    def parse_file(
        self, filepath: str | Path, include_comments: bool = True
    ) -> dict[str, Any]:
        """Parses a Python file and returns structural components.

        Extracts classes, functions, global variables, constants, decorators,
        docstrings, and comments.
        """
        path = Path(filepath)
        code = path.read_text(encoding="utf-8")

        # Parse the code into an AST tree
        try:
            tree = ast.parse(code, filename=str(path))
        except SyntaxError as err:
            # Handle files with syntax errors gracefully
            return {
                "error": f"Syntax error during AST parsing: {err}",
                "classes": [],
                "functions": [],
                "imports": [],
                "globals": [],
                "comments": [],
            }

        classes: list[dict[str, Any]] = []
        functions: list[dict[str, Any]] = []
        imports: list[dict[str, Any]] = []
        globals_and_constants: list[dict[str, Any]] = []

        # Extract Comments using tokenize if requested
        comments: list[dict[str, Any]] = []
        if include_comments:
            comments = self._extract_comments(path)

        # Helper to get decorators as list of strings
        def get_decorators(
            node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
        ) -> list[str]:
            decorators = []
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name):
                    decorators.append(dec.id)
                elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name):
                    decorators.append(dec.func.id)
                elif isinstance(dec, ast.Attribute) and isinstance(dec.value, ast.Name):
                    decorators.append(f"{dec.value.id}.{dec.attr}")
            return decorators

        # Walk AST to find imports and global definitions
        for node in tree.body:
            # 1. Imports
            if isinstance(node, ast.Import):
                module_names = [alias.name for alias in node.names]
                imports.append(
                    {
                        "type": "import",
                        "module": "",
                        "names": module_names,
                        "line_no": node.lineno,
                    }
                )
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                imported_names = [alias.name for alias in node.names]
                imports.append(
                    {
                        "type": "import_from",
                        "module": module_name,
                        "names": imported_names,
                        "line_no": node.lineno,
                    }
                )

            # 2. Global variables and constants
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        name = target.id
                        is_constant = name.isupper()
                        globals_and_constants.append(
                            {
                                "name": name,
                                "type": "constant" if is_constant else "variable",
                                "line_no": node.lineno,
                                "col_offset": node.col_offset,
                                "value_repr": (
                                    ast.unparse(node.value)
                                    if hasattr(ast, "unparse")
                                    else ""
                                ),
                            }
                        )

        # Recurse for nested functions/classes
        class ASTVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.current_class: str | None = None

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                # Base classes
                bases = []
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        bases.append(base.id)
                    elif isinstance(base, ast.Attribute) and isinstance(
                        base.value, ast.Name
                    ):
                        bases.append(f"{base.value.id}.{base.attr}")

                class_info = {
                    "name": node.name,
                    "type": "class",
                    "line_no": node.lineno,
                    "col_offset": node.col_offset,
                    "docstring": ast.get_docstring(node),
                    "decorators": get_decorators(node),
                    "bases": bases,
                    "methods": [],
                    "parent": self.current_class,
                }

                # Set current class context for nested visits
                old_class = self.current_class
                self.current_class = node.name

                # Process class body to extract methods
                methods = []
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods.append(
                            {
                                "name": child.name,
                                "type": "method",
                                "line_no": child.lineno,
                                "col_offset": child.col_offset,
                                "docstring": ast.get_docstring(child),
                                "decorators": get_decorators(child),
                                "args": [arg.arg for arg in child.args.args],
                                "parent": node.name,
                            }
                        )

                class_info["methods"] = methods
                classes.append(class_info)

                self.generic_visit(node)
                self.current_class = old_class

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                # Exclude methods from functions list
                if self.current_class is None:
                    functions.append(
                        {
                            "name": node.name,
                            "type": "function",
                            "line_no": node.lineno,
                            "col_offset": node.col_offset,
                            "docstring": ast.get_docstring(node),
                            "decorators": get_decorators(node),
                            "args": [arg.arg for arg in node.args.args],
                            "parent": None,
                        }
                    )
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                if self.current_class is None:
                    functions.append(
                        {
                            "name": node.name,
                            "type": "function",
                            "line_no": node.lineno,
                            "col_offset": node.col_offset,
                            "docstring": ast.get_docstring(node),
                            "decorators": get_decorators(node),
                            "args": [arg.arg for arg in node.args.args],
                            "parent": None,
                        }
                    )
                self.generic_visit(node)

        visitor = ASTVisitor()
        visitor.visit(tree)

        return {
            "classes": classes,
            "functions": functions,
            "imports": imports,
            "globals": globals_and_constants,
            "comments": comments,
        }

    def _extract_comments(self, filepath: Path) -> list[dict[str, Any]]:
        """Uses tokenize module to safely extract comments and line locations."""
        comments: list[dict[str, Any]] = []
        try:
            with filepath.open("rb") as f:
                tokens = tokenize.tokenize(f.readline)
                for tok in tokens:
                    if tok.type == tokenize.COMMENT:
                        comment_text = tok.string.strip()
                        comments.append(
                            {
                                "text": comment_text,
                                "line_no": tok.start[0],
                                "col_offset": tok.start[1],
                            }
                        )
        except Exception:
            # Silently fallback if tokenization fails
            pass
        return comments
