"""Symbol Index for Kihan Atlas.

Maintains a searchable registry of structural symbols (classes, methods, functions, etc.)
discovered across a codebase, with full reference and parent-child tracking.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Symbol:
    """Represents a code symbol (class, function, method, constant, variable)."""

    name: str
    type: str  # 'class', 'function', 'method', 'constant', 'variable', etc.
    language: str
    file_path: str
    line_no: int
    col_offset: int
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    visibility: str = "public"  # 'public', 'private', 'protected'
    parent_id: str | None = None
    child_ids: list[str] = field(default_factory=list)
    docstring: str | None = None
    references: list[dict[str, Any]] = field(
        default_factory=list
    )  # list of {"file": str, "line": int}
    extra: dict[str, Any] = field(default_factory=dict)


class SymbolIndex:
    """Searchable database of code symbols and their references."""

    def __init__(self) -> None:
        """Initializes an empty SymbolIndex."""
        self._symbols: dict[str, Symbol] = {}
        # Quick lookup mappings
        self._name_lookup: dict[str, list[str]] = {}
        self._file_lookup: dict[str, list[str]] = {}

    def add_symbol(self, symbol: Symbol) -> str:
        """Registers a symbol in the index.

        Automatically manages name/file indices and parent-child linkages.

        Args:
            symbol: The Symbol instance to add.

        Returns:
            The registered unique ID of the symbol.
        """
        self._symbols[symbol.id] = symbol

        # Map name lookup
        if symbol.name not in self._name_lookup:
            self._name_lookup[symbol.name] = []
        self._name_lookup[symbol.name].append(symbol.id)

        # Map file lookup
        if symbol.file_path not in self._file_lookup:
            self._file_lookup[symbol.file_path] = []
        self._file_lookup[symbol.file_path].append(symbol.id)

        # Link to parent if parent is present and exists
        if symbol.parent_id and symbol.parent_id in self._symbols:
            parent_sym = self._symbols[symbol.parent_id]
            if symbol.id not in parent_sym.child_ids:
                parent_sym.child_ids.append(symbol.id)

        return symbol.id

    def get_symbol(self, symbol_id: str) -> Symbol | None:
        """Retrieves a symbol by its unique ID."""
        return self._symbols.get(symbol_id)

    def get_symbol_by_name(self, name: str) -> list[Symbol]:
        """Retrieves symbols matching a exact name."""
        ids = self._name_lookup.get(name, [])
        return [self._symbols[sid] for sid in ids]

    def get_symbols_by_file(self, file_path: str) -> list[Symbol]:
        """Retrieves all symbols declared within a specific file."""
        ids = self._file_lookup.get(file_path, [])
        return [self._symbols[sid] for sid in ids]

    def add_reference(self, symbol_id: str, file_path: str, line_no: int) -> None:
        """Adds a reference usage entry to a registered symbol."""
        if symbol_id in self._symbols:
            ref = {"file": file_path, "line": line_no}
            if ref not in self._symbols[symbol_id].references:
                self._symbols[symbol_id].references.append(ref)

    def search_symbols(
        self, query: str, symbol_type: str | None = None
    ) -> list[Symbol]:
        """Searches symbols matching a substring pattern with optional type filtering."""
        query_lower = query.lower()
        results = []

        for sym in self._symbols.values():
            if symbol_type and sym.type != symbol_type:
                continue
            if query_lower in sym.name.lower() or (
                sym.docstring and query_lower in sym.docstring.lower()
            ):
                results.append(sym)

        return results

    def get_all_symbols(self) -> list[Symbol]:
        """Returns a list of all symbols in the index."""
        return list(self._symbols.values())

    def clear(self) -> None:
        """Clears all index records."""
        self._symbols.clear()
        self._name_lookup.clear()
        self._file_lookup.clear()
