"""Benchmarking Suite for Kihan Atlas.

Measures AST parsing, symbol index lookup, knowledge graph construction,
search execution, and memory footprint of the Atlas Project Intelligence system.
"""

import time
from pathlib import Path
from typing import Any

# Try importing resource for memory footprint estimation
try:
    import resource
except ImportError:
    resource = None  # type: ignore

from atlas.ast_engine import PythonParser
from atlas.doc_index import DocumentationIndex
from atlas.graphs import ProjectKnowledgeGraph
from atlas.search import SearchEngine
from atlas.symbol_index import Symbol, SymbolIndex


def get_peak_memory_mb() -> float:
    """Returns the peak memory usage of the current process in Megabytes."""
    if resource is not None:
        usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage_kb / 1024.0
    return 0.0


def run_atlas_benchmarks(temp_dir: Path) -> dict[str, Any]:
    """Runs a complete benchmark suite for Kihan Atlas on synthesized python code files."""
    # Synthesize multiple python files (~20 classes and ~200 methods/functions total)
    src_dir = temp_dir / "atlas_bench_src"
    src_dir.mkdir(parents=True, exist_ok=True)

    for i in range(10):
        code_lines = [
            "import os\nimport sys\n",
            f"class BenchClass_{i}:\n",
            f'    """Docstring for BenchClass_{i}."""\n',
        ]
        for j in range(20):
            code_lines.append(f"    def bench_method_{j}(self):\n")
            code_lines.append(f'        """Method docstring {j}."""\n')
            code_lines.append(f"        x = {j}\n")
            code_lines.append("        return x\n\n")

        # Global functions
        code_lines.append(f"def global_func_{i}():\n")
        code_lines.append(f"    return BenchClass_{i}().bench_method_0()\n")

        (src_dir / f"file_{i}.py").write_text("".join(code_lines), encoding="utf-8")

    results: dict[str, Any] = {}

    # --- Benchmark 1: AST Parsing Speed ---
    parser = PythonParser()
    py_files = list(src_dir.glob("*.py"))

    start_time = time.perf_counter()
    parsed_files_metadata = {}
    for pf in py_files:
        parsed_files_metadata[pf.name] = parser.parse_file(pf)
    parse_duration = time.perf_counter() - start_time

    results["ast_parsing"] = {
        "duration_seconds": round(parse_duration, 4),
        "files_parsed": len(py_files),
        "throughput_files_per_sec": (
            round(len(py_files) / parse_duration, 2) if parse_duration > 0 else 0.0
        ),
    }

    # --- Benchmark 2: Symbol Index Registration ---
    symbol_index = SymbolIndex()
    start_time = time.perf_counter()
    registered_count = 0
    for filename, meta in parsed_files_metadata.items():
        # Register classes and methods
        for cl in meta["classes"]:
            class_sym = Symbol(
                name=cl["name"],
                type="class",
                language="python",
                file_path=filename,
                line_no=cl["line_no"],
                col_offset=cl["col_offset"],
                docstring=cl["docstring"],
            )
            symbol_index.add_symbol(class_sym)
            registered_count += 1

            for mt in cl["methods"]:
                method_sym = Symbol(
                    name=mt["name"],
                    type="method",
                    language="python",
                    file_path=filename,
                    line_no=mt["line_no"],
                    col_offset=mt["col_offset"],
                    parent_id=class_sym.id,
                    docstring=mt["docstring"],
                )
                symbol_index.add_symbol(method_sym)
                registered_count += 1

        for fn in meta["functions"]:
            func_sym = Symbol(
                name=fn["name"],
                type="function",
                language="python",
                file_path=filename,
                line_no=fn["line_no"],
                col_offset=fn["col_offset"],
                docstring=fn["docstring"],
            )
            symbol_index.add_symbol(func_sym)
            registered_count += 1

    index_duration = time.perf_counter() - start_time
    results["symbol_registration"] = {
        "duration_seconds": round(index_duration, 4),
        "total_symbols_indexed": registered_count,
        "throughput_symbols_per_sec": (
            round(registered_count / index_duration, 2) if index_duration > 0 else 0.0
        ),
    }

    # --- Benchmark 3: Knowledge Graph Construction ---
    kg = ProjectKnowledgeGraph()
    start_time = time.perf_counter()
    for sym in symbol_index.get_all_symbols():
        kg.add_relationship(sym.file_path, sym.id, "contains")
        if sym.parent_id:
            kg.add_relationship(sym.parent_id, sym.id, "defines")
    graph_duration = time.perf_counter() - start_time

    results["graph_construction"] = {
        "duration_seconds": round(graph_duration, 4),
        "total_edges_constructed": len(kg.nodes),
    }

    # --- Benchmark 4: Search Engine Execution ---
    search_engine = SearchEngine(symbol_index, DocumentationIndex(), kg)
    start_time = time.perf_counter()
    search_count = 1000
    for _ in range(search_count):
        # Do a query lookup
        _ = search_engine.search_symbols("bench_method")
    search_duration = time.perf_counter() - start_time

    results["search_engine"] = {
        "duration_seconds": round(search_duration, 4),
        "queries_executed": search_count,
        "average_query_latency_ms": (
            round((search_duration / search_count) * 1000, 4)
            if search_count > 0
            else 0.0
        ),
    }

    # --- Peak Process Memory ---
    results["system"] = {
        "peak_memory_mb": round(get_peak_memory_mb(), 2),
    }

    return results


def print_atlas_summary(results: dict[str, Any]) -> None:
    """Prints benchmark summaries to console."""
    print("=" * 65)
    print("                      KIHAN ATLAS INTEL BENCHMARKS")
    print("=" * 65)
    print(f"{'Operation / Metric':<35} | {'Performance Result':<25}")
    print("-" * 65)

    ast = results["ast_parsing"]
    print(
        f"{'Python AST File Parsing':<35} | {ast['throughput_files_per_sec']:.2f} files/s"
    )

    sym = results["symbol_registration"]
    print(
        f"{'Symbol Registration':<35} | {sym['throughput_symbols_per_sec']:.2f} symbols/s"
    )

    g_build = results["graph_construction"]
    print(f"{'KG Construct Duration':<35} | {g_build['duration_seconds']:.4f} seconds")

    se = results["search_engine"]
    print(
        f"{'Search Query Latency':<35} | {se['average_query_latency_ms']:.4f} ms/query"
    )

    sys_m = results["system"]
    print(f"{'Peak Process Memory':<35} | {sys_m['peak_memory_mb']} MB")
    print("=" * 65)


def main() -> None:
    """Main execution trigger."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        results = run_atlas_benchmarks(Path(tmp_dir))
        print_atlas_summary(results)


if __name__ == "__main__":
    main()
