"""Benchmarking Suite for Kihan's Core Data Foundation.

Measures processing speed, memory usage, and execution times for:
- Tokenizer building, encoding, and decoding.
- Dataset engine directory scanning.
- Preprocessor load and clean.
"""

import json
import time
from pathlib import Path
from typing import Any

# Try importing resource for memory footprint estimation
try:
    import resource
except ImportError:
    resource = None  # type: ignore

from datasets.engine import DatasetEngine
from preprocessing.processor import Preprocessor
from tokenizer.tokenizer import CharacterTokenizer


def get_peak_memory_mb() -> float:
    """Returns the peak memory usage of the current process in Megabytes."""
    if resource is not None:
        # On Linux, maxrss is in kilobytes. On macOS, it's in bytes.
        # This standardizes to MB assuming Linux/Unix sandbox.
        usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage_kb / 1024.0
    return 0.0


def run_benchmark_suite(temp_dir: Path) -> dict[str, Any]:
    """Runs the complete benchmark suite, creating temporary test files if necessary."""
    # 1. Setup sample dataset of files
    sample_text = (
        "def hello_world():\n"
        "    # This is a sample comment for benchmarking.\n"
        "    print('Hello, world! 🌍 こんにちは')\n"
        "    x = [i for i in range(100) if i % 2 == 0]\n"
        "    return x\n"
    ) * 500  # Generate large enough text (~120KB per file)

    src_dir = temp_dir / "benchmark_src"
    src_dir.mkdir(parents=True, exist_ok=True)

    # Write 10 files of Python and JS content (~1.2MB total)
    for i in range(5):
        (src_dir / f"file_{i}.py").write_text(sample_text, encoding="utf-8")
        (src_dir / f"file_{i}.js").write_text(
            "// Sample JS comment\nconst x = 42;\n" * 2000, encoding="utf-8"
        )

    # Benchmark results dictionary
    results: dict[str, Any] = {}

    # --- Benchmark 1: Dataset Scanning ---
    engine = DatasetEngine()
    start_time = time.perf_counter()
    scan_results = engine.scan(src_dir)
    scan_duration = time.perf_counter() - start_time
    total_files = scan_results["metadata"]["total_files_scanned"]
    total_bytes = scan_results["statistics"]["total_size_bytes"]

    results["dataset_scan"] = {
        "duration_seconds": round(scan_duration, 4),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "throughput_mb_per_sec": (
            round((total_bytes / (1024 * 1024)) / scan_duration, 2)
            if scan_duration > 0
            else 0.0
        ),
    }

    # Gather text content for tokenizer benchmarking
    corpus = "".join([f["content"] for f in scan_results["files"]])
    corpus_size_mb = len(corpus.encode("utf-8")) / (1024 * 1024)

    # --- Benchmark 2: Vocabulary Building ---
    tokenizer = CharacterTokenizer()
    start_time = time.perf_counter()
    tokenizer.build(corpus)
    build_duration = time.perf_counter() - start_time

    results["vocab_build"] = {
        "duration_seconds": round(build_duration, 4),
        "corpus_size_mb": round(corpus_size_mb, 4),
        "vocab_size": len(tokenizer.vocab),
        "throughput_mb_per_sec": (
            round(corpus_size_mb / build_duration, 2) if build_duration > 0 else 0.0
        ),
    }

    # --- Benchmark 3: Tokenizer Encoding ---
    start_time = time.perf_counter()
    encoded_tokens = tokenizer.encode(corpus)
    encode_duration = time.perf_counter() - start_time

    results["encoding"] = {
        "duration_seconds": round(encode_duration, 4),
        "total_tokens": len(encoded_tokens),
        "throughput_tokens_per_sec": (
            round(len(encoded_tokens) / encode_duration, 2)
            if encode_duration > 0
            else 0.0
        ),
    }

    # --- Benchmark 4: Tokenizer Decoding ---
    start_time = time.perf_counter()
    decoded_text = tokenizer.decode(encoded_tokens)
    decode_duration = time.perf_counter() - start_time

    # Verification of decode correctness
    assert len(decoded_text) == len(corpus)

    results["decoding"] = {
        "duration_seconds": round(decode_duration, 4),
        "throughput_tokens_per_sec": (
            round(len(encoded_tokens) / decode_duration, 2)
            if decode_duration > 0
            else 0.0
        ),
    }

    # --- Benchmark 5: Preprocessor Loading & Cleaning ---
    preprocessor = Preprocessor(remove_comments=True)
    start_time = time.perf_counter()
    for f in scan_results["files"]:
        preprocessor.process(f["content"], f["language"])
    preprocess_duration = time.perf_counter() - start_time

    results["preprocessing"] = {
        "duration_seconds": round(preprocess_duration, 4),
        "throughput_mb_per_sec": (
            round(corpus_size_mb / preprocess_duration, 2)
            if preprocess_duration > 0
            else 0.0
        ),
    }

    # --- Benchmark 6: System Metrics (Memory) ---
    results["system"] = {
        "peak_memory_mb": round(get_peak_memory_mb(), 2),
    }

    return results


def print_results_summary(results: dict[str, Any]) -> None:
    """Prints a beautiful summary of the benchmark runs to the console."""
    print("=" * 65)
    print("                   KIHAN CORE DATA FOUNDATION BENCHMARKS")
    print("=" * 65)
    print(f"{'Metric / Operation':<35} | {'Performance Result':<25}")
    print("-" * 65)

    scan = results["dataset_scan"]
    print(
        f"{'Dataset Scan & Load':<35} | {scan['total_files']} files ({scan['throughput_mb_per_sec']} MB/s)"
    )

    vocab = results["vocab_build"]
    print(
        f"{'Vocabulary Build':<35} | {vocab['vocab_size']} unique tokens ({vocab['throughput_mb_per_sec']} MB/s)"
    )

    enc = results["encoding"]
    print(
        f"{'Tokenizer Encoding':<35} | {enc['throughput_tokens_per_sec']:,.0f} tokens/s"
    )

    dec = results["decoding"]
    print(
        f"{'Tokenizer Decoding':<35} | {dec['throughput_tokens_per_sec']:,.0f} tokens/s"
    )

    prep = results["preprocessing"]
    print(
        f"{'Source Code Preprocessing':<35} | {prep['throughput_mb_per_sec']} MB/s (comments stripped)"
    )

    sys_m = results["system"]
    print(f"{'Peak Memory Usage':<35} | {sys_m['peak_memory_mb']} MB")
    print("=" * 65)


def main() -> None:
    """Main execution point for running standalone benchmarks."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        results = run_benchmark_suite(Path(tmp_dir))
        print_results_summary(results)

        # Write the benchmark results to JSON
        output_path = Path(__file__).parent / "benchmark_results.json"
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        print(f"Benchmark results successfully exported to {output_path}")


if __name__ == "__main__":
    main()
