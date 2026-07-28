"""Integration tests for Kihan's Benchmark Suite."""

from pathlib import Path

from benchmarks.run_benchmarks import run_benchmark_suite


def test_benchmark_suite_executes_successfully(tmp_path: Path) -> None:
    """Verify that the benchmark runs and collects all metrics correctly."""
    results = run_benchmark_suite(tmp_path)

    # Verify all expected operational categories are present
    assert "dataset_scan" in results
    assert "vocab_build" in results
    assert "encoding" in results
    assert "decoding" in results
    assert "preprocessing" in results
    assert "system" in results

    # Check metrics are valid
    assert results["dataset_scan"]["total_files"] == 10
    assert results["vocab_build"]["vocab_size"] > 0
    assert results["encoding"]["total_tokens"] > 0
    assert results["system"]["peak_memory_mb"] >= 0.0
