"""Repeatable benchmarks for comparing Cortex model scalability across shapes."""

from typing import Any

from cortex.config import CortexConfig
from cortex.model.model import CortexModel
from cortex.profiling.profiler import profile_forward_pass


def run_scaling_benchmark(
    config: CortexConfig | None = None,
    batch_sizes: list[int] | None = None,
    seq_lengths: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Runs a scaling benchmark across different batch sizes and sequence lengths.

    Args:
        config: Optional CortexConfig. If None, uses a default small footprint configuration.
        batch_sizes: List of batch sizes to benchmark. Defaults to [1, 2, 4].
        seq_lengths: List of sequence lengths to benchmark. Defaults to [64, 128, 256].

    Returns:
        List of dictionaries with performance metrics for each combination.
    """
    if config is None:
        config = CortexConfig(num_layers=4, hidden_size=128, num_heads=4)

    if batch_sizes is None:
        batch_sizes = [1, 2, 4]

    if seq_lengths is None:
        seq_lengths = [64, 128, 256]

    model = CortexModel(config)
    results = []

    for bs in batch_sizes:
        for sl in seq_lengths:
            stats = profile_forward_pass(
                model=model,
                batch_size=bs,
                seq_len=sl,
                num_warmups=3,
                num_runs=10,
            )
            results.append(
                {
                    "batch_size": bs,
                    "seq_len": sl,
                    "mean_latency_ms": round(stats["mean_ms"], 2),
                    "throughput_tokens_per_sec": round(
                        stats["throughput_tokens_per_sec"], 2
                    ),
                }
            )

    return results


def print_benchmark_report(results: list[dict[str, Any]]) -> None:
    """Prints a beautiful table summary of benchmark results."""
    print("=" * 70)
    print(
        f"{'BATCH':<10} | {'SEQ LEN':<10} | {'LATENCY (ms)':<15} | {'THROUGHPUT (tok/s)':<20}"
    )
    print("-" * 70)
    for r in results:
        print(
            f"{r['batch_size']:<10} | "
            f"{r['seq_len']:<10} | "
            f"{r['mean_latency_ms']:<15.2f} | "
            f"{r['throughput_tokens_per_sec']:<20.2f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    res = run_scaling_benchmark()
    print_benchmark_report(res)
