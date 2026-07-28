"""Profiling utilities for Cortex models."""

import gc
import time

import torch

from cortex.model.model import CortexModel


def profile_forward_pass(
    model: CortexModel,
    batch_size: int = 1,
    seq_len: int = 256,
    num_warmups: int = 5,
    num_runs: int = 20,
) -> dict[str, float]:
    """Profiles the execution latency of a single model forward pass.

    Args:
        model: CortexModel instance to profile.
        batch_size: Batch size of input IDs.
        seq_len: Sequence length of input IDs.
        num_warmups: Number of warmup iterations to run first.
        num_runs: Number of timed runs.

    Returns:
        Dictionary containing mean latency, min latency, max latency (all in ms).
    """
    model.eval()
    input_ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

    # Clean up memory and warm up
    gc.collect()
    with torch.no_grad():
        for _ in range(num_warmups):
            _ = model(input_ids)

        latencies = []
        for _ in range(num_runs):
            start_time = time.perf_counter()
            _ = model(input_ids)
            elapsed = time.perf_counter() - start_time
            latencies.append(elapsed * 1000.0)  # convert to ms

    mean_ms = sum(latencies) / len(latencies)
    return {
        "mean_ms": mean_ms,
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "throughput_tokens_per_sec": (batch_size * seq_len) / (mean_ms / 1000.0),
    }
