"""Profiling and performance benchmarking utilities for Forge."""

import sys
import time
from typing import Any

import torch

if sys.platform != "win32":
    import resource
else:
    resource = None  # type: ignore[assignment]


def get_cpu_memory_mb() -> float:
    """Returns the maximum resident set size (memory usage) in MB."""
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            # On macOS, ru_maxrss is in bytes
            return usage / (1024.0 * 1024.0)
        # On Linux, ru_maxrss is in kilobytes
        return usage / 1024.0
    return 0.0


def get_gpu_memory_mb() -> float:
    """Returns currently allocated GPU memory in MB, or 0.0 if not available."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    return 0.0


def get_max_gpu_memory_mb() -> float:
    """Returns maximum allocated GPU memory in MB, or 0.0 if not available."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return 0.0


class Profiler:
    """Profiles and records training loop efficiency and hardware usage."""

    def __init__(self) -> None:
        self.step_durations: list[float] = []
        self.step_tokens: list[int] = []
        self.epoch_durations: list[float] = []

        self.start_time: float = 0.0
        self.step_start_time: float = 0.0
        self.epoch_start_time: float = 0.0

    def start_training(self) -> None:
        """Starts timing the overall training session."""
        self.start_time = time.perf_counter()

    def start_epoch(self) -> None:
        """Starts timing a single epoch."""
        self.epoch_start_time = time.perf_counter()

    def end_epoch(self) -> float:
        """Ends timing a single epoch and returns duration."""
        elapsed = time.perf_counter() - self.epoch_start_time
        self.epoch_durations.append(elapsed)
        return elapsed

    def start_step(self) -> None:
        """Starts timing a single step."""
        self.step_start_time = time.perf_counter()

    def end_step(self, num_tokens: int) -> float:
        """Ends timing a single step, logs the number of tokens processed, and returns duration."""
        elapsed = time.perf_counter() - self.step_start_time
        self.step_durations.append(elapsed)
        self.step_tokens.append(num_tokens)
        return elapsed

    def get_summary(self) -> dict[str, Any]:
        """Compiles and returns a dictionary summarizing hardware and throughput performance."""
        total_steps = len(self.step_durations)
        if total_steps == 0:
            return {
                "total_steps": 0,
                "avg_step_time_sec": 0.0,
                "throughput_tokens_per_sec": 0.0,
                "throughput_seqs_per_sec": 0.0,
                "max_gpu_mem_mb": get_max_gpu_memory_mb(),
                "cpu_mem_mb": get_cpu_memory_mb(),
            }

        avg_step_time = sum(self.step_durations) / total_steps
        total_tokens = sum(self.step_tokens)
        total_time = sum(self.step_durations)

        throughput_tokens_per_sec = total_tokens / max(1e-6, total_time)

        # Standard sequences/sec assuming batch size sequence lengths are uniform
        throughput_seqs_per_sec = total_steps / max(1e-6, total_time)

        return {
            "total_steps": total_steps,
            "avg_step_time_sec": round(avg_step_time, 4),
            "min_step_time_sec": round(min(self.step_durations), 4),
            "max_step_time_sec": round(max(self.step_durations), 4),
            "throughput_tokens_per_sec": round(throughput_tokens_per_sec, 2),
            "throughput_seqs_per_sec": round(throughput_seqs_per_sec, 2),
            "cpu_mem_mb": round(get_cpu_memory_mb(), 2),
            "max_gpu_mem_mb": round(get_max_gpu_memory_mb(), 2),
        }
