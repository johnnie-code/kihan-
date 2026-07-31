"""Android-specific hardware runtime optimizations for Kihan OS.

Manages CPU core affinity bindings, background thermal scaling, and aggressive memory-purges.
"""

import gc
import os
import sys
from typing import Any


class AndroidRuntimeOptimizer:
    """Optimizes local CPU/ARM topology thread loads and scales footprint under battery constraints."""

    def __init__(self, low_memory_mode: bool = True) -> None:
        self.low_memory_mode = low_memory_mode
        self._battery_conscious_active = False

    def bind_to_performance_cores(self) -> None:
        """Binds CPU executions to high-performance ARM big-cores, avoiding efficient background little-cores."""
        # Standard taskset or affinity controls under Termux environments
        try:
            # os.sched_setaffinity only available on specific Unix implementations (like Android/Linux)
            if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
                all_cores = list(os.sched_getaffinity(0))
                if len(all_cores) > 4:
                    # On standard octa-core ARM chips, performance cores occupy the upper bounds (e.g. 4-7)
                    perf_cores = all_cores[len(all_cores) // 2 :]
                    os.sched_setaffinity(0, set(perf_cores))
        except Exception:
            pass

    def enforce_aggressive_memory_purge(self) -> None:
        """Standard low-memory callback handler. Instantly flushes KV caching and triggers collection."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def enable_energy_saving_mode(self, threads_limit: int = 2) -> None:
        """Throttles maximum thread limits on battery constraints to reduce heating and thermal throttling."""
        self._battery_conscious_active = True
        try:
            import torch

            torch.set_num_threads(max(1, threads_limit))
        except ImportError:
            pass

    def get_hardware_status(self) -> dict[str, Any]:
        """Provides operational reports regarding optimization flags and CPU thread boundaries."""
        import contextlib

        import torch

        num_threads = 1
        with contextlib.suppress(Exception):
            num_threads = torch.get_num_threads()

        return {
            "platform": sys.platform,
            "low_memory_mode": self.low_memory_mode,
            "energy_saving_active": self._battery_conscious_active,
            "active_threads": num_threads,
        }
