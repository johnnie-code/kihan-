"""Memory-aware runtime environment and resource manager for Kihan OS (Pulse).

Manages active execution threads, CPU constraints, memory ceilings, and safe disposals.
"""

import gc
import types


class RuntimeConfig:
    """Configuration class for the inference and mobile hardware runtimes."""

    def __init__(
        self,
        device: str = "cpu",
        num_threads: int = 4,
        max_memory_gb: float = 2.0,
        low_memory_mode: bool = False,
    ) -> None:
        self.device = device
        self.num_threads = num_threads
        self.max_memory_gb = max_memory_gb
        self.low_memory_mode = low_memory_mode


class RuntimeManager:
    """Orchestrates resource boundaries, CPU threads, and memory allocations safely."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        self.is_active = False

    def __enter__(self) -> "RuntimeManager":
        self.is_active = True
        self.apply_cpu_constraints()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        self.purge_memory()
        self.is_active = False

    def apply_cpu_constraints(self) -> None:
        """Applies configuration thread limits onto active PyTorch session."""
        try:
            import torch

            torch.set_num_threads(self.config.num_threads)
            # Safe setting for interop threads as well
            torch.set_num_interop_threads(max(1, self.config.num_threads // 2))
        except ImportError:
            pass

    def purge_memory(self) -> None:
        """Triggers aggressive garbage collection and empties GPU/CPU cache."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and torch.mps.is_available():
                torch.mps.empty_cache()
        except (ImportError, AttributeError):
            pass
