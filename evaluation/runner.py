"""Task runner with execution isolation, timeouts, and resource monitoring for Sentinel."""

import io
import multiprocessing
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore


@dataclass
class TaskResult:
    """The outcome of a single task execution."""

    success: bool
    output: Any = None
    stdout: str = ""
    stderr: str = ""
    error_message: str | None = None
    exception_class: str | None = None
    execution_time: float = 0.0
    memory_mb: float = 0.0
    timeout_triggered: bool = False


def _multiprocessing_worker(
    func: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    queue: multiprocessing.Queue,  # type: ignore
) -> None:
    """Worker function for multiprocessing-based isolation."""
    # Capture stdout and stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = stdout_buf = io.StringIO()
    sys.stderr = stderr_buf = io.StringIO()

    start_time = time.perf_counter()
    try:
        res = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time

        # Estimate peak memory usage
        mem_mb = 0.0
        if resource is not None:
            mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        sys.stdout = old_stdout
        sys.stderr = old_stderr

        queue.put(
            {
                "success": True,
                "output": res,
                "stdout": stdout_buf.getvalue(),
                "stderr": stderr_buf.getvalue(),
                "execution_time": elapsed,
                "memory_mb": mem_mb,
            }
        )
    except Exception as err:
        elapsed = time.perf_counter() - start_time
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        tb = traceback.format_exc()

        queue.put(
            {
                "success": False,
                "output": None,
                "stdout": stdout_buf.getvalue(),
                "stderr": stderr_buf.getvalue(),
                "error_message": str(err),
                "exception_class": err.__class__.__name__,
                "execution_time": elapsed,
                "memory_mb": 0.0,
                "traceback": tb,
            }
        )


class TaskRunner:
    """Runs execution isolated tasks with timeouts and failure capture."""

    @staticmethod
    def run_isolated(
        func: Any,
        *args: Any,
        timeout: float = 10.0,
        use_process_isolation: bool = True,
        **kwargs: Any,
    ) -> TaskResult:
        """Executes a function inside an isolated environment (process or thread fallback) with a timeout.

        Args:
            func: The function/callable to run.
            args: Positional arguments for the callable.
            timeout: Maximum allowed execution time in seconds.
            use_process_isolation: If True, uses multiprocessing for absolute isolation.
            kwargs: Keyword arguments for the callable.

        Returns:
            A TaskResult containing output, logs, errors, and performance metrics.
        """
        if not use_process_isolation:
            # Inline execution fallback with stdout/stderr capturing (no timeout enforcement)
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = stdout_buf = io.StringIO()
            sys.stderr = stderr_buf = io.StringIO()

            start_time = time.perf_counter()
            try:
                res = func(*args, **kwargs)
                elapsed = time.perf_counter() - start_time
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                return TaskResult(
                    success=True,
                    output=res,
                    stdout=stdout_buf.getvalue(),
                    stderr=stderr_buf.getvalue(),
                    execution_time=elapsed,
                )
            except Exception as err:
                elapsed = time.perf_counter() - start_time
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                return TaskResult(
                    success=False,
                    stdout=stdout_buf.getvalue(),
                    stderr=stderr_buf.getvalue(),
                    error_message=str(err),
                    exception_class=err.__class__.__name__,
                    execution_time=elapsed,
                )

        # Multiprocessing isolation
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        p = ctx.Process(
            target=_multiprocessing_worker, args=(func, args, kwargs, queue)
        )

        start_time = time.perf_counter()
        p.start()

        # Wait for the process to finish or hit the timeout
        p.join(timeout)

        if p.is_alive():
            # Process didn't finish in time, terminate it
            p.terminate()
            p.join()  # Clean up zombie process
            elapsed = time.perf_counter() - start_time
            return TaskResult(
                success=False,
                error_message=f"Task timed out after {timeout} seconds",
                exception_class="TimeoutError",
                execution_time=elapsed,
                timeout_triggered=True,
            )

        # Collect the result
        if not queue.empty():
            data = queue.get()
            return TaskResult(
                success=data["success"],
                output=data.get("output"),
                stdout=data.get("stdout", ""),
                stderr=data.get("stderr", ""),
                error_message=data.get("error_message"),
                exception_class=data.get("exception_class"),
                execution_time=data.get("execution_time", 0.0),
                memory_mb=data.get("memory_mb", 0.0),
            )
        elapsed = time.perf_counter() - start_time
        return TaskResult(
            success=False,
            error_message="Task process terminated abruptly with no results.",
            exception_class="RuntimeError",
            execution_time=elapsed,
        )
