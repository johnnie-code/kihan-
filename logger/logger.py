"""Kihan's Logging System.

Provides structured console and file logging, log rotation, timing utilities,
and progress logging helpers.
"""

import logging
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType
from typing import Any, TypeVar

# Logger name constant
LOGGER_NAME = "kihan"

# Global performance metrics storage
_PERFORMANCE_METRICS: dict[str, list[float]] = {}


def get_logger() -> logging.Logger:
    """Returns the Kihan root logger instance."""
    return logging.getLogger(LOGGER_NAME)


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB default
    backup_count: int = 5,
) -> logging.Logger:
    """Configures the Kihan logger with console and optional file output.

    Clears any existing handlers on the logger before setting up new ones to prevent
    duplicate logging.

    Args:
        level: The logging level (e.g., 'DEBUG', 'INFO', 'WARNING', 'ERROR').
        log_file: Optional path to a file where logs should be written.
        max_bytes: Maximum size of a log file before rotation.
        backup_count: Number of rotated log files to retain.

    Returns:
        The configured logger instance.
    """
    logger = get_logger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Clear existing handlers
    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

    # Define standard formatters
    console_format = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_format = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s"
    )

    # Configure Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # Configure File Handler with Rotation if requested
    if log_file:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            file_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


# --- Timing Utilities ---

T = TypeVar("T")


class Timer:
    """Context manager and decorator for measuring execution time of code blocks or functions."""

    def __init__(self, label: str, logger: logging.Logger | None = None) -> None:
        """Initializes the Timer.

        Args:
            label: A descriptive label for the code block/function.
            logger: An optional logger instance to log the elapsed time. If not
                provided, the default Kihan logger is used.
        """
        self.label = label
        self.logger = logger or get_logger()
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.elapsed = time.perf_counter() - self.start_time
        # Store in global performance metrics
        if self.label not in _PERFORMANCE_METRICS:
            _PERFORMANCE_METRICS[self.label] = []
        _PERFORMANCE_METRICS[self.label].append(self.elapsed)

        self.logger.info("[%s] completed in %.4f seconds", self.label, self.elapsed)

    def __call__(self, func: Callable[..., T]) -> Callable[..., T]:
        """Allows Timer to be used as a function decorator."""

        def wrapper(*args: Any, **kwargs: Any) -> T:
            with self:
                return func(*args, **kwargs)

        return wrapper


def get_performance_metrics() -> dict[str, list[float]]:
    """Returns a dictionary of all recorded performance metrics."""
    return dict(_PERFORMANCE_METRICS)


def clear_performance_metrics() -> None:
    """Clears all recorded performance metrics."""
    _PERFORMANCE_METRICS.clear()


# --- Progress Logging Helper ---


class ProgressBar:
    """A clean, lightweight progress tracker for iterables.

    Useful for batch processing datasets without heavy external libraries.
    Logs progress periodically based on step counts or percentage completions.
    """

    def __init__(
        self,
        total: int,
        description: str = "Processing",
        log_interval_percent: int = 10,
        logger: logging.Logger | None = None,
    ) -> None:
        """Initializes the ProgressBar.

        Args:
            total: The total number of items in the iterable.
            description: A description prefix for the logs.
            log_interval_percent: The percentage interval at which to log progress
                (e.g., 10 means log at 10%, 20%, etc.).
            logger: Optional logger instance.
        """
        self.total = max(1, total)
        self.description = description
        self.log_interval_percent = max(1, min(100, log_interval_percent))
        self.logger = logger or get_logger()
        self.current = 0
        self.last_logged_percent = -1
        self.start_time = time.perf_counter()

    def update(self, steps: int = 1) -> None:
        """Updates the progress and logs if the threshold interval is met."""
        self.current = min(self.total, self.current + steps)
        percent = int((self.current / self.total) * 100)

        # Log at standard intervals, plus the final completion step
        should_log = (
            percent >= self.last_logged_percent + self.log_interval_percent
            or self.current == self.total
        )
        if should_log and percent != self.last_logged_percent:
            elapsed = time.perf_counter() - self.start_time
            # Estimate remaining time
            rate = self.current / elapsed if elapsed > 0 else 0
            eta = (self.total - self.current) / rate if rate > 0 else 0

            # Log formatted string
            self.logger.info(
                "%s: %d/%d (%d%%) | Elapsed: %.1fs | ETA: %.1fs",
                self.description,
                self.current,
                self.total,
                percent,
                elapsed,
                eta,
            )
            self.last_logged_percent = percent

    def track(self, iterable: Iterable[T]) -> Generator[T, None, None]:
        """Wraps an iterable and yields elements, updating the progress bar."""
        self.start_time = time.perf_counter()
        for item in iterable:
            yield item
            self.update(1)
