"""Unit tests for Kihan's logging system."""

import logging
from pathlib import Path

import pytest

from logger import ProgressBar, Timer, setup_logging
from logger.logger import (
    clear_performance_metrics,
    get_performance_metrics,
)


def test_logging_setup(tmp_path: Path) -> None:
    """Verify that logging setups console and rotating files."""
    log_file = tmp_path / "kihan_test.log"
    logger = setup_logging(level="DEBUG", log_file=log_file)

    assert logger.name == "kihan"
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 2  # Console + File

    logger.debug("Test debug message.")
    logger.info("Test info message.")

    # Check file exists and contains logs
    assert log_file.is_file()
    log_content = log_file.read_text(encoding="utf-8")
    assert "Test debug message." in log_content
    assert "Test info message." in log_content


def test_timer_utility() -> None:
    """Verify Timer context manager and decorator performance tracking."""
    clear_performance_metrics()

    # Context Manager test
    with Timer("context_block") as t:
        # Simple fast work
        _ = sum(range(1000))

    assert t.elapsed > 0.0
    metrics = get_performance_metrics()
    assert "context_block" in metrics
    assert len(metrics["context_block"]) == 1
    assert metrics["context_block"][0] == t.elapsed

    # Decorator test
    @Timer("decorated_func")
    def my_func(a: int, b: int) -> int:
        return a + b

    res = my_func(5, 10)
    assert res == 15

    metrics = get_performance_metrics()
    assert "decorated_func" in metrics
    assert len(metrics["decorated_func"]) == 1


def test_progress_bar(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify that ProgressBar correctly tracks and logs iterations."""
    setup_logging(level="INFO")

    items = [10, 20, 30, 40, 50]
    pbar = ProgressBar(
        total=len(items), description="Testing PBar", log_interval_percent=20
    )

    # Track an iteration
    tracked_items: list[int] = list(pbar.track(items))
    assert tracked_items == items

    captured = capsys.readouterr()
    # Ensure standard progress is tracked
    assert pbar.current == len(items)
    # Check that any logs are written to stderr/stdout
    all_logs = captured.out + captured.err
    assert "Testing PBar" in all_logs
