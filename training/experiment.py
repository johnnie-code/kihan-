"""Experiment management and run serialization for Forge."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logger.logger import setup_logging
from training.config import ForgeConfig


class ExperimentTracker:
    """Manages files and structured directories for a training experiment run.

    Organizes:
        - Logs (console + file)
        - Configuration replication
        - Incremental metrics tracking
        - Final validation results
        - Training benchmarks & profiling
    """

    def __init__(self, run_name: str, base_dir: str | Path = "runs") -> None:
        """Initializes the tracker and creates the run directory structure.

        Args:
            run_name: Name of the current experiment.
            base_dir: Root directory for all experiment runs.
        """
        self.run_name = run_name
        self.base_dir = Path(base_dir)

        # Create unique timestamped run directory
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.base_dir / f"{run_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Define subdirectories
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(exist_ok=True)

        self.metrics_file = self.run_dir / "metrics.json"
        self.results_file = self.run_dir / "results.json"
        self.benchmarks_file = self.run_dir / "benchmarks.json"
        self.log_file = self.run_dir / "logs.txt"

        self.history: list[dict[str, Any]] = []

    def setup_run_logger(self, level: str = "INFO") -> None:
        """Sets up the Kihan logger to write to the experiment run log file."""
        setup_logging(level=level, log_file=self.log_file)

    def save_config(self, config: ForgeConfig) -> None:
        """Saves the configuration as YAML inside the run folder."""
        config.save_to_yaml(self.run_dir / "config.yaml")

    def log_metrics(self, step: int, epoch: int, metrics: dict[str, float]) -> None:
        """Logs training/validation metrics incrementally and updates history file.

        Args:
            step: Current global training step.
            epoch: Current epoch.
            metrics: Dictionary of metric names to values.
        """
        record = {
            "step": step,
            "epoch": epoch,
            "timestamp": datetime.now(UTC).isoformat(),
            "metrics": metrics,
        }
        self.history.append(record)

        # Overwrite file with updated history list
        try:
            with self.metrics_file.open("w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=4)
        except Exception:
            pass

    def save_results(self, results: dict[str, Any]) -> None:
        """Saves final evaluation or validation outcomes."""
        try:
            with self.results_file.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)
        except Exception:
            pass

    def save_benchmarks(self, benchmarks: dict[str, Any]) -> None:
        """Saves benchmarking and performance logs."""
        try:
            with self.benchmarks_file.open("w", encoding="utf-8") as f:
                json.dump(benchmarks, f, indent=4)
        except Exception:
            pass
