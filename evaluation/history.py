"""Evaluation history management and trend analysis for Sentinel."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.metrics import RunMetrics
from utils.helpers import load_json_safe, save_json_safe


class EvaluationHistory:
    """Stores and retrieves evaluation history with support for trend analysis."""

    def __init__(self, history_file: str | Path = "evaluation_history.json") -> None:
        self.history_file = Path(history_file)
        self.history: list[dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        """Loads evaluation history from the JSON file."""
        if self.history_file.exists():
            try:
                data = load_json_safe(self.history_file)
                if isinstance(data, list):
                    self.history = data
            except Exception:
                self.history = []
        else:
            self.history = []

    def save(self) -> None:
        """Saves current evaluation history to the JSON file."""
        try:
            save_json_safe(self.history_file, self.history)
        except Exception as err:
            msg = f"Failed to save evaluation history: {err}"
            raise RuntimeError(msg) from err

    def record_run(
        self,
        checkpoint_path: str,
        metrics: RunMetrics,
        config_dict: dict[str, Any],
        run_name: str | None = None,
    ) -> dict[str, Any]:
        """Records a new evaluation run in history.

        Args:
            checkpoint_path: Path of the evaluated checkpoint.
            metrics: Calculated RunMetrics instance.
            config_dict: Evaluation config serialized to dict.
            run_name: Optional custom identifier for the run.

        Returns:
            The recorded run dict.
        """
        run_id = f"run_{int(datetime.now(UTC).timestamp())}"
        run_data = {
            "run_id": run_id,
            "run_name": run_name or run_id,
            "date": datetime.now(UTC).isoformat(),
            "checkpoint_path": str(checkpoint_path),
            "metrics": metrics.to_dict(),
            "config": config_dict,
        }
        self.history.append(run_data)
        self.save()
        return run_data

    def get_runs(self) -> list[dict[str, Any]]:
        """Returns all recorded runs."""
        return self.history

    def get_run_by_id(self, run_id: str) -> dict[str, Any] | None:
        """Retrieves a specific run by its ID."""
        for run in self.history:
            if run["run_id"] == run_id:
                return run
        return None

    def get_trends(self) -> dict[str, list[Any]]:
        """Extracts trends across runs ordered by date.

        Returns:
            A dictionary of trend lists (dates, scores, pass_rates, latencies, memory).
        """
        # Sort history by date just in case
        sorted_history = sorted(self.history, key=lambda x: x.get("date", ""))

        dates = []
        scores = []
        pass_rates = []
        latencies = []
        memories = []
        run_names = []

        for run in sorted_history:
            dates.append(run.get("date", "")[:10])  # YYYY-MM-DD
            run_names.append(run.get("run_name", ""))
            m = run.get("metrics", {})
            scores.append(m.get("aggregate_score", 0.0))
            pass_rates.append(m.get("pass_rate", 0.0))
            latencies.append(m.get("avg_latency", 0.0))
            memories.append(m.get("peak_memory_mb", 0.0))

        return {
            "dates": dates,
            "run_names": run_names,
            "aggregate_scores": scores,
            "pass_rates": pass_rates,
            "avg_latencies": latencies,
            "peak_memories": memories,
        }

    def clear(self) -> None:
        """Clears history list and truncates history file."""
        self.history = []
        if self.history_file.exists():
            self.history_file.unlink()
