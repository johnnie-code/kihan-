"""Metrics calculation and analysis engine for Sentinel."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RunMetrics:
    """Detailed summary of metrics for a single evaluation run."""

    pass_rate: float = 0.0  # % of tasks with score > 0
    success_rate: float = 0.0  # % of tasks with score == 1.0
    failure_rate: float = 0.0  # % of tasks with score == 0.0
    accuracy: float = 0.0  # average task score (0 - 100%)
    avg_latency: float = 0.0  # average execution duration per task (seconds)
    peak_memory_mb: float = 0.0  # peak memory usage tracked across runs
    total_token_usage: int = 0
    avg_token_usage: float = 0.0
    total_execution_time: float = 0.0  # overall duration of the run
    avg_confidence: float = 0.0  # model confidence rating if available
    aggregate_score: float = 0.0  # weighted overall score (0 - 100)
    category_scores: dict[str, float] = field(default_factory=dict)
    total_tasks: int = 0
    passed_tasks: int = 0
    failed_tasks: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serializes metrics to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunMetrics":
        """Deserializes metrics from a dictionary."""
        return cls(
            pass_rate=data.get("pass_rate", 0.0),
            success_rate=data.get("success_rate", 0.0),
            failure_rate=data.get("failure_rate", 0.0),
            accuracy=data.get("accuracy", 0.0),
            avg_latency=data.get("avg_latency", 0.0),
            peak_memory_mb=data.get("peak_memory_mb", 0.0),
            total_token_usage=data.get("total_token_usage", 0),
            avg_token_usage=data.get("avg_token_usage", 0.0),
            total_execution_time=data.get("total_execution_time", 0.0),
            avg_confidence=data.get("avg_confidence", 0.0),
            aggregate_score=data.get("aggregate_score", 0.0),
            category_scores=dict(data.get("category_scores", {})),
            total_tasks=data.get("total_tasks", 0),
            passed_tasks=data.get("passed_tasks", 0),
            failed_tasks=data.get("failed_tasks", 0),
        )


class MetricsEngine:
    """Calculates comprehensive evaluation metrics over task execution results."""

    @staticmethod
    def calculate_metrics(
        task_results: list[dict[str, Any]],
        total_run_time: float,
        aggregate_score: float,
    ) -> RunMetrics:
        """Computes RunMetrics from raw task execution lists.

        Args:
            task_results: List of raw results (each having score, latency, memory, tokens, confidence, category)
            total_run_time: Total duration of the evaluation run.
            aggregate_score: Weighted aggregate score calculated by ScoringEngine.
        """
        if not task_results:
            return RunMetrics()

        total_tasks = len(task_results)
        passed_tasks = sum(1 for r in task_results if float(r.get("score", 0.0)) > 0.0)
        successful_tasks = sum(
            1 for r in task_results if float(r.get("score", 0.0)) >= 1.0
        )
        failed_tasks = sum(1 for r in task_results if float(r.get("score", 0.0)) <= 0.0)

        pass_rate = round((passed_tasks / total_tasks) * 100.0, 2)
        success_rate = round((successful_tasks / total_tasks) * 100.0, 2)
        failure_rate = round((failed_tasks / total_tasks) * 100.0, 2)

        # Accuracy: mean of individual scores (0-1) scaled to 0-100%
        raw_scores = [float(r.get("score", 0.0)) for r in task_results]
        accuracy = round((sum(raw_scores) / total_tasks) * 100.0, 2)

        # Performance metrics
        latencies = [float(r.get("latency", 0.0)) for r in task_results]
        avg_latency = round(sum(latencies) / total_tasks, 4)

        memories = [float(r.get("memory_mb", 0.0)) for r in task_results]
        peak_memory_mb = round(max(memories) if memories else 0.0, 2)

        token_usages = [int(r.get("token_usage", 0)) for r in task_results]
        total_token_usage = sum(token_usages)
        avg_token_usage = round(total_token_usage / total_tasks, 2)

        confidences = [float(r.get("confidence", 1.0)) for r in task_results]
        avg_confidence = round(sum(confidences) / total_tasks, 2)

        # Category scores calculation (average of each category)
        categories: dict[str, list[float]] = {}
        for r in task_results:
            cat = str(r.get("category", "general")).lower()
            categories.setdefault(cat, []).append(float(r.get("score", 0.0)))

        category_scores = {}
        for cat, scs in categories.items():
            category_scores[cat] = round((sum(scs) / len(scs)) * 100.0, 2)

        return RunMetrics(
            pass_rate=pass_rate,
            success_rate=success_rate,
            failure_rate=failure_rate,
            accuracy=accuracy,
            avg_latency=avg_latency,
            peak_memory_mb=peak_memory_mb,
            total_token_usage=total_token_usage,
            avg_token_usage=avg_token_usage,
            total_execution_time=round(total_run_time, 4),
            avg_confidence=avg_confidence,
            aggregate_score=round(aggregate_score, 2),
            category_scores=category_scores,
            total_tasks=total_tasks,
            passed_tasks=passed_tasks,
            failed_tasks=failed_tasks,
        )
