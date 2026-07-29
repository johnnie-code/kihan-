"""Configurable scoring engine for Kihan Sentinel."""

from collections.abc import Callable
from typing import Any

from evaluation.config import ScoringConfig


class ScoringStrategy:
    """Base class for different scoring strategies."""

    def aggregate(self, scores: list[float], weights: list[float]) -> float:
        """Aggregates individual scores into a single overall score."""
        raise NotImplementedError


class WeightedAverageStrategy(ScoringStrategy):
    """Calculates the weighted average of task scores."""

    def aggregate(self, scores: list[float], weights: list[float]) -> float:
        if not scores:
            return 0.0
        total_weight = sum(weights)
        if total_weight <= 0:
            return sum(scores) / len(scores)
        return sum(s * w for s, w in zip(scores, weights, strict=True)) / total_weight


class SimpleAverageStrategy(ScoringStrategy):
    """Calculates the simple arithmetic mean of task scores."""

    def aggregate(self, scores: list[float], _weights: list[float]) -> float:
        if not scores:
            return 0.0
        return sum(scores) / len(scores)


class ScoringEngine:
    """Calculates and aggregates scores using configurable strategies and weights."""

    def __init__(self, config: ScoringConfig) -> None:
        self.config = config
        self._strategies: dict[str, ScoringStrategy] = {
            "weighted": WeightedAverageStrategy(),
            "average": SimpleAverageStrategy(),
        }

    def get_category_weight(self, category: str) -> float:
        """Gets the weight configured for a category, falling back to default."""
        return self.config.weights.get(category.lower(), self.config.default_weight)

    def calculate_aggregate_score(
        self,
        task_results: list[dict[str, Any]],
        strategy_name: str = "weighted",
    ) -> float:
        """Aggregates individual task scores into a single comprehensive score.

        Args:
            task_results: List of dicts, each having 'score' and 'category'.
            strategy_name: The name of the aggregation strategy to use.

        Returns:
            The aggregated score (0.0 to 100.0).
        """
        if not task_results:
            return 0.0

        scores = [float(res.get("score", 0.0)) for res in task_results]
        weights = [
            self.get_category_weight(res.get("category", "")) for res in task_results
        ]

        strategy = self._strategies.get(
            strategy_name.lower(), WeightedAverageStrategy()
        )
        aggregated = strategy.aggregate(scores, weights)
        return round(aggregated * 100.0, 2)


# Custom scorer dictionary registry
custom_scorers: dict[str, Callable[[str], float]] = {}


def register_custom_scorer(name: str, scorer_fn: Callable[[str], float]) -> None:
    """Registers a custom task scorer by name."""
    custom_scorers[name] = scorer_fn
