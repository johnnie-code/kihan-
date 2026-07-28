"""Configuration management for Kihan Sentinel Evaluation Platform."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from utils.helpers import ConfigError, load_yaml_safe, save_yaml_safe


@dataclass
class ScoringConfig:
    """Weights and parameters for scoring benchmarks."""

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "feature": 1.5,
            "bugfix": 1.5,
            "unit_test": 1.0,
            "refactor": 1.0,
            "explain": 0.8,
            "review": 0.8,
            "design": 1.0,
            "docgen": 0.5,
            "security": 1.2,
            "convert": 1.0,
            "performance": 1.2,
            "sql": 1.0,
            "algorithm": 1.5,
        }
    )
    default_weight: float = 1.0

    def validate(self) -> None:
        """Validates the scoring configuration."""
        if not isinstance(self.weights, dict):
            msg = "scoring.weights must be a dictionary"
            raise ConfigError(msg)
        for cat, weight in self.weights.items():
            if weight < 0:
                msg = f"Weight for category '{cat}' must be non-negative, got {weight}"
                raise ConfigError(msg)
        if self.default_weight < 0:
            msg = f"Default weight must be non-negative, got {self.default_weight}"
            raise ConfigError(msg)


@dataclass
class SentinelConfig:
    """Unified configuration for Kihan Sentinel Evaluation Platform."""

    timeout: float = 10.0
    parallelism: int = 1
    reports: list[str] = field(default_factory=lambda: ["console", "json", "markdown"])
    plugins: list[str] = field(default_factory=list)
    benchmarks_path: str | None = None
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    history_file: str = "evaluation_history.json"
    categories: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    retry_count: int = 0

    def validate(self) -> None:
        """Validates configuration parameters."""
        if self.timeout <= 0:
            msg = f"timeout must be positive, got {self.timeout}"
            raise ConfigError(msg)
        if self.parallelism <= 0:
            msg = f"parallelism must be positive, got {self.parallelism}"
            raise ConfigError(msg)
        if not isinstance(self.reports, list) or not all(
            isinstance(r, str) for r in self.reports
        ):
            msg = "reports must be a list of strings"
            raise ConfigError(msg)
        if not isinstance(self.plugins, list) or not all(
            isinstance(p, str) for p in self.plugins
        ):
            msg = "plugins must be a list of strings"
            raise ConfigError(msg)
        self.scoring.validate()
        if self.retry_count < 0:
            msg = f"retry_count must be non-negative, got {self.retry_count}"
            raise ConfigError(msg)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the configuration into a nested dictionary."""
        return {
            "timeout": self.timeout,
            "parallelism": self.parallelism,
            "reports": self.reports,
            "plugins": self.plugins,
            "benchmarks_path": self.benchmarks_path,
            "scoring": asdict(self.scoring),
            "history_file": self.history_file,
            "categories": self.categories,
            "tags": self.tags,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SentinelConfig":
        """Deserializes and populates a SentinelConfig instance from a dictionary."""
        try:
            scoring_data = data.get("scoring", {})
            scoring_cfg = (
                ScoringConfig(**scoring_data) if scoring_data else ScoringConfig()
            )

            config = cls(
                timeout=float(data.get("timeout", 10.0)),
                parallelism=int(data.get("parallelism", 1)),
                reports=list(data.get("reports", ["console", "json", "markdown"])),
                plugins=list(data.get("plugins", [])),
                benchmarks_path=data.get("benchmarks_path"),
                scoring=scoring_cfg,
                history_file=data.get("history_file", "evaluation_history.json"),
                categories=list(data.get("categories", [])),
                tags=list(data.get("tags", [])),
                retry_count=int(data.get("retry_count", 0)),
            )
            config.validate()
            return config
        except ConfigError:
            raise
        except Exception as err:
            msg = f"Failed to instantiate SentinelConfig from dict: {err}"
            raise ConfigError(msg) from err

    @classmethod
    def load_from_yaml(cls, filepath: str | Path) -> "SentinelConfig":
        """Loads, parses, and validates a SentinelConfig from a YAML file."""
        data = load_yaml_safe(filepath)
        return cls.from_dict(data)

    def save_to_yaml(self, filepath: str | Path) -> None:
        """Saves the current config to a YAML file."""
        save_yaml_safe(filepath, self.to_dict())
