"""Adapters for future support of public evaluation datasets (HumanEval, MBPP, SWE-bench, etc.)

Ensures Sentinel remains completely decoupled from specific public dataset schemas.
"""

from abc import ABC, abstractmethod
from typing import Any


class BenchmarkAdapter(ABC):
    """Abstract Base Class for public evaluation dataset adapters."""

    @abstractmethod
    def load_tasks(self, dataset_path_or_name: str) -> list[dict[str, Any]]:
        """Loads tasks from the specified dataset source."""

    @abstractmethod
    def format_prompt(self, task: dict[str, Any]) -> str:
        """Formats the dataset task into a standard prompt for Kihan models."""

    @abstractmethod
    def evaluate_response(self, task: dict[str, Any], response: str) -> float:
        """Evaluates the model response against the benchmark task expected behavior.

        Returns:
            A score between 0.0 and 1.0.
        """


class HumanEvalAdapter(BenchmarkAdapter):
    """Adapter for OpenAI's HumanEval benchmark."""

    def load_tasks(self, _dataset_path_or_name: str) -> list[dict[str, Any]]:
        # Future implementation: load JSONL file
        return [
            {
                "task_id": "HumanEval/0",
                "prompt": "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n",
                "test": "assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False",
                "entry_point": "has_close_elements",
            }
        ]

    def format_prompt(self, task: dict[str, Any]) -> str:
        return str(task.get("prompt", ""))

    def evaluate_response(self, task: dict[str, Any], response: str) -> float:
        # Future implementation: execute code inside isolated environment
        # For now, simulate basic string matches or code execution checks
        if "def " + str(task.get("entry_point")) in response:
            return 1.0
        return 0.0


class MBPPAdapter(BenchmarkAdapter):
    """Adapter for Google's MBPP (Mostly Basic Python Problems) benchmark."""

    def load_tasks(self, _dataset_path_or_name: str) -> list[dict[str, Any]]:
        return [
            {
                "task_id": 1,
                "text": "Write a function to find the area of a circle.",
                "code": "import math\ndef area_circle(r):\n  return math.pi*r*r",
                "test_list": ["assert area_circle(10) == 314.1592653589793"],
            }
        ]

    def format_prompt(self, task: dict[str, Any]) -> str:
        return str(task.get("text", ""))

    def evaluate_response(self, _task: dict[str, Any], response: str) -> float:
        if "def " in response:
            return 1.0
        return 0.0


class SWEBenchAdapter(BenchmarkAdapter):
    """Adapter for SWE-bench (Software Engineering Benchmark from Github issues)."""

    def load_tasks(self, _dataset_path_or_name: str) -> list[dict[str, Any]]:
        return [
            {
                "instance_id": "django__django-11111",
                "problem_description": "Fix field caching issue in model forms.",
                "test_patch": "...",
            }
        ]

    def format_prompt(self, task: dict[str, Any]) -> str:
        return str(task.get("problem_description", ""))

    def evaluate_response(self, _task: dict[str, Any], response: str) -> float:
        # Dummy pass/fail prediction for simulation
        return 1.0 if "class " in response or "def " in response else 0.0


class LiveCodeBenchAdapter(BenchmarkAdapter):
    """Adapter for LiveCodeBench (Live programming contests benchmark)."""

    def load_tasks(self, _dataset_path_or_name: str) -> list[dict[str, Any]]:
        return [
            {
                "question_id": "1001",
                "question_content": "Find the maximum subarray sum.",
                "sample_tests": "[1, -2, 3, 4] -> 7",
            }
        ]

    def format_prompt(self, task: dict[str, Any]) -> str:
        return str(task.get("question_content", ""))

    def evaluate_response(self, _task: dict[str, Any], response: str) -> float:
        return 1.0 if "def " in response else 0.0


class AdapterRegistry:
    """Registry for public benchmark adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, type[BenchmarkAdapter]] = {
            "humaneval": HumanEvalAdapter,
            "mbpp": MBPPAdapter,
            "swebench": SWEBenchAdapter,
            "livecodebench": LiveCodeBenchAdapter,
        }

    def get_adapter(self, name: str) -> BenchmarkAdapter:
        """Resolves and instantiates an adapter by name."""
        adapter_cls = self._adapters.get(name.lower())
        if not adapter_cls:
            msg = f"Unsupported benchmark adapter: {name}"
            raise ValueError(msg)
        return adapter_cls()

    def register_adapter(self, name: str, adapter_cls: type[BenchmarkAdapter]) -> None:
        """Allows external modules/plugins to register custom adapters."""
        self._adapters[name.lower()] = adapter_cls
