"""Comprehensive tests for Kihan Sentinel Evaluation Platform."""

from pathlib import Path

import pytest

from evaluation.benchmarks import BenchmarkTask, KihanBench
from evaluation.config import ScoringConfig, SentinelConfig
from evaluation.history import EvaluationHistory
from evaluation.metrics import MetricsEngine, RunMetrics
from evaluation.plugins import PluginManager
from evaluation.regression import ComparisonReportGenerator, RegressionDetector
from evaluation.reports import ReportGenerator
from evaluation.runner import TaskRunner
from evaluation.scoring import ScoringEngine
from utils.helpers import ConfigError


# Module-level definitions for multiprocessing pickling support
def sample_success(x: int) -> int:
    print("Standard Output print")
    return x * 2


def sample_failure() -> None:
    msg = "Intentional error"
    raise ValueError(msg)


def infinite_loop() -> None:
    import time

    time.sleep(10.0)


def test_configuration_validation_and_serialization(tmp_path: Path) -> None:
    """Test config loading, saving, serialization, and validation rules."""
    config = SentinelConfig(
        timeout=5.0,
        parallelism=2,
        reports=["console", "json"],
        history_file=str(tmp_path / "hist.json"),
    )
    config.validate()

    # Serialization
    config_dict = config.to_dict()
    assert config_dict["timeout"] == 5.0
    assert config_dict["parallelism"] == 2
    assert "json" in config_dict["reports"]

    # Deserialization
    config_loaded = SentinelConfig.from_dict(config_dict)
    assert config_loaded.timeout == 5.0
    assert config_loaded.parallelism == 2

    # Save and load YAML
    yaml_path = tmp_path / "sentinel_config.yaml"
    config.save_to_yaml(yaml_path)
    config_yaml = SentinelConfig.load_from_yaml(yaml_path)
    assert config_yaml.timeout == 5.0

    # Validation failure edge cases
    with pytest.raises(ConfigError):
        SentinelConfig(timeout=-1.0).validate()
    with pytest.raises(ConfigError):
        SentinelConfig(parallelism=0).validate()
    with pytest.raises(ConfigError):
        SentinelConfig(retry_count=-2).validate()
    with pytest.raises(ConfigError):
        SentinelConfig(reports=[123]).validate()  # type: ignore


def test_task_runner_execution_and_isolation() -> None:
    """Test isolated execution, output capture, success and failure capture, and timeouts."""
    # Test success run
    result = TaskRunner.run_isolated(sample_success, 5, use_process_isolation=False)
    assert result.success
    assert result.output == 10
    assert "Standard Output" in result.stdout

    # Test process isolation success
    result_proc = TaskRunner.run_isolated(
        sample_success, 10, use_process_isolation=True, timeout=5.0
    )
    assert result_proc.success
    assert result_proc.output == 20

    # Test error capture
    result_fail = TaskRunner.run_isolated(sample_failure, use_process_isolation=False)
    assert not result_fail.success
    assert "Intentional error" in str(result_fail.error_message)

    # Test timeout trigger
    result_timeout = TaskRunner.run_isolated(
        infinite_loop, timeout=0.1, use_process_isolation=True
    )
    assert not result_timeout.success
    assert result_timeout.timeout_triggered
    assert "timed" in str(result_timeout.error_message).lower()


def test_scoring_engine_and_custom_scorers() -> None:
    """Test scoring aggregation strategies, weights, and custom scorers registration."""
    scoring_cfg = ScoringConfig(
        weights={"feature": 2.0, "bugfix": 1.0},
        default_weight=0.5,
    )
    scoring_cfg.validate()

    engine = ScoringEngine(scoring_cfg)
    assert engine.get_category_weight("feature") == 2.0
    assert engine.get_category_weight("bugfix") == 1.0
    assert engine.get_category_weight("unknown") == 0.5

    # Aggregate scores
    results = [
        {"score": 1.0, "category": "feature"},
        {"score": 0.5, "category": "bugfix"},
    ]
    # Weighted calculation: (1.0*2.0 + 0.5*1.0) / (2.0 + 1.0) = 2.5 / 3.0 = 83.33%
    weighted_score = engine.calculate_aggregate_score(results, strategy_name="weighted")
    assert pytest.approx(weighted_score, 0.01) == 83.33

    # Average calculation: (1.0 + 0.5) / 2 = 75.00%
    avg_score = engine.calculate_aggregate_score(results, strategy_name="average")
    assert avg_score == 75.00

    # Test empty results edge case
    assert engine.calculate_aggregate_score([]) == 0.0


def test_custom_scorer_function() -> None:
    """Test custom registered scorer execution within a task."""

    def len_scorer(resp: str) -> float:
        return 1.0 if len(resp) > 5 else 0.0

    task = BenchmarkTask(
        name="test_len",
        category="feature",
        input_data="abc",
        expected_behavior="abc",
        scoring_method="custom",
        difficulty="easy",
        custom_scorer=len_scorer,
    )

    assert task.evaluate("short") == 0.0
    assert task.evaluate("longer_response") == 1.0


def test_kihan_bench_tasks_and_evaluations() -> None:
    """Test default KihanBench tasks loading and task evaluation methods."""
    bench = KihanBench()
    assert len(bench.tasks) == 13

    # Test contains evaluator
    task_feature = bench.get_tasks_by_category("feature")[0]
    assert (
        task_feature.evaluate(
            "class Stack:\n  def push(self):\n  def pop(self):\n  def peek(self):\n  def is_empty(self):"
        )
        == 1.0
    )
    assert task_feature.evaluate("class Stack:\n  def push(self):") == 0.4

    # Test code_execution evaluator
    task_algo = bench.get_tasks_by_category("algorithm")[0]
    perfect_code = "def is_palindrome(s):\n    return s == s[::-1]"
    assert task_algo.evaluate(perfect_code) == 1.0
    assert task_algo.evaluate("def is_palindrome(s):\n    return False") == 0.0


def test_metrics_engine() -> None:
    """Test Metrics calculation over task results."""
    task_results = [
        {
            "score": 1.0,
            "category": "feature",
            "latency": 1.5,
            "memory_mb": 50.0,
            "token_usage": 100,
            "confidence": 0.9,
        },
        {
            "score": 0.0,
            "category": "bugfix",
            "latency": 0.5,
            "memory_mb": 10.0,
            "token_usage": 50,
            "confidence": 0.8,
        },
    ]

    metrics = MetricsEngine.calculate_metrics(
        task_results, total_run_time=2.0, aggregate_score=50.0
    )

    assert metrics.total_tasks == 2
    assert metrics.passed_tasks == 1
    assert metrics.failed_tasks == 1
    assert metrics.pass_rate == 50.0
    assert metrics.success_rate == 50.0
    assert metrics.failure_rate == 50.0
    assert metrics.accuracy == 50.0
    assert metrics.avg_latency == 1.0
    assert metrics.peak_memory_mb == 50.0
    assert metrics.total_token_usage == 150
    assert metrics.avg_token_usage == 75.0
    assert metrics.avg_confidence == 0.85
    assert metrics.category_scores["feature"] == 100.0
    assert metrics.category_scores["bugfix"] == 0.0

    # Test empty task list edge case
    empty_metrics = MetricsEngine.calculate_metrics(
        [], total_run_time=0.0, aggregate_score=0.0
    )
    assert empty_metrics.total_tasks == 0


def test_evaluation_history_and_trends(tmp_path: Path) -> None:
    """Test saving and loading run records and trend analysis."""
    hist_file = tmp_path / "history.json"
    history = EvaluationHistory(hist_file)

    metrics_1 = RunMetrics(
        aggregate_score=80.0, pass_rate=85.0, avg_latency=1.2, peak_memory_mb=100.0
    )
    history.record_run("chk1.pt", metrics_1, {"timeout": 10.0}, "Run1")

    metrics_2 = RunMetrics(
        aggregate_score=90.0, pass_rate=95.0, avg_latency=1.0, peak_memory_mb=90.0
    )
    history.record_run("chk2.pt", metrics_2, {"timeout": 10.0}, "Run2")

    # Reload history
    history2 = EvaluationHistory(hist_file)
    assert len(history2.get_runs()) == 2

    # Trend analysis
    trends = history2.get_trends()
    assert trends["aggregate_scores"] == [80.0, 90.0]
    assert trends["pass_rates"] == [85.0, 95.0]
    assert trends["avg_latencies"] == [1.2, 1.0]
    assert trends["peak_memories"] == [100.0, 90.0]

    # Retrieval
    run_1_id = history2.get_runs()[0]["run_id"]
    run_1 = history2.get_run_by_id(run_1_id)
    assert run_1 is not None
    assert run_1["run_name"] == "Run1"


def test_regression_detection() -> None:
    """Test regression and improvement detection logic."""
    detector = RegressionDetector(
        score_regression_threshold=1.0,
        speed_regression_pct_threshold=10.0,
        memory_regression_pct_threshold=10.0,
    )

    metrics_base = RunMetrics(
        aggregate_score=85.0,
        avg_latency=1.0,
        peak_memory_mb=100.0,
        category_scores={"feature": 90.0, "bugfix": 80.0},
    )

    metrics_candidate = RunMetrics(
        aggregate_score=83.0,  # Dropped by 2.0 (> 1.0 threshold -> Regression!)
        avg_latency=1.15,  # Increased by 15% (> 10% threshold -> Regression!)
        peak_memory_mb=95.0,  # Decreased by 5% (Improvement!)
        category_scores={
            "feature": 85.0,
            "bugfix": 81.0,
        },  # Feature dropped by 5% (> 1.0 threshold -> Regression!)
    )

    comparison = detector.compare_runs(metrics_base, metrics_candidate)

    # Asserts
    assert comparison.score_diff.is_regression
    assert comparison.latency_diff.is_regression
    assert comparison.memory_diff.is_improvement
    assert comparison.category_diffs["feature"].is_regression
    assert comparison.category_diffs["bugfix"].is_improvement

    assert any("Aggregate Score dropped" in r for r in comparison.regressions_detected)
    assert any("Speed regression" in r for r in comparison.regressions_detected)
    assert any(
        "Category 'feature' score dropped" in r for r in comparison.regressions_detected
    )


def test_reports_generation(tmp_path: Path) -> None:
    """Test text, markdown, and json report generation."""
    metrics = RunMetrics(
        aggregate_score=95.0,
        accuracy=94.0,
        pass_rate=90.0,
        success_rate=80.0,
        failure_rate=10.0,
        avg_latency=0.5,
        peak_memory_mb=45.0,
        total_token_usage=1200,
        category_scores={"feature": 100.0, "bugfix": 90.0},
        total_tasks=10,
        passed_tasks=9,
        failed_tasks=1,
    )

    # Console
    console_rep = ReportGenerator.generate_console_report(
        metrics, "ConsoleRun", "test_chk.pt"
    )
    assert "Aggregate Score:   95.00 / 100" in console_rep
    assert "Accuracy:          94.00 %" in console_rep

    # JSON
    json_path = tmp_path / "rep.json"
    json_data = ReportGenerator.generate_json_report(
        metrics, "JSONRun", "test_chk.pt", json_path
    )
    assert json_data["run_name"] == "JSONRun"
    assert json_path.exists()

    # Markdown
    md_path = tmp_path / "rep.md"
    md_rep = ReportGenerator.generate_markdown_report(
        metrics, "MDRun", "test_chk.pt", md_path
    )
    assert "# Sentinel Evaluation Report" in md_rep
    assert md_path.exists()


def test_plugin_manager(tmp_path: Path) -> None:
    """Test dynamic loading of plugin files and registration."""
    plugin_content = """
def register_sentinel_plugin(manager):
    from evaluation.benchmarks import BenchmarkTask
    task = BenchmarkTask(
        name="plugin_task",
        category="feature",
        input_data="plugin input",
        expected_behavior="plugin expected",
        scoring_method="exact",
        difficulty="easy"
    )
    manager.register_benchmark("plugin_task", task)
"""
    plugin_file = tmp_path / "my_plugin.py"
    plugin_file.write_text(plugin_content, encoding="utf-8")

    pm = PluginManager()
    pm.load_plugin_from_path(plugin_file)

    assert "plugin_task" in pm.registered_benchmarks
    task = pm.registered_benchmarks["plugin_task"]
    assert task.name == "plugin_task"
    assert task.evaluate("plugin expected") == 1.0


def test_comparison_reports_generation(tmp_path: Path) -> None:
    """Test console and markdown comparison reports generation."""
    metrics_a = RunMetrics(aggregate_score=80.0, avg_latency=1.0, peak_memory_mb=100.0)
    metrics_b = RunMetrics(aggregate_score=85.0, avg_latency=0.9, peak_memory_mb=90.0)

    detector = RegressionDetector()
    comparison = detector.compare_runs(metrics_a, metrics_b, "Base", "Cand")

    # Console
    console_comp = ComparisonReportGenerator.generate_console_comparison(comparison)
    assert "Aggregate Score" in console_comp

    # Markdown
    md_path = tmp_path / "comp.md"
    md_comp = ComparisonReportGenerator.generate_markdown_comparison(
        comparison, md_path
    )
    assert "# Model Comparison Report" in md_comp
    assert md_path.exists()


def test_cli_commands_execution(tmp_path: Path) -> None:
    """Test subcommands handlers in evaluation/cli.py via argparse Namespace mocks."""
    import argparse

    from evaluation.cli import (
        handle_compare,
        handle_evaluate,
        handle_history,
        handle_report,
        handle_score,
    )

    # 1. Test kihan score
    ns_score = argparse.Namespace(
        response="def add(a, b): return a + b",
        expected="def add",
        method="contains",
        category="feature",
        input="some input",
    )
    handle_score(ns_score)

    # 2. Test kihan evaluate
    ns_eval = argparse.Namespace(
        config=None,
        parallel=1,
        timeout=2.0,
        retries=0,
        checkpoint="dummy.pt",
        run_name="CLITestRun",
        category=None,
        tag=None,
        task=None,
    )
    # Patch default history file so we do not pollute main directory
    import evaluation.cli
    from evaluation.config import SentinelConfig

    SentinelConfig.history_file = str(tmp_path / "cli_history.json")
    evaluation.cli.run_evaluation_flow(SentinelConfig(), run_name="CLI_Baseline")
    evaluation.cli.run_evaluation_flow(SentinelConfig(), run_name="CLI_Candidate")

    handle_evaluate(ns_eval)

    # 3. Test kihan report
    ns_report = argparse.Namespace(run_id=None)
    handle_report(ns_report)

    # 4. Test kihan history
    ns_hist = argparse.Namespace(trend=True)
    handle_history(ns_hist)

    # 5. Test kihan compare
    ns_comp = argparse.Namespace(
        run_a=None, run_b=None, output=str(tmp_path / "comp_out.md")
    )
    handle_compare(ns_comp)
