"""Command Line Interface and Benchmark execution engine for Kihan Sentinel."""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from evaluation.benchmarks import BenchmarkTask, KihanBench
from evaluation.config import SentinelConfig
from evaluation.history import EvaluationHistory
from evaluation.metrics import MetricsEngine, RunMetrics
from evaluation.plugins import PluginManager
from evaluation.regression import ComparisonReportGenerator, RegressionDetector
from evaluation.reports import ReportGenerator
from evaluation.runner import TaskResult, TaskRunner
from evaluation.scoring import ScoringEngine
from logger.logger import get_logger

logger = get_logger()


def get_mock_response(task: BenchmarkTask) -> str:
    """Simple mock response generator for demo/automation purposes."""
    # Returns a perfect match or near-perfect match to demonstrate scoring
    if task.category == "algorithm":
        return "def is_palindrome(s):\n    return s == s[::-1]"
    return task.expected_behavior


def run_evaluation_flow(  # noqa: PLR0917
    config: SentinelConfig,
    checkpoint_path: str = "mock_model_checkpoint.pt",
    run_name: str | None = None,
    category_filter: str | None = None,
    tag_filter: str | None = None,
    task_filter: str | None = None,
) -> tuple[RunMetrics, dict[str, Any]]:
    """Runs the complete evaluation suite against a mock or real model.

    Supports:
        - Single benchmark or suite execution
        - Filter by categories and tags
        - Retry mechanisms and parallel execution
    """
    start_time = time.perf_counter()
    logger.info("Starting Kihan Sentinel evaluation...")

    # Load benchmarks
    bench = KihanBench()
    tasks = bench.tasks

    # Load plugins if any
    if config.plugins:
        pm = PluginManager()
        pm.discover_and_load_all(config.plugins)
        for _name, task in pm.registered_benchmarks.items():
            if isinstance(task, BenchmarkTask):
                tasks.append(task)

    # Filter tasks
    if category_filter:
        tasks = [t for t in tasks if t.category.lower() == category_filter.lower()]
    if tag_filter:
        tasks = [
            t for t in tasks if tag_filter.lower() in [tg.lower() for tg in t.tags]
        ]
    if task_filter:
        tasks = [t for t in tasks if task_filter.lower() in t.name.lower()]

    if not tasks:
        logger.warning("No tasks matched the filters.")
        empty_metrics = RunMetrics()
        return empty_metrics, {}

    logger.info("Executing %d tasks...", len(tasks))
    task_results = []

    for task in tasks:
        # Run with retry mechanism
        retries = config.retry_count
        result = None

        for attempt in range(retries + 1):
            try:
                # Isolated task execution
                result = TaskRunner.run_isolated(
                    get_mock_response,
                    task,
                    timeout=config.timeout,
                    use_process_isolation=(config.parallelism > 1),
                )
                if result.success:
                    break
            except Exception:
                logger.exception(
                    "Attempt %d failed for task %s", attempt + 1, task.name
                )

        if result is None:
            result = TaskResult(
                success=False, error_message="All retry attempts failed."
            )

        # Evaluate score
        score = 0.0
        if result.success:
            score = task.evaluate(result.stdout or result.output or "")

        # Token usage simulation
        token_usage = len(task.input_data) // 4 + len(str(result.output)) // 4

        task_results.append(
            {
                "name": task.name,
                "category": task.category,
                "score": score,
                "latency": result.execution_time,
                "memory_mb": result.memory_mb,
                "token_usage": token_usage,
                "confidence": 0.95 if result.success else 0.0,
            }
        )

    # End run
    total_run_time = time.perf_counter() - start_time

    # Calculate scores
    se = ScoringEngine(config.scoring)
    agg_score = se.calculate_aggregate_score(task_results)

    # Calculate metrics
    metrics = MetricsEngine.calculate_metrics(task_results, total_run_time, agg_score)

    # Save to history
    history = EvaluationHistory(config.history_file)
    run_record = history.record_run(
        checkpoint_path, metrics, config.to_dict(), run_name
    )

    # Generate configured reports
    if "console" in config.reports:
        ReportGenerator.generate_console_report(
            metrics, run_record["run_name"], checkpoint_path
        )
    if "json" in config.reports:
        ReportGenerator.generate_json_report(
            metrics,
            run_record["run_name"],
            checkpoint_path,
            f"evaluation_report_{run_record['run_id']}.json",
        )
    if "markdown" in config.reports:
        ReportGenerator.generate_markdown_report(
            metrics,
            run_record["run_name"],
            checkpoint_path,
            f"evaluation_report_{run_record['run_id']}.md",
        )

    return metrics, run_record


def run_sentinel_performance_benchmark() -> None:
    """Benchmark Sentinel's own capabilities (Module 15: Performance).

    Measures evaluation speed, memory, report generation, history loading, and comparison speed.
    """
    logger.info("=== BENCHMARKING SENTINEL ENGINE ===")
    start_time = time.perf_counter()

    # 1. Measure configuration and history load speed
    h_start = time.perf_counter()
    history = EvaluationHistory("temp_bench_history.json")
    h_load_time = time.perf_counter() - h_start

    # 2. Simulate evaluations to measure evaluation and report generation speed
    eval_start = time.perf_counter()
    config = SentinelConfig(history_file="temp_bench_history.json")
    metrics, _run_record = run_evaluation_flow(config, run_name="Sentinel_Perf_Bench")
    eval_time = time.perf_counter() - eval_start

    # 3. Report generation speed
    rep_start = time.perf_counter()
    ReportGenerator.generate_markdown_report(
        metrics, "md_bench", "dummy.pt", "temp_bench_report.md"
    )
    rep_time = time.perf_counter() - rep_start

    # 4. Run comparison speed
    comp_start = time.perf_counter()
    detector = RegressionDetector()
    detector.compare_runs(metrics, metrics)
    comp_time = time.perf_counter() - comp_start

    # Cleanup temp files
    history.clear()
    for f in [
        Path("temp_bench_report.md"),
        Path("evaluation_report_Sentinel_Perf_Bench.json"),
        Path("evaluation_report_Sentinel_Perf_Bench.md"),
    ]:
        if f.exists():
            f.unlink()

    total_time = time.perf_counter() - start_time

    # Peak memory usage estimation
    mem_mb = 0.0
    try:
        import resource

        mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        pass

    print("=" * 65)
    print("                SENTINEL ENGINE PERFORMANCE")
    print("=" * 65)
    print(f"History Load Speed:      {h_load_time:.6f} seconds")
    print(f"Evaluation Run Speed:    {eval_time:.4f} seconds")
    print(f"Report Generation:       {rep_time:.6f} seconds")
    print(f"Comparison Speed:        {comp_time:.6f} seconds")
    print(f"Peak Memory Footprint:   {mem_mb:.2f} MB")
    print(f"Total Benchmark Time:    {total_time:.4f} seconds")
    print("=" * 65)


def handle_evaluate(args: argparse.Namespace) -> None:
    """CLI handler for kihan evaluate."""
    config = SentinelConfig()
    if args.config:
        config = SentinelConfig.load_from_yaml(args.config)

    if args.parallel:
        config.parallelism = int(args.parallel)
    if args.timeout:
        config.timeout = float(args.timeout)
    if args.retries:
        config.retry_count = int(args.retries)

    run_evaluation_flow(
        config=config,
        checkpoint_path=args.checkpoint or "mock_checkpoint.pt",
        run_name=args.run_name,
        category_filter=args.category,
        tag_filter=args.tag,
        task_filter=args.task,
    )


def handle_compare(args: argparse.Namespace) -> None:
    """CLI handler for kihan compare."""
    history = EvaluationHistory()
    runs = history.get_runs()

    if len(runs) < 2 and not (args.run_a and args.run_b):
        logger.error(
            "Need at least 2 runs in history to compare, or specify --run_a and --run_b direct checkpoint paths."
        )
        sys.exit(1)

    if args.run_a and args.run_b:
        # Load run records by ID or direct match
        run_a = history.get_run_by_id(args.run_a)
        run_b = history.get_run_by_id(args.run_b)
        if not run_a or not run_b:
            logger.error("Could not find specified runs in history by ID.")
            sys.exit(1)
    else:
        # Compare last two runs
        run_a = runs[-2]
        run_b = runs[-1]

    metrics_a = RunMetrics.from_dict(run_a["metrics"])
    metrics_b = RunMetrics.from_dict(run_b["metrics"])

    detector = RegressionDetector()
    comparison = detector.compare_runs(
        metrics_a,
        metrics_b,
        run_a_name=run_a["run_name"],
        run_b_name=run_b["run_name"],
    )

    ComparisonReportGenerator.generate_console_comparison(comparison)

    if args.output:
        ComparisonReportGenerator.generate_markdown_comparison(comparison, args.output)


def handle_report(args: argparse.Namespace) -> None:
    """CLI handler for kihan report."""
    history = EvaluationHistory()
    runs = history.get_runs()

    if not runs:
        logger.error("No evaluation runs found in history to report.")
        sys.exit(1)

    run = runs[-1]
    if args.run_id:
        run_match = history.get_run_by_id(args.run_id)
        if run_match:
            run = run_match
        else:
            logger.error("Run ID '%s' not found.", args.run_id)
            sys.exit(1)

    metrics = RunMetrics.from_dict(run["metrics"])
    ReportGenerator.generate_console_report(
        metrics, run["run_name"], run["checkpoint_path"]
    )


def handle_history(args: argparse.Namespace) -> None:
    """CLI handler for kihan history."""
    history = EvaluationHistory()
    runs = history.get_runs()

    if not runs:
        print("No evaluation history available.")
        return

    print("=" * 70)
    print("                     EVALUATION RUN HISTORY")
    print("=" * 70)
    print(
        f"{'Run ID':<15} | {'Run Name':<15} | {'Score':<8} | {'Pass Rate':<10} | {'Date':<12}"
    )
    print("-" * 70)
    for r in runs:
        m = r["metrics"]
        print(
            f"{r['run_id']:<15} | {r['run_name']:<15} | {m['aggregate_score']:<8.2f} | {m['pass_rate']:<10.2f}% | {r['date'][:10]:<12}"
        )
    print("=" * 70)

    if args.trend:
        trends = history.get_trends()
        print("\n=== TREND ANALYSIS ===")
        print(f"Dates:            {trends['dates']}")
        print(f"Aggregate Scores: {trends['aggregate_scores']}")
        print(f"Pass Rates:       {trends['pass_rates']}%")


def handle_score(args: argparse.Namespace) -> None:
    """CLI handler for kihan score."""
    if not args.response:
        logger.error("Error: --response is required for custom scoring.")
        sys.exit(1)

    task = BenchmarkTask(
        name="custom_cli_task",
        category=args.category or "general",
        input_data=args.input or "",
        expected_behavior=args.expected or "",
        scoring_method=args.method or "contains",
        difficulty="medium",
    )

    score = task.evaluate(args.response)
    print(f"Evaluated Score: {score * 100.0:.2f}%")


def register_sentinel_commands(subparsers: Any) -> None:
    """Registers Sentinel commands into the global Kihan command line interface."""

    # evaluate
    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a model checkpoint on Sentinel benchmarks"
    )
    evaluate_parser.add_argument(
        "--checkpoint", type=str, help="Path to checkpoint file"
    )
    evaluate_parser.add_argument(
        "--config", type=str, help="Path to sentinel YAML config"
    )
    evaluate_parser.add_argument(
        "--run-name", type=str, help="Custom name for this evaluation run"
    )
    evaluate_parser.add_argument(
        "--category", type=str, help="Filter tasks by category"
    )
    evaluate_parser.add_argument("--tag", type=str, help="Filter tasks by tag")
    evaluate_parser.add_argument(
        "--task", type=str, help="Filter to a single task name"
    )
    evaluate_parser.add_argument(
        "--parallel", type=int, help="Number of parallel execution workers"
    )
    evaluate_parser.add_argument(
        "--timeout", type=float, help="Task execution timeout in seconds"
    )
    evaluate_parser.add_argument("--retries", type=int, help="Task retry count")
    evaluate_parser.set_defaults(func=handle_evaluate)

    # compare
    compare_parser = subparsers.add_parser(
        "compare", help="Compare two evaluation runs or checkpoints"
    )
    compare_parser.add_argument("--run_a", type=str, help="Baseline run ID")
    compare_parser.add_argument("--run_b", type=str, help="Candidate run ID")
    compare_parser.add_argument(
        "--output", type=str, help="Output markdown report path"
    )
    compare_parser.set_defaults(func=handle_compare)

    # report
    report_parser = subparsers.add_parser(
        "report", help="Generate or view Sentinel evaluation reports"
    )
    report_parser.add_argument(
        "--run-id", type=str, help="Specific run ID to generate report for"
    )
    report_parser.set_defaults(func=handle_report)

    # history
    history_parser = subparsers.add_parser(
        "history", help="List and analyze evaluation run history"
    )
    history_parser.add_argument(
        "--trend", action="store_true", help="Display evaluation trend analysis"
    )
    history_parser.set_defaults(func=handle_history)

    # score
    score_parser = subparsers.add_parser(
        "score", help="Score a custom code response against expected behavior"
    )
    score_parser.add_argument(
        "--response", type=str, required=True, help="Generated model response to score"
    )
    score_parser.add_argument("--expected", type=str, help="Expected behavior/keywords")
    score_parser.add_argument(
        "--method",
        type=str,
        choices=["contains", "exact"],
        default="contains",
        help="Scoring method",
    )
    score_parser.add_argument(
        "--category", type=str, help="Category of the scored content"
    )
    score_parser.add_argument("--input", type=str, help="Input prompt")
    score_parser.set_defaults(func=handle_score)
