"""Report generation engine for Kihan Sentinel."""

import json
from pathlib import Path
from typing import Any

from evaluation.metrics import RunMetrics


class ReportGenerator:
    """Generates evaluation reports in multiple formats (Console, JSON, Markdown)."""

    @staticmethod
    def generate_console_report(
        metrics: RunMetrics,
        run_name: str,
        checkpoint_path: str,
    ) -> str:
        """Generates a beautiful console-friendly text report.

        Args:
            metrics: The calculated run metrics.
            run_name: Unique identifier/name of the evaluation run.
            checkpoint_path: Path of the evaluated checkpoint.
        """
        lines = []
        lines.append("=" * 65)
        lines.append(f"             KIHAN SENTINEL EVALUATION REPORT ({run_name})")
        lines.append("=" * 65)
        lines.append(f"Checkpoint:       {checkpoint_path}")
        lines.append(f"Total Tasks:      {metrics.total_tasks}")
        lines.append(f"Execution Time:   {metrics.total_execution_time:.2f} seconds")
        lines.append(f"Peak Memory:      {metrics.peak_memory_mb:.2f} MB")
        lines.append("-" * 65)
        lines.append("                             METRICS SUMMARY")
        lines.append("-" * 65)
        lines.append(f"Aggregate Score:  {metrics.aggregate_score:>6.2f} / 100")
        lines.append(f"Accuracy:         {metrics.accuracy:>6.2f} %")
        lines.append(
            f"Pass Rate:        {metrics.pass_rate:>6.2f} %  ({metrics.passed_tasks} / {metrics.total_tasks})"
        )
        lines.append(
            f"Success Rate:     {metrics.success_rate:>6.2f} %  ({metrics.passed_tasks - metrics.failed_tasks} / {metrics.total_tasks})"
        )
        lines.append(
            f"Failure Rate:     {metrics.failure_rate:>6.2f} %  ({metrics.failed_tasks} / {metrics.total_tasks})"
        )
        lines.append(f"Avg Latency:      {metrics.avg_latency:>6.4f} sec / task")
        lines.append(f"Total Tokens:     {metrics.total_token_usage:>6d}")
        lines.append("-" * 65)
        lines.append("                           CATEGORY BREAKDOWN")
        lines.append("-" * 65)
        lines.append(f"{'Category':<25} | {'Score (%)':<15}")
        lines.append("-" * 65)
        for cat, score in sorted(metrics.category_scores.items()):
            lines.append(f"{cat:<25} | {score:>10.2f} %")
        lines.append("=" * 65)

        report_str = "\n".join(lines)
        print(report_str)
        return report_str

    @staticmethod
    def generate_json_report(
        metrics: RunMetrics,
        run_name: str,
        checkpoint_path: str,
        output_path: str | Path,
    ) -> dict[str, Any]:
        """Generates and writes a machine-readable JSON report.

        Args:
            metrics: Calculated run metrics.
            run_name: Run identifier.
            checkpoint_path: Evaluated checkpoint path.
            output_path: Output file destination.
        """
        report_data = {
            "run_name": run_name,
            "checkpoint_path": str(checkpoint_path),
            "summary": {
                "total_tasks": metrics.total_tasks,
                "passed_tasks": metrics.passed_tasks,
                "failed_tasks": metrics.failed_tasks,
                "execution_time_seconds": metrics.total_execution_time,
                "peak_memory_mb": metrics.peak_memory_mb,
            },
            "metrics": metrics.to_dict(),
        }

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=4)

        return report_data

    @staticmethod
    def generate_markdown_report(
        metrics: RunMetrics,
        run_name: str,
        checkpoint_path: str,
        output_path: str | Path,
    ) -> str:
        """Generates and writes a beautiful human-readable Markdown report.

        Args:
            metrics: Calculated run metrics.
            run_name: Run identifier.
            checkpoint_path: Evaluated checkpoint path.
            output_path: Output file destination.
        """
        lines = []
        lines.append(f"# Sentinel Evaluation Report — `{run_name}`")
        lines.append("")
        lines.append(f"- **Evaluated Checkpoint:** `{checkpoint_path}`")
        lines.append(f"- **Total Tasks Run:** `{metrics.total_tasks}`")
        lines.append(
            f"- **Total Execution Time:** `{metrics.total_execution_time:.2f} seconds`"
        )
        lines.append(f"- **Peak Memory Footprint:** `{metrics.peak_memory_mb:.2f} MB`")
        lines.append("")
        lines.append("## High-Level Metrics")
        lines.append("")
        lines.append("| Metric | Value | Details |")
        lines.append("| :--- | :--- | :--- |")
        lines.append(
            f"| **Aggregate Score** | **{metrics.aggregate_score:.2f} / 100** | Weighted overall benchmark score |"
        )
        lines.append(
            f"| **Accuracy** | {metrics.accuracy:.2f}% | Simple average score |"
        )
        lines.append(
            f"| **Pass Rate** | {metrics.pass_rate:.2f}% | {metrics.passed_tasks} of {metrics.total_tasks} passed (>0 score) |"
        )
        lines.append(
            f"| **Success Rate** | {metrics.success_rate:.2f}% | Perfect matches (=1.0 score) |"
        )
        lines.append(
            f"| **Failure Rate** | {metrics.failure_rate:.2f}% | {metrics.failed_tasks} of {metrics.total_tasks} failed |"
        )
        lines.append(
            f"| **Average Latency** | {metrics.avg_latency:.4f}s | Per-task execution time |"
        )
        lines.append(
            f"| **Total Token Usage** | {metrics.total_token_usage} | Tokens consumed during run |"
        )
        lines.append("")
        lines.append("## Category-Specific Breakdown")
        lines.append("")
        lines.append("| Category | Average Score |")
        lines.append("| :--- | :--- |")
        for cat, score in sorted(metrics.category_scores.items()):
            lines.append(f"| `{cat}` | **{score:.2f}%** |")
        lines.append("")
        lines.append("---")
        lines.append("*Report generated by Kihan Sentinel Evaluation Platform.*")

        md_str = "\n".join(lines)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md_str, encoding="utf-8")

        return md_str
