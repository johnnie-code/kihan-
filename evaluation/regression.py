"""Regression detection and comparison engine for Sentinel."""

from dataclasses import dataclass, field
from pathlib import Path

from evaluation.metrics import RunMetrics


@dataclass
class ComparisonMetricDiff:
    """Represents the difference in a single metric between two runs."""

    val_a: float
    val_b: float
    diff: float
    percent_change: float
    is_regression: bool
    is_improvement: bool


@dataclass
class RunComparison:
    """Detailed comparison between two evaluation runs."""

    run_a_name: str
    run_b_name: str
    score_diff: ComparisonMetricDiff
    latency_diff: ComparisonMetricDiff
    memory_diff: ComparisonMetricDiff
    category_diffs: dict[str, ComparisonMetricDiff] = field(default_factory=dict)
    regressions_detected: list[str] = field(default_factory=list)
    improvements_detected: list[str] = field(default_factory=list)


class RegressionDetector:
    """Detects performance, category, speed, and memory regressions between evaluation runs."""

    def __init__(
        self,
        score_regression_threshold: float = 0.0,  # Any score drop is a regression
        speed_regression_pct_threshold: float = 10.0,  # 10% increase in latency is a regression
        memory_regression_pct_threshold: float = 15.0,  # 15% increase in memory is a regression
    ) -> None:
        self.score_regression_threshold = score_regression_threshold
        self.speed_regression_pct_threshold = speed_regression_pct_threshold
        self.memory_regression_pct_threshold = memory_regression_pct_threshold

    def _compare_metric(
        self,
        val_a: float,
        val_b: float,
        higher_is_better: bool = True,
        pct_threshold: float | None = None,
        absolute_threshold: float | None = None,
    ) -> ComparisonMetricDiff:
        """Helper to compare two metric values."""
        diff = val_b - val_a
        percent_change = 0.0
        if val_a != 0.0:
            percent_change = (diff / val_a) * 100.0

        is_regression = False
        is_improvement = False

        if higher_is_better:
            # Drop in value is negative diff
            if diff < 0.0:
                if (
                    (absolute_threshold is not None and abs(diff) > absolute_threshold)
                    or (
                        pct_threshold is not None
                        and abs(percent_change) > pct_threshold
                    )
                    or (absolute_threshold is None and pct_threshold is None)
                ):
                    is_regression = True
            elif diff > 0.0:
                is_improvement = True
        # Increase in value is positive diff (e.g. higher latency/memory is worse)
        elif diff > 0.0:
            if (
                (absolute_threshold is not None and diff > absolute_threshold)
                or (pct_threshold is not None and percent_change > pct_threshold)
                or (absolute_threshold is None and pct_threshold is None)
            ):
                is_regression = True
        elif diff < 0.0:
            is_improvement = True

        return ComparisonMetricDiff(
            val_a=round(val_a, 4),
            val_b=round(val_b, 4),
            diff=round(diff, 4),
            percent_change=round(percent_change, 2),
            is_regression=is_regression,
            is_improvement=is_improvement,
        )

    def compare_runs(
        self,
        metrics_a: RunMetrics,
        metrics_b: RunMetrics,
        run_a_name: str = "Baseline",
        run_b_name: str = "Candidate",
    ) -> RunComparison:
        """Compares baseline metrics A vs candidate metrics B and identifies regressions/improvements."""
        score_diff = self._compare_metric(
            metrics_a.aggregate_score,
            metrics_b.aggregate_score,
            higher_is_better=True,
            absolute_threshold=self.score_regression_threshold,
        )

        latency_diff = self._compare_metric(
            metrics_a.avg_latency,
            metrics_b.avg_latency,
            higher_is_better=False,
            pct_threshold=self.speed_regression_pct_threshold,
        )

        memory_diff = self._compare_metric(
            metrics_a.peak_memory_mb,
            metrics_b.peak_memory_mb,
            higher_is_better=False,
            pct_threshold=self.memory_regression_pct_threshold,
        )

        # Category differences
        category_diffs = {}
        all_categories = set(metrics_a.category_scores.keys()) | set(
            metrics_b.category_scores.keys()
        )

        for cat in all_categories:
            val_a = metrics_a.category_scores.get(cat, 0.0)
            val_b = metrics_b.category_scores.get(cat, 0.0)
            category_diffs[cat] = self._compare_metric(
                val_a,
                val_b,
                higher_is_better=True,
                absolute_threshold=self.score_regression_threshold,
            )

        # Regressions & Improvements detection list
        regressions = []
        improvements = []

        if score_diff.is_regression:
            regressions.append(
                f"Aggregate Score dropped by {abs(score_diff.diff)} points ({abs(score_diff.percent_change)}%)"
            )
        elif score_diff.is_improvement:
            improvements.append(
                f"Aggregate Score improved by {score_diff.diff} points ({score_diff.percent_change}%)"
            )

        if latency_diff.is_regression:
            regressions.append(
                f"Speed regression: Average latency increased by {latency_diff.diff}s (+{latency_diff.percent_change}%)"
            )
        elif latency_diff.is_improvement:
            improvements.append(
                f"Speed improvement: Average latency decreased by {abs(latency_diff.diff)}s ({latency_diff.percent_change}%)"
            )

        if memory_diff.is_regression:
            regressions.append(
                f"Memory regression: Peak memory footprint increased by {memory_diff.diff} MB (+{memory_diff.percent_change}%)"
            )
        elif memory_diff.is_improvement:
            improvements.append(
                f"Memory improvement: Peak memory footprint decreased by {abs(memory_diff.diff)} MB ({memory_diff.percent_change}%)"
            )

        for cat, cdiff in sorted(category_diffs.items()):
            if cdiff.is_regression:
                regressions.append(
                    f"Category '{cat}' score dropped by {abs(cdiff.diff)}% ({abs(cdiff.percent_change)}%)"
                )
            elif cdiff.is_improvement:
                improvements.append(
                    f"Category '{cat}' score improved by {cdiff.diff}% (+{cdiff.percent_change}%)"
                )

        return RunComparison(
            run_a_name=run_a_name,
            run_b_name=run_b_name,
            score_diff=score_diff,
            latency_diff=latency_diff,
            memory_diff=memory_diff,
            category_diffs=category_diffs,
            regressions_detected=regressions,
            improvements_detected=improvements,
        )


class ComparisonReportGenerator:
    """Generates human-readable console and markdown reports of model comparisons."""

    @staticmethod
    def generate_console_comparison(comparison: RunComparison) -> str:
        """Generates a text comparison table for the console."""
        lines = []
        lines.append("=" * 75)
        lines.append(
            f"             MODEL COMPARISON: {comparison.run_a_name} vs {comparison.run_b_name}"
        )
        lines.append("=" * 75)
        lines.append(
            f"{'Metric':<25} | {comparison.run_a_name:<12} | {comparison.run_b_name:<12} | {'Change':<10} | {'Status':<10}"
        )
        lines.append("-" * 75)

        sd = comparison.score_diff
        status = "PASSED"
        if sd.is_regression:
            status = "REGRESSED"
        elif sd.is_improvement:
            status = "IMPROVED"
        lines.append(
            f"{'Aggregate Score':<25} | {sd.val_a:<12.2f} | {sd.val_b:<12.2f} | {sd.diff:>+10.2f} | {status:<10}"
        )

        ld = comparison.latency_diff
        status = "PASSED"
        if ld.is_regression:
            status = "REGRESSED"
        elif ld.is_improvement:
            status = "IMPROVED"
        lines.append(
            f"{'Avg Latency (sec)':<25} | {ld.val_a:<12.4f} | {ld.val_b:<12.4f} | {ld.diff:>+10.4f} | {status:<10}"
        )

        md = comparison.memory_diff
        status = "PASSED"
        if md.is_regression:
            status = "REGRESSED"
        elif md.is_improvement:
            status = "IMPROVED"
        lines.append(
            f"{'Peak Memory (MB)':<25} | {md.val_a:<12.2f} | {md.val_b:<12.2f} | {md.diff:>+10.2f} | {status:<10}"
        )

        lines.append("-" * 75)
        lines.append("                             CATEGORY BREAKDOWN")
        lines.append("-" * 75)

        for cat, cdiff in sorted(comparison.category_diffs.items()):
            status = "PASSED"
            if cdiff.is_regression:
                status = "REGRESSED"
            elif cdiff.is_improvement:
                status = "IMPROVED"
            lines.append(
                f"{'Category: ' + cat:<25} | {cdiff.val_a:<12.2f} | {cdiff.val_b:<12.2f} | {cdiff.diff:>+10.2f} | {status:<10}"
            )

        lines.append("=" * 75)

        if comparison.regressions_detected:
            lines.append("\n⚠️  REGRESSIONS DETECTED:")
            for reg in comparison.regressions_detected:
                lines.append(f"  - {reg}")
        else:
            lines.append("\n✅ No regressions detected!")

        if comparison.improvements_detected:
            lines.append("\n🚀 IMPROVEMENTS DETECTED:")
            for imp in comparison.improvements_detected:
                lines.append(f"  - {imp}")

        lines.append("=" * 75)
        report_str = "\n".join(lines)
        print(report_str)
        return report_str

    @staticmethod
    def generate_markdown_comparison(
        comparison: RunComparison,
        output_path: str | Path,
    ) -> str:
        """Generates and saves a Markdown comparison report."""
        lines = []
        lines.append(
            f"# Model Comparison Report: `{comparison.run_a_name}` vs `{comparison.run_b_name}`"
        )
        lines.append("")
        lines.append("## High-Level Summary")
        lines.append("")
        lines.append(
            "| Metric | Baseline (`"
            + comparison.run_a_name
            + "`) | Candidate (`"
            + comparison.run_b_name
            + "`) | Absolute Diff | % Change | Status |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

        sd = comparison.score_diff
        s_status = (
            "🔴 Regress"
            if sd.is_regression
            else ("🟢 Improve" if sd.is_improvement else "⚪ No Change")
        )
        lines.append(
            f"| **Aggregate Score** | {sd.val_a:.2f} | {sd.val_b:.2f} | **{sd.diff:+.2f}** | {sd.percent_change:+.2f}% | {s_status} |"
        )

        ld = comparison.latency_diff
        l_status = (
            "🔴 Regress"
            if ld.is_regression
            else ("🟢 Improve" if ld.is_improvement else "⚪ No Change")
        )
        lines.append(
            f"| **Average Latency (s)** | {ld.val_a:.4f} | {ld.val_b:.4f} | **{ld.diff:+.4f}** | {ld.percent_change:+.2f}% | {l_status} |"
        )

        md = comparison.memory_diff
        m_status = (
            "🔴 Regress"
            if md.is_regression
            else ("🟢 Improve" if md.is_improvement else "⚪ No Change")
        )
        lines.append(
            f"| **Peak Memory (MB)** | {md.val_a:.2f} | {md.val_b:.2f} | **{md.diff:+.2f}** | {md.percent_change:+.2f}% | {m_status} |"
        )

        lines.append("")
        lines.append("## Category-Specific Comparison")
        lines.append("")
        lines.append("| Category | Baseline Score | Candidate Score | Diff | Status |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")

        for cat, cdiff in sorted(comparison.category_diffs.items()):
            c_status = (
                "🔴 Regress"
                if cdiff.is_regression
                else ("🟢 Improve" if cdiff.is_improvement else "⚪ No Change")
            )
            lines.append(
                f"| `{cat}` | {cdiff.val_a:.2f}% | {cdiff.val_b:.2f}% | **{cdiff.diff:+.2f}%** | {c_status} |"
            )

        lines.append("")

        if comparison.regressions_detected:
            lines.append("### ⚠️ Regressions Detected")
            for reg in comparison.regressions_detected:
                lines.append(f"- {reg}")
            lines.append("")
        else:
            lines.append("### ✅ No Regressions Detected")
            lines.append("")

        if comparison.improvements_detected:
            lines.append("### 🚀 Improvements Detected")
            for imp in comparison.improvements_detected:
                lines.append(f"- {imp}")
            lines.append("")

        lines.append("---")
        lines.append("*Report generated by Kihan Sentinel Comparison Engine.*")

        md_str = "\n".join(lines)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md_str, encoding="utf-8")

        return md_str
