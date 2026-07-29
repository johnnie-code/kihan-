# Sentinel: Kihan's Intelligence Evaluation Platform

Sentinel is Kihan OS's official intelligence evaluation platform. It is responsible for measuring whether Kihan is actually improving across various coding and reasoning capabilities. Every future model trained with Forge must pass through Sentinel before it can be considered a successful checkpoint.

---

## 🏛 Architecture Overview

Sentinel is designed with a completely modular, decoupled, and extensible architecture:

```
                         +-----------------------+
                         |       Forge CLI       |
                         +-----------+-----------+
                                     |
                                     v
                         +-----------------------+
                         |     Sentinel CLI      |
                         +-----------+-----------+
                                     |
           +-------------------------+-------------------------+
           |                         |                         |
           v                         v                         v
+--------------------+    +--------------------+    +--------------------+
|  Benchmark Engine  |    |   Metrics Engine   |    | Regression & Comp  |
| - KihanBench (13)  |    | - Pass / Success % |    | - Run Comparisons  |
| - Custom Plugins   |    | - Latency & Memory |    | - Regression Alerts|
| - Public Adapters  |    | - Weighted Scores  |    | - Markdown Tables  |
+--------------------+    +--------------------+    +--------------------+
           |                         |                         |
           +-------------------------+-------------------------+
                                     |
                                     v
                         +-----------------------+
                         |    History Store      |
                         +-----------------------+
```

1. **Evaluation Framework (`evaluation/`)**: Manages configs, task isolation, and dynamic plugin loading.
2. **KihanBench (`evaluation/benchmarks.py`)**: Defines 13 curated real-world software engineering tasks spanning features, bugfixes, tests, SQL, and algorithms.
3. **Public Adapters (`evaluation/adapters.py`)**: Abstract base classes and skeletons for HumanEval, MBPP, SWE-bench, and LiveCodeBench to keep Sentinel decoupled from specific dataset formats.
4. **Metrics & Scoring (`evaluation/metrics.py`, `evaluation/scoring.py`)**: Computes pass rates, success rates, accuracy, latency, memory usage, and token consumption using customizable weights.
5. **Regression Detection (`evaluation/regression.py`)**: Automatically detects regressions/improvements in score, category scores, execution speed, and peak memory between model checkpoints.
6. **Reports & History (`evaluation/reports.py`, `evaluation/history.py`)**: Stores all historical evaluation runs and generates beautiful Console, JSON, and Markdown reports.

---

## 🚀 Usage Guide

Sentinel is fully integrated into the global `kihan` CLI.

### 1. Evaluate a Checkpoint
Run the standard KihanBench suite against a model checkpoint:
```bash
kihan evaluate --checkpoint path/to/model_checkpoint.pt --run-name candidate_v1
```

You can filter evaluations by category, tag, or specific task:
```bash
kihan evaluate --checkpoint path/to/model_checkpoint.pt --category bugfix
kihan evaluate --checkpoint path/to/model_checkpoint.pt --tag data-structure
```

### 2. Compare Runs & Detect Regressions
Compare a new run against a baseline run from history to identify regressions:
```bash
kihan compare --run_a run_1785273987 --run_b run_1785274006 --output comparison_report.md
```

### 3. Display History and Trend Analysis
List past evaluation runs and display trends over time:
```bash
kihan history --trend
```

### 4. Custom Scoring
Score a single model code output against a set of expected keywords or rules on the fly:
```bash
kihan score --response "def add(a, b): return a + b" --expected "def add,return a + b" --method contains
```

### 5. Profile Sentinel Engine Performance
Sentinel benchmarks its own processing speed, history loading, comparison, and memory footprint:
```bash
kihan benchmark --sentinel
```

---

## 📝 Benchmark Authoring Guide

Sentinel allows developer-authored benchmarks to be added in two ways:

### A. Inline KihanBench Definition
Simply append to the curated defaults in `evaluation/benchmarks.py` using a new `BenchmarkTask`:
```python
self.add_task(
    BenchmarkTask(
        name="my_custom_algorithm",
        category="algorithm",
        input_data="Reverse a string in Python",
        expected_behavior="assert reverse_str('abc') == 'cba'",
        scoring_method="code_execution",
        difficulty="easy",
        tags=["strings"]
    )
)
```

### B. Dynamic External Plugins
Create a plugin file (e.g. `my_plugin.py`) implementing `register_sentinel_plugin`:
```python
# my_plugin.py
def register_sentinel_plugin(manager):
    from evaluation.benchmarks import BenchmarkTask
    task = BenchmarkTask(
        name="external_task",
        category="feature",
        input_data="Write a print statement",
        expected_behavior="print",
        scoring_method="contains",
        difficulty="easy"
    )
    manager.register_benchmark("external_task", task)
```
Load the plugin directly via CLI:
```bash
kihan evaluate --config config.yaml --plugins my_plugin.py
```
