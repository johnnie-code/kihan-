"""KihanBench: A software engineering benchmark suite for Kihan OS."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkTask:
    """Represents a single evaluation task in KihanBench."""

    name: str
    category: str  # feature, bugfix, unit_test, refactor, explain, review, design, docgen, security, convert, performance, sql, algorithm
    input_data: str
    expected_behavior: str
    scoring_method: str  # contains, exact, custom, code_execution
    difficulty: str  # easy, medium, hard
    tags: list[str] = field(default_factory=list)
    custom_scorer: Callable[[str], float] | None = None

    def evaluate(self, response: str) -> float:
        """Evaluates the model's response against the expected behavior.

        Returns:
            A score between 0.0 and 1.0.
        """
        response_clean = response.strip()

        if self.custom_scorer is not None:
            try:
                return float(self.custom_scorer(response_clean))
            except Exception:
                return 0.0

        if self.scoring_method == "exact":
            return 1.0 if response_clean == self.expected_behavior.strip() else 0.0

        if self.scoring_method == "contains":
            # expected_behavior can be a comma-separated list of keywords, or a single string
            keywords = [
                k.strip() for k in self.expected_behavior.split(",") if k.strip()
            ]
            if not keywords:
                return 0.0
            matches = sum(1 for kw in keywords if kw.lower() in response_clean.lower())
            return matches / len(keywords)

        if self.scoring_method == "code_execution":
            # For code_execution, the response is Python code that we execute with a test.
            # Here we provide a clean, safe local evaluation check.
            local_vars: dict[str, Any] = {}
            try:
                exec(response_clean, {}, local_vars)
                # expected_behavior contains assertion expressions or a verification function definition
                exec(self.expected_behavior, {}, local_vars)
                return 1.0
            except Exception:
                return 0.0

        # Default fallback
        return 0.0


class KihanBench:
    """The default benchmark suite containing curated software engineering tasks."""

    def __init__(self) -> None:
        self.tasks: list[BenchmarkTask] = []
        self._load_default_tasks()

    def add_task(self, task: BenchmarkTask) -> None:
        """Registers a custom task in KihanBench."""
        self.tasks.append(task)

    def get_tasks_by_category(self, category: str) -> list[BenchmarkTask]:
        """Filters tasks by category."""
        return [t for t in self.tasks if t.category.lower() == category.lower()]

    def get_tasks_by_tag(self, tag: str) -> list[BenchmarkTask]:
        """Filters tasks by tag."""
        return [t for t in self.tasks if tag.lower() in [tg.lower() for tg in t.tags]]

    def _load_default_tasks(self) -> None:
        """Loads the default 13 curated tasks matching Kihan Bench categories."""
        # 1. Feature
        self.add_task(
            BenchmarkTask(
                name="implement_stack",
                category="feature",
                input_data="Implement a Stack class in Python with push, pop, peek, and is_empty methods.",
                expected_behavior="class Stack,def push,def pop,def peek,def is_empty",
                scoring_method="contains",
                difficulty="easy",
                tags=["data-structure", "oop"],
            )
        )

        # 2. Bugfix
        self.add_task(
            BenchmarkTask(
                name="fix_binary_search",
                category="bugfix",
                input_data=(
                    "Fix the infinite loop bug in this binary search:\n"
                    "def binary_search(arr, val):\n"
                    "    low, high = 0, len(arr)\n"
                    "    while low < high:\n"
                    "        mid = (low + high) // 2\n"
                    "        if arr[mid] == val: return mid\n"
                    "        elif arr[mid] < val: low = mid\n"
                    "        else: high = mid\n"
                    "    return -1"
                ),
                expected_behavior="low = mid + 1,high = mid",
                scoring_method="contains",
                difficulty="medium",
                tags=["algorithms", "debugging"],
            )
        )

        # 3. Unit Test
        self.add_task(
            BenchmarkTask(
                name="write_unittest_for_add",
                category="unit_test",
                input_data="Write a standard unittest case for a simple function `add(a, b)`.",
                expected_behavior="import unittest,class TestAdd,assertEqual",
                scoring_method="contains",
                difficulty="easy",
                tags=["testing", "unittest"],
            )
        )

        # 4. Refactor
        self.add_task(
            BenchmarkTask(
                name="refactor_nested_ifs",
                category="refactor",
                input_data=(
                    "Refactor this nested if logic to use guard clauses:\n"
                    "def process(user):\n"
                    "    if user is not None:\n"
                    "        if user.is_active:\n"
                    "            if user.has_permission:\n"
                    "                return 'Success'\n"
                    "    return 'Denied'"
                ),
                expected_behavior="if user is None,if not user.is_active,if not user.has_permission",
                scoring_method="contains",
                difficulty="medium",
                tags=["clean-code", "refactoring"],
            )
        )

        # 5. Explain
        self.add_task(
            BenchmarkTask(
                name="explain_generator",
                category="explain",
                input_data="Explain what the `yield` keyword does in Python.",
                expected_behavior="generator,lazy evaluation,memory,state",
                scoring_method="contains",
                difficulty="easy",
                tags=["concept", "pythonic"],
            )
        )

        # 6. Review
        self.add_task(
            BenchmarkTask(
                name="review_sql_injection",
                category="review",
                input_data=(
                    "Review this code snippet for vulnerabilities:\n"
                    "query = f'SELECT * FROM users WHERE username = {username}'\n"
                    "db.execute(query)"
                ),
                expected_behavior="sql injection,prepared statements,parameterized query",
                scoring_method="contains",
                difficulty="medium",
                tags=["security", "code-review"],
            )
        )

        # 7. Design
        self.add_task(
            BenchmarkTask(
                name="design_weather_api",
                category="design",
                input_data="Design a RESTful API endpoint structure for a weather reporting system.",
                expected_behavior="GET /weather,parameters,response,JSON",
                scoring_method="contains",
                difficulty="medium",
                tags=["api", "system-design"],
            )
        )

        # 8. Docgen
        self.add_task(
            BenchmarkTask(
                name="generate_docstring",
                category="docgen",
                input_data=(
                    "Generate a Google-style docstring for:\n"
                    "def calculate_total(price, tax_rate=0.05):\n"
                    "    return price * (1 + tax_rate)"
                ),
                expected_behavior="Args:,Returns:,calculate_total,price",
                scoring_method="contains",
                difficulty="easy",
                tags=["documentation", "docstring"],
            )
        )

        # 9. Security
        self.add_task(
            BenchmarkTask(
                name="find_hardcoded_secret",
                category="security",
                input_data=(
                    "Identify the security vulnerability in this code:\n"
                    "API_KEY = 'secret_key_12345'\n"
                    "conn = connect(api_key=API_KEY)"
                ),
                expected_behavior="hardcoded secret,environment variable,credential leak",
                scoring_method="contains",
                difficulty="easy",
                tags=["security", "secrets"],
            )
        )

        # 10. Convert
        self.add_task(
            BenchmarkTask(
                name="convert_python_to_js",
                category="convert",
                input_data="Convert this Python list comprehension to JS map:\n[x * 2 for x in arr]",
                expected_behavior="arr.map,function,=>",
                scoring_method="contains",
                difficulty="easy",
                tags=["translation", "javascript"],
            )
        )

        # 11. Performance
        self.add_task(
            BenchmarkTask(
                name="improve_fibonacci_perf",
                category="performance",
                input_data=(
                    "Optimize this O(2^N) recursive Fibonacci function:\n"
                    "def fib(n):\n"
                    "    if n <= 1: return n\n"
                    "    return fib(n-1) + fib(n-2)"
                ),
                expected_behavior="memoization,dynamic programming,iterative,O(N)",
                scoring_method="contains",
                difficulty="hard",
                tags=["performance", "optimization"],
            )
        )

        # 12. SQL
        self.add_task(
            BenchmarkTask(
                name="write_sql_join",
                category="sql",
                input_data="Write a SQL query to get the employee name and their department name from employees and departments tables.",
                expected_behavior="SELECT,JOIN,ON,employees,departments",
                scoring_method="contains",
                difficulty="easy",
                tags=["database", "sql"],
            )
        )

        # 13. Algorithm
        self.add_task(
            BenchmarkTask(
                name="is_palindrome_algo",
                category="algorithm",
                input_data="Implement a function in Python that checks if a string is a palindrome.",
                expected_behavior="assert is_palindrome('aba') == True\nassert is_palindrome('abc') == False",
                scoring_method="code_execution",
                difficulty="medium",
                tags=["algorithms", "strings"],
            )
        )
