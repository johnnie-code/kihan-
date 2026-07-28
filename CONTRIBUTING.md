# Contributing to Kihan

Thank you for your interest in contributing to Kihan! We are building a mobile-first, tool-aware coding language model from scratch, and we appreciate your help in making it a reality.

To ensure a productive and collaborative environment, please review the following guidelines before you start contributing.

---

## 🛠 Repository Setup

To get started with development, follow these steps:

1. **Fork and Clone**: Fork the Kihan repository on GitHub and clone your fork locally:
   ```bash
   git clone https://github.com/your-username/kihan.git
   cd kihan
   ```

2. **Python Environment**: Set up a virtual environment (Python 3.12+ is required):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**: Install the project's development dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Pre-Commit Hooks**: Ensure that code is checked automatically on every commit:
   ```bash
   pre-commit install
   ```

---

## 🎨 Coding Standards

We maintain a high level of code quality and consistency across our codebase. All Python code must satisfy:

- **Style & Formatting**: Code must be formatted with `black`.
- **Linting**: No warnings or errors from `ruff`. Unused imports, bad naming, and other stylistic issues should be fixed.
- **Type Safety**: Strictly annotate all function signatures and run `mypy .` to ensure correct static typing.
- **Testing**: Every new feature or bug fix must include appropriate unit or integration tests under the `tests/` directory. All tests must pass with `pytest`.

---

## 🌿 Branch Naming

Use descriptive branch names with a clear prefix indicating the type of change. Good branch names look like this:

- **Features**: `feature/add-grouped-query-attention` or `feature/filesystem-tool`
- **Bug Fixes**: `bugfix/fix-kv-cache-leak` or `bugfix/resolve-mypy-errors`
- **Documentation**: `docs/update-architecture-design`
- **Refactoring**: `refactor/clean-tokenizer-pipeline`
- **Continuous Integration**: `ci/add-lint-workflow`

---

## 💬 Commit Conventions

We follow clean and descriptive git commit message conventions. Commit titles should be concise (50 characters or fewer) and use the imperative mood.

**Format**:
```
<type>(<scope>): <subject>

<body>
```

**Types**:
- `feat`: A new feature
- `fix`: A bug fix
- `docs`: Documentation changes
- `style`: Formatting, missing semi-colons, etc. (no code changes)
- `refactor`: Refactoring production code
- `test`: Adding or correcting tests
- `chore`: Updating build tasks, package dependencies, etc.

**Example**:
```
feat(attention): implement grouped-query attention block

- Add GroupedQueryAttention class under attention/
- Implement caching support for decoding phase
- Write pytest tests verifying tensor shapes
```

---

## 🔄 Pull Request Process

1. **Keep PRs Small**: Aim to submit focused PRs that solve a single problem or implement a single feature. Small PRs are easier to review and merge quickly.
2. **Rebase regularly**: Ensure your branch is updated with the latest changes from `main` to avoid merge conflicts.
3. **Verify Your Work**: Run `ruff check .`, `black .`, `mypy .`, and `pytest` locally before opening your PR.
4. **Fill Out the PR Template**: Be descriptive! Explain *what* was changed, *why* it was changed, and *how* you tested your changes.
5. **CI Approval**: Ensure all GitHub Action workflow checks (formatting, linting, tests) pass on your Pull Request.

---

## 👀 Code Review Expectations

- **Constructive & Kind**: Code reviews should be constructive and respectful. We're all here to learn and build great software together.
- **Approval Requirements**: At least one maintainer review and approval is required before a PR can be merged into `main`.
- **Address Feedback**: Respond to reviewer comments directly and push updates as needed.

Thank you for helping us build the future of localized, tool-aware coding models!
