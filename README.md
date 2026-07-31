# Kihan — Mobile-First, Tool-Aware Coding Language Model

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Support](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linter: Ruff](https://img.shields.io/badge/linter-ruff-d7ff00.svg)](https://github.com/astral-sh/ruff)
[![Type Checker: Mypy](https://img.shields.io/badge/types-mypy-blue.svg)](http://mypy-lang.org/)
[![CI Status](https://img.shields.io/badge/CI-passing-success.svg)](#)

Kihan is an open-source, mobile-first, tool-aware coding language model built from scratch in Python. It is designed to run efficiently on resource-constrained devices (such as Android devices) while possessing native reasoning capabilities for interacting with developer tools, compilers, linters, and the local file system.

---

## 📖 Table of Contents
- [Project Vision](#-project-vision)
- [Why Kihan Exists](#-why-kihan-exists)
- [Project Principles](#-project-principles)
- [Architecture Overview](#-architecture-overview)
- [Repository Structure](#-repository-structure)
- [Roadmap](#-roadmap)
- [Installation Instructions](#-installation-instructions)
- [Development Setup](#-development-setup)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🚀 Project Vision

Kihan is **not just another chatbot**. It is designed as an autonomous AI software engineer capable of:
1. **Understanding and Navigating Codebases**: Indexing, understanding file relationships, and resolving symbols.
2. **Executing Actions in Sandbox Environments**: Running compilers, executing linters, managing Git operations, and running test suites.
3. **Running on Edge Devices**: Native optimization for mobile platforms (specifically Android-first optimization) using custom quantization and lightweight transformer designs.

---

## 💡 Why Kihan Exists

Modern software engineering AI models are typically massive, server-bound APIs. They suffer from high latency, require constant internet connectivity, and raise massive data privacy concerns for proprietary codebases.

Kihan is built to solve these challenges:
- **Offline & Private**: Run directly on your local developer machine or mobile device with zero data leakage.
- **Deep Tool Integration**: Unlike generic models that only predict text, Kihan is co-designed with a rich ecosystem of tool integrations (compilers, AST parsers, linters, and testing suites) to provide closed-loop verification of its generated code.
- **Low-Memory footprint**: Re-architected attention layers and custom quantization make professional-grade coding assistance possible on 8GB-16GB RAM devices.

---

## 🎯 Project Principles

- **Mobile First**: Optimized for edge inference, prioritizing low-memory usage and hardware acceleration (e.g., NPU/GPU delegates).
- **Tool Aware**: Built-in support for tool calls to run tests, linters, file operations, and terminal execution.
- **Modular**: Clear boundaries between tokenizer, attention mechanisms, transformer architecture, tool execution wrappers, and evaluation suites.
- **Performance Conscious**: Efficient caching, lightweight attention mechanisms, and custom precision formats.
- **Readable & Pythonic**: Strictly typed Python 3.12+ code adhering to modern formatting and clean software architecture.
- **Testable**: Absolute test coverage for all subsystems to ensure stability during active research and training.
- **Extensible**: Easily register custom developer tools, prompt protocols, and dataset pipelines.

---

## 🏛 Architecture Overview

Kihan uses a modular multi-agent architecture powered by a custom lightweight transformer.

```
                  +-----------------------------------+
                  |        Kihan Agent Engine         |
                  +-----------------+-----------------+
                                    |
            +-----------------------+-----------------------+
            |                                               |
            v                                               v
+-----------------------+                       +-----------------------+
|  Lightweight Model    |                       |      Tool Registry    |
| - Custom Tokenizer    |                       | - Filesystem Access   |
| - GQA Attention       | <-------------------> | - Linter & Compiler   |
| - RoPE Embeddings     |                       | - Testing Runner      |
| - Int8/Int4 Quantized |                       | - Git & Diff Engine   |
+-----------------------+                       +-----------------------+
            ^                                               ^
            |                                               |
            +-----------------------+-----------------------+
                                    |
                                    v
                  +-----------------------------------+
                  |    Mobile/Android Runtime (ONNX/  |
                  |     TFLite/Custom C++ Inference)  |
                  +-----------------------------------+
```

---

## 📁 Repository Structure

```
.
├── .github/                  # GitHub configurations (Workflows, Issue & PR templates)
├── docs/                     # Comprehensive architecture, roadmaps, and APIs
├── configs/                  # Model configurations and hyperparameter definitions
├── datasets/                 # Training dataset preparation and pipeline scripts
├── tokenizer/                # Tokenizer implementation, vocabularies, and training scripts
├── preprocessing/            # Data cleaning, deduplication, and code parsing pipelines
├── embeddings/               # Positional (RoPE) and token embedding layers
├── attention/                # Multi-Query, Grouped-Query, and standard attention blocks
├── transformer/              # Block layer stacks, normalization, and decoder architectures
├── models/                   # Assembled model definitions and configurations
├── training/                 # Distributed pre-training and fine-tuning pipelines
├── inference/                # Low-latency local generation engines (KVCache, sampling)
├── evaluation/               # Code-generation evaluation harnesses (HumanEval, MBPP, etc.)
├── benchmarks/               # Performance profiling and speed/memory metrics
├── quantization/             # Model weight quantization (AWQ, PTQ, QAT, FP8/INT4)
├── tools/                    # Tool integrations (Compiler, Linter, Git, Terminal, Search)
├── memory/                   # Local context retrieve-and-recall (RAG/Project Indexing)
├── agents/                   # Tool-aware execution planners and agents
├── mobile/                   # Android integrations, export runners, and ONNX configurations
├── scripts/                  # Helper utilities for development, downloading, and maintenance
├── tests/                    # Robust unit and integration test suite
├── checkpoints/              # Model weights and checkpoint manifests
└── assets/                   # Images, diagrams, and repository brand assets
```

---

## 🗺 Roadmap

- [ ] **Phase 1: Foundation (Current)** — Directory structure, code formatting, linting, testing pipelines, and developer guidelines.
- [ ] **Phase 2: Data & Tokenizer** — Source code corpus preprocessing, Byte-Pair Encoding (BPE) tokenizer training.
- [ ] **Phase 3: Model Architecture** — Transformer decoders with Rotary Position Embeddings (RoPE), Grouped-Query Attention (GQA), and SwiGLU activations.
- [ ] **Phase 4: Tool-Aware SFT** — Supervised Fine-Tuning datasets for tool calling, function calling, and terminal interaction.
- [x] **Phase 5: Sentinel (The Evaluation Platform)** — Robust evaluation engine measuring model code execution, reasoning quality, regression detection, and history tracking.
- [x] **Phase 6: Pulse (The Runtime & Deployment Engine)** — High-performance, mobile-first local execution engine with KV Cache, sampling, REST API, CLI, and Android-first optimization.
- [x] **Phase 7: Foundation Model Integration & Mobile Optimizations** — Model registry, download manager, custom BPE adapters, memory-efficient loader, and ARM/Android-first runtime optimizations.

---

## 📥 Installation Instructions

### Prerequisites
- **Python 3.12+**
- **pip** (or alternative package manager)
- **virtualenv** / **venv**

### Local Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/user/kihan.git
   cd kihan
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install pre-commit hooks**:
   ```bash
   pre-commit install
   ```

---

## 🛠 Development Setup

We maintain strict code quality standards. Please ensure your development environment is fully integrated with our tooling:

### Tools Configured:
- **Formatter**: `black`
- **Linter & Import Sorter**: `ruff`
- **Static Type Checker**: `mypy`
- **Test Runner**: `pytest`

### Running Linters and Formatting Manually:
```bash
# Run Ruff lint checks
ruff check .

# Run Ruff and auto-fix restorable issues
ruff check . --fix

# Format code with Black
black .

# Run static type checks
mypy .

# Run all unit tests
pytest
```

---

## 🤝 Contributing

We welcome contributions from developers, ML researchers, and performance engineers! Please read our [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) files for detailed instructions on:
- Setting up your dev environment.
- Branching strategies (`feature/...`, `bugfix/...`, `docs/...`).
- Coding style conventions.
- Submitting Pull Requests.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
