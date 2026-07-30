# Kihan OS — Foundation Model Integration Guide

This guide documents the design and loading mechanisms of foundation models integrated inside Kihan OS (specifically Epic 7).

---

## 1. Candidate Selection

The chosen candidate for integration is **Qwen2.5-Coder** (0.5B to 1.5B parameters) because:
- **Open-weight** permissive license (Apache 2.0).
- **Extremely lightweight** memory requirements (<1.5 GB).
- High execution performance on CPU/ARM edge platforms.
- Perfect suitability for continuous pretraining and mobile environments.

---

## 2. Architecture & Components

Kihan's model integration layer is composed of three decoupled core layers:

```
               +--------------------------------------+
               |            ModelRegistry             |
               +-------------------+------------------+
                                   |
           +-----------------------+----------------------+
           |                                              |
           v                                              v
+----------------------+                       +----------------------+
| BPETokenizerAdapter  |                       |     ModelAdapter     |
| (Pure Python BPE)    |                       | (Weight Converter)   |
+----------------------+                       +----------------------+
```

### 1. Model Registry (`models/registry.py`)
Central manager storing parameters, identifiers, and configuration mappings for all registered models. It exposes:
- `registry.load("<model_name>")` to fetch, download, verify, adapt, and return models dynamically.

### 2. Model Adapter (`models/adapter.py`)
Converts huggingface parameters and state-dict keys into the research-grade Kihan `CortexModel` decoder architecture.

### 3. BPE Tokenizer Adapter (`tokenizer/adapter.py`)
A zero-dependency, pure Python custom BPE tokenizer that decodes/encodes subwords without importing HuggingFace tokenizers, sentencepiece, or tiktoken.

---

## 3. Usage Examples

### 1. Loading and Generation with SDK
```python
from models.registry import registry

# Loads weights, adapts configs, sets up correct tokenizer
model = registry.load("qwen2.5-coder")

# Run text generation
response = model.generate("def is_prime(n):", max_new_tokens=32)
print(response)
```

### 2. CLI Model Management
```bash
# List registered models
kihan models list

# Inspect model capabilities
kihan models info qwen2.5-coder

# Benchmark model speed
kihan models benchmark qwen2.5-coder
```
