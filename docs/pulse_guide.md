# Kihan OS — Pulse Runtime & Deployment Engine Guide

Kihan Pulse is the high-performance, mobile-first, zero-dependency execution engine of Kihan OS. It is designed to run language models locally on desktops, laptops, and Android devices (including Termux environments) with peak efficiency.

---

## 1. Architecture Guide

Pulse is structured modularly to separate configuration, hardware optimization, cache acceleration, and client interface layers.

```
                  ┌────────────────────────────────────────┐
                  │               Python SDK               │
                  │              & kihan CLI               │
                  └───────────────────┬────────────────────┘
                                      │
                  ┌───────────────────▼────────────────────┐
                  │            InferenceEngine             │
                  │  (Greedy, Temp, Top-K, Top-P, Stream)  │
                  └─────────┬───────────────────┬──────────┘
                            │                   │
                  ┌─────────▼─────────┐   ┌─────▼──────────┐
                  │      KVCache      │   │  Local Server  │
                  │ (Dynamic Patch)   │   │  (REST API)    │
                  └───────────────────┘   └────────────────┘
                                      │
                  ┌───────────────────▼────────────────────┐
                  │            CortexModel                 │
                  └───────────────────┬────────────────────┘
                                      │
                  ┌───────────────────▼────────────────────┐
                  │            RuntimeManager              │
                  │     (Memory, Resource, Android)        │
                  └────────────────────────────────────────┘
```

### Core Subsystems:
* **Runtime Manager (`inference/runtime.py`)**: Manages device threads, peak memory footprints, low-memory purge callbacks, and physical execution boundaries.
* **Model Loader (`inference/loader.py`)**: Handles memory-efficient model loading by mapping weights directly to devices layer-by-layer and verifying file integrity.
* **KV Cache (`inference/cache.py`)**: Dynamically patches key-value matrix projections during model execution, saving $O(N)$ computation overhead during autoregressive text generation.
* **Inference Engine (`inference/engine.py`)**: Orchestrates advanced decoding decoders (Greedy, Temperature, Top-K, and Nucleus Top-P) with robust streaming mechanics.
* **Android Optimizer (`mobile/android_runtime.py`)**: Optimizes core scaling and power usage specifically for mobile ARM architectures.

---

## 2. Runtime Guide

The `RuntimeManager` handles initialization, threads, and memory ceilings.

### Example: Customizing Threads and Device Settings
```python
from inference.config import RuntimeConfig
from inference.runtime import RuntimeManager

# Setup device configuration
config = RuntimeConfig(
    device="cpu",               # Options: 'cpu', 'cuda', 'mps'
    num_threads=4,              # CPU threads used for execution
    max_memory_gb=2.0,          # Restrict Peak RAM limit to 2GB
    low_memory_mode=True,       # Force aggressive garbage collection
)

with RuntimeManager(config) as runtime:
    print(f"Runtime Active: {runtime.is_active}")
    print(f"Thread Limit: {runtime.config.num_threads}")
```

---

## 3. SDK Guide

The Python SDK exposes a high-level, well-documented model loading and text generation interface.

```python
from inference import Model

# 1. Load model checkpoint onto target device
model = Model.load("checkpoints/model_checkpoint.pt", device="cpu")

# 2. Complete generation
response = model.generate(
    prompt="Write a palindrome function",
    max_new_tokens=64,
    temperature=0.7,
    top_p=0.9,
    stop_sequences=["\n\n"]
)
print("Response:", response)

# 3. Streaming generation
for chunk in model.generate_stream("The quick brown fox", max_new_tokens=32):
    print(chunk["token"], end="", flush=True)
print()
```

---

## 4. Local Deployment Server Guide

The Pulse Local REST API Server is a lightweight, zero-dependency server that exposes OpenAI-compatible streaming endpoints.

### Starting the Server:
```bash
kihan serve --host 127.0.0.1 --port 8080 --model dummy
```

### API Endpoints:

#### 1. GET `/health`
Returns the status of the server.
* **Response**: `{"status": "healthy", "engine": "Kihan Pulse"}`

#### 2. GET `/status`
Returns information on the loaded model and configured hardware resources.
* **Response**:
  ```json
  {
      "active_model": "dummy",
      "loaded_models": ["dummy"],
      "device": "cpu",
      "low_memory_mode": false,
      "threads": 4
  }
  ```

#### 4. POST `/generate`
Autoregressively generates text from a prompt.

* **Payload**:
  ```json
  {
      "prompt": "The capital of France is",
      "max_new_tokens": 16,
      "temperature": 0.0,
      "stream": false
  }
  ```
* **Response**:
  ```json
  {
      "text": " Paris.",
      "stats": {
          "tokens_generated": 4,
          "elapsed_seconds": 0.082,
          "tokens_per_second": 48.78
      }
  }
  ```

---

## 5. CLI Guide

Pulse includes a fully-featured, unified command line interface.

### Available Commands:

```bash
# 1. Show Version
kihan version

# 2. Show Active Device and Status
kihan status

# 3. List Registered Models
kihan models list

# 4. Inspect a Checkpoint
kihan inspect .kihan_models/dummy_checkpoint.pt

# 5. Run Local Text Generation
kihan run "Once upon a time" --max-tokens 32 --temp 0.8

# 6. Start Terminal Interactive Chat
kihan chat --model dummy --temp 0.7

# 7. Start local Server
kihan serve --host 127.0.0.1 --port 8080

# 8. Run Local Hardware & Speed Benchmarks
kihan benchmark --model dummy

# 9. Export Checkpoints
kihan export .kihan_models/dummy_checkpoint.pt model.onnx --format onnx
```

---

## 6. Android Deployment (Termux Compatibility)

Pulse is optimized natively to support deployment inside Termux on Android devices.

* **CPU Core Bindings**: Automatically detects CPU topology and binds execution only to high-performance (big) cores, ignoring background efficient (little) cores.
* **Low-Memory Callbacks**: Registers standard OS signals. If a low memory warning is received, `AndroidRuntimeOptimizer` automatically empties cache and halves context bounds to prevent out-of-memory crashes.
* **Battery Conscious**: Includes an energy-saving thread-scaling mode that drops peak CPU usage, reducing thermal throttling on mobile devices.
