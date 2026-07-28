"""Unit tests for Cortex utilities including Checkpoints, Inspector, Profiler, and Validator."""

import tempfile
from pathlib import Path

import pytest
import torch

from cortex.benchmark.benchmark import run_scaling_benchmark
from cortex.checkpoint.checkpoint import load_checkpoint, save_checkpoint
from cortex.config import CortexConfig
from cortex.exceptions import CortexValidationError
from cortex.inspection.inspector import ModelInspector
from cortex.model.model import CortexModel
from cortex.profiling.profiler import profile_forward_pass
from cortex.validation.validator import validate_model_integrity


def test_checkpoint_save_and_load() -> None:
    """Verifies that save_checkpoint and load_checkpoint correctly serialize and load weights and configs."""
    config = CortexConfig(num_layers=1, hidden_size=16, num_heads=2, vocab_size=50)
    model = CortexModel(config)

    # Store initial weights to compare later
    initial_embeddings_weight = model.embeddings.token_embeddings.weight.clone()

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "cortex_test.pt"

        # Save model
        save_checkpoint(
            model, checkpoint_path, extra_metadata={"epoch": 10, "loss": 0.42}
        )
        assert checkpoint_path.exists()

        # Load model back
        loaded_model, metadata = load_checkpoint(checkpoint_path)

        # Verify metadata
        assert metadata["epoch"] == 10
        assert metadata["loss"] == 0.42
        assert metadata["version"] == "1.0.0"

        # Verify weight equality
        loaded_embeddings_weight = loaded_model.embeddings.token_embeddings.weight
        assert torch.allclose(initial_embeddings_weight, loaded_embeddings_weight)

        # Verify configuration loaded correctly
        assert loaded_model.config.vocab_size == 50
        assert loaded_model.config.hidden_size == 16


def test_model_inspector() -> None:
    """Verifies ModelInspector metric calculations and mobile compatibility ratings."""
    config = CortexConfig(num_layers=2, hidden_size=32, num_heads=2, vocab_size=100)
    model = CortexModel(config)

    inspector = ModelInspector(model)
    summary = inspector.get_summary(batch_size=1, seq_len=128)

    assert summary["layer_count"] == 2
    assert summary["total_parameters"] > 0
    assert summary["weights_memory_mb"] > 0
    assert summary["approximate_flops_per_token"] > 0
    assert summary["android_compatibility_rating"] in [
        "Excellent",
        "Good",
        "Moderate",
        "Poor",
    ]

    # Verify print_report runs without error
    inspector.print_report()


def test_profiler_and_benchmark() -> None:
    """Tests forward pass profiling and scaling benchmark utilities."""
    config = CortexConfig(num_layers=1, hidden_size=16, num_heads=2, vocab_size=50)
    model = CortexModel(config)

    # Profile forward pass
    stats = profile_forward_pass(
        model, batch_size=1, seq_len=32, num_warmups=2, num_runs=5
    )
    assert "mean_ms" in stats
    assert "min_ms" in stats
    assert stats["throughput_tokens_per_sec"] > 0

    # Run benchmark scaling combinations
    bench_results = run_scaling_benchmark(
        config=config, batch_sizes=[1], seq_lengths=[16, 32]
    )
    assert len(bench_results) == 2
    assert bench_results[0]["batch_size"] == 1
    assert bench_results[0]["seq_len"] == 16
    assert bench_results[1]["seq_len"] == 32


def test_validator_and_integrity_checks() -> None:
    """Tests automated validator functions under valid and faulty model parameters."""
    config = CortexConfig(num_layers=2, hidden_size=32, num_heads=2, vocab_size=100)
    model = CortexModel(config)

    # Under valid state
    results = validate_model_integrity(model)
    assert all(results.values())

    # Put a NaN in a parameter to trigger validation failure
    with torch.no_grad():
        model.embeddings.token_embeddings.weight[0, 0] = float("nan")

    with pytest.raises(CortexValidationError, match="NaN detected"):
        validate_model_integrity(model)
