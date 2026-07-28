"""Unit and integration tests for Epic 4 - Forge Training Platform."""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from cortex.config import CortexConfig
from cortex.model.model import CortexModel
from logger.logger import get_logger
from tokenizer.tokenizer import CharacterTokenizer
from training.callbacks import (
    Callback,
    CheckpointCallback,
    EarlyStoppingCallback,
    LearningRateMonitor,
    LoggingCallback,
    ProgressBarCallback,
)
from training.config import ForgeConfig
from training.dataset import CollateCausalLM, CortexDataset
from training.experiment import ExperimentTracker
from training.loss import CausalLMLoss
from training.optimization import build_optimizer, build_scheduler, get_optimizer_params
from training.profiler import Profiler, get_cpu_memory_mb, get_gpu_memory_mb
from training.trainer import Trainer
from utils.helpers import ConfigError


def test_forge_config_validation_and_serialization(tmp_path: Path) -> None:
    """Tests ForgeConfig validation, serialization to dict, and YAML saving/loading."""
    config = ForgeConfig()
    config.validate()

    # Test bad paths in dataset config
    config.dataset.paths = "not_a_list"  # type: ignore[assignment]
    with pytest.raises(ConfigError, match="dataset.paths must be a list of strings"):
        config.validate()

    # Restore and test val_ratio validation
    config.dataset.paths = []
    config.dataset.val_ratio = 1.5
    with pytest.raises(ConfigError, match="dataset.val_ratio must be between"):
        config.validate()

    # Restore and test optimizer lr validation
    config.dataset.val_ratio = 0.1
    config.optimizer.lr = -1.0
    with pytest.raises(ConfigError, match="optimizer.lr must be a positive float"):
        config.validate()

    # Restore and test serialization
    config.optimizer.lr = 1e-4
    serialized = config.to_dict()
    assert serialized["run_name"] == "forge_run"
    assert serialized["optimizer"]["lr"] == 1e-4

    # Save and Load YAML
    yaml_path = tmp_path / "forge_config.yaml"
    config.save_to_yaml(yaml_path)
    assert yaml_path.exists()

    loaded = ForgeConfig.load_from_yaml(yaml_path)
    assert loaded.optimizer.lr == 1e-4


def test_causal_lm_loss() -> None:
    """Tests CausalLMLoss calculations, padding masks, and label smoothing."""
    loss_fn = CausalLMLoss(ignore_index=-100, label_smoothing=0.1)

    # (batch_size=2, seq_len=3, vocab_size=5)
    logits = torch.randn(2, 3, 5)
    targets = torch.tensor([[1, 2, -100], [0, 3, 4]])

    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert not torch.isnan(loss)

    # Test with custom mask
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    loss_masked = loss_fn(logits, targets, mask=mask)
    assert not torch.isnan(loss_masked)


def test_optimizer_parameter_grouping() -> None:
    """Tests that biases and norms are successfully excluded from weight decay."""
    config = CortexConfig(num_layers=1, hidden_size=16, num_heads=2, vocab_size=32)
    model = CortexModel(config)

    groups = get_optimizer_params(model, weight_decay=0.01)
    assert len(groups) == 2

    decay_group = groups[0]
    no_decay_group = groups[1]

    assert decay_group["weight_decay"] == 0.01
    assert no_decay_group["weight_decay"] == 0.0


def test_optimizer_and_scheduler_builders() -> None:
    """Tests AdamW and SGD construction, along with learning rate schedulers."""
    model = torch.nn.Linear(10, 2)
    config = ForgeConfig()

    # Test SGD
    config.optimizer.type = "sgd"
    opt_sgd = build_optimizer(model, config)
    assert isinstance(opt_sgd, torch.optim.SGD)

    # Test AdamW
    config.optimizer.type = "adamw"
    opt_adamw = build_optimizer(model, config)
    assert isinstance(opt_adamw, torch.optim.AdamW)

    # Test build_scheduler (Cosine)
    config.scheduler.type = "cosine"
    config.scheduler.warmup_steps = 10
    config.scheduler.min_lr_ratio = 0.1
    sched = build_scheduler(opt_adamw, config, num_training_steps=100)

    # Warmup
    sched.step()
    assert opt_adamw.param_groups[0]["lr"] > 0.0


def test_cortex_dataset_and_dynamic_padding() -> None:
    """Tests tokenization, chunking, and dynamic dynamic padding collators."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("abcdefghijklmnopqrstuvwxyz")

    texts = ["hello", "world", "abc"]
    dataset_chunk = CortexDataset(texts, tokenizer, max_seq_len=4, chunk_mode=True)
    assert len(dataset_chunk) > 0

    dataset_doc = CortexDataset(texts, tokenizer, max_seq_len=4, chunk_mode=False)
    assert len(dataset_doc) == 3

    collator = CollateCausalLM(pad_token_id=0, ignore_index=-100)
    loader = DataLoader(dataset_doc, batch_size=2, collate_fn=collator)

    batch = next(iter(loader))
    assert "input_ids" in batch
    assert "labels" in batch
    assert "attention_mask" in batch

    assert batch["input_ids"].shape == batch["labels"].shape


def test_profiler_and_memory() -> None:
    """Tests physical CPU and GPU memory estimators and the Profiler class."""
    cpu_mem = get_cpu_memory_mb()
    assert cpu_mem >= 0.0

    gpu_mem = get_gpu_memory_mb()
    assert gpu_mem >= 0.0

    profiler = Profiler()
    profiler.start_training()
    profiler.start_epoch()
    profiler.start_step()
    profiler.end_step(num_tokens=100)
    profiler.end_epoch()

    summary = profiler.get_summary()
    assert summary["total_steps"] == 1
    assert summary["throughput_tokens_per_sec"] > 0.0


def test_callbacks_hooks() -> None:
    """Tests callback hook registrations and custom implementations."""

    class CustomCallback(Callback):
        def __init__(self) -> None:
            self.triggered = False

        def on_train_begin(self, _trainer: Any) -> None:
            self.triggered = True

    cb = CustomCallback()
    assert not cb.triggered
    cb.on_train_begin(None)
    assert cb.triggered


def test_early_stopping_callback() -> None:
    """Tests early stopping triggering and weight restoration."""

    class DummyTrainer:
        def __init__(self) -> None:
            self.model = torch.nn.Linear(2, 2)
            self.logger = get_logger()
            self.should_stop = False

    trainer = DummyTrainer()
    cb = EarlyStoppingCallback(patience=2, min_delta=1e-4, restore_best_weights=True)

    # Initial best loss
    cb.on_validation_end(trainer, {"val_loss": 0.5})
    assert cb.best_loss == 0.5
    assert cb.patience_counter == 0

    # No improvement
    cb.on_validation_end(trainer, {"val_loss": 0.51})
    assert cb.patience_counter == 1
    assert not trainer.should_stop

    # No improvement again (triggers early stopping)
    cb.on_validation_end(trainer, {"val_loss": 0.52})
    assert cb.patience_counter == 2
    assert trainer.should_stop


def test_trainer_integration(tmp_path: Path) -> None:
    """Tests the full Trainer training loop, AMP, and saving/loading/resuming checkpoints."""
    config = ForgeConfig()
    config.model = CortexConfig(
        num_layers=1, hidden_size=16, num_heads=2, vocab_size=32
    )
    config.training.epochs = 2
    config.training.batch_size = 2
    config.checkpoint.save_dir = str(tmp_path / "checkpoints")

    tokenizer = CharacterTokenizer()
    tokenizer.build("abcdefghijklmnopqrstuvwxyz")

    # Synthetic text dataset
    texts = ["abcde", "fghij", "klmno"]
    train_dataset = CortexDataset(texts, tokenizer, max_seq_len=8)
    collator = CollateCausalLM(pad_token_id=0, ignore_index=-100)
    train_loader = DataLoader(train_dataset, batch_size=2, collate_fn=collator)

    model = CortexModel(config.model)

    tracker = ExperimentTracker(run_name="test_run", base_dir=tmp_path / "runs")

    # Set up standard callbacks
    callbacks = [
        LoggingCallback(log_interval=1),
        CheckpointCallback(config=config),
        LearningRateMonitor(),
        ProgressBarCallback(),
    ]

    trainer = Trainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
        val_dataloader=train_loader,  # Validate using train loader for simplicity
        callbacks=callbacks,
        tracker=tracker,
    )

    # Run full training
    metrics = trainer.train()
    assert "loss" in metrics
    assert "val_loss" in metrics

    # Verify checkpoint saving
    checkpoint_dir = Path(config.checkpoint.save_dir)
    assert (checkpoint_dir / "latest.pt").exists()
    assert (checkpoint_dir / "best.pt").exists()

    # Test resuming from checkpoint
    new_model = CortexModel(config.model)
    new_trainer = Trainer(
        model=new_model,
        config=config,
        train_dataloader=train_loader,
        val_dataloader=train_loader,
        callbacks=[CheckpointCallback(config=config)],
    )

    new_trainer.resume_from_checkpoint(checkpoint_dir / "latest.pt")
    assert new_trainer.global_step == trainer.global_step
    assert new_trainer.current_epoch == trainer.current_epoch
