"""Trainer orchestrator for Epic 4 - Forge Training Platform."""

import contextlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from logger.logger import get_logger
from training.callbacks import Callback, CheckpointCallback
from training.config import ForgeConfig
from training.experiment import ExperimentTracker
from training.loss import CausalLMLoss
from training.optimization import build_optimizer, build_scheduler
from training.profiler import Profiler, get_cpu_memory_mb, get_gpu_memory_mb


class Trainer:
    """Industrial-grade training orchestrator for Kihan models.

    Manages training/validation loops, optimizer, scheduler, device placement,
    mixed-precision, gradient accumulation/clipping, callback hooks, profiling,
    experiment tracking, and error recovery/resuming.
    """

    def __init__(
        self,
        model: nn.Module,
        config: ForgeConfig,
        train_dataloader: DataLoader[Any],
        *,
        val_dataloader: DataLoader[Any] | None = None,
        callbacks: list[Callback] | None = None,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        """Initializes the Trainer.

        Args:
            model: PyTorch neural model (CortexModel).
            config: Forge unified configuration.
            train_dataloader: PyTorch DataLoader for training.
            val_dataloader: Optional PyTorch DataLoader for validation.
            callbacks: List of Callback instances.
            tracker: Optional ExperimentTracker for the run.
        """
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.callbacks = callbacks or []
        self.tracker = tracker

        self.logger = get_logger()

        # Set up device
        self._setup_device()

        # Move model to device
        self.model.to(self.device)

        # Set up reproducibility seed
        self._set_seed()

        # Build optimizer and scheduler
        self.optimizer = build_optimizer(self.model, self.config)

        # Calculate total training steps
        self.steps_per_epoch = len(self.train_dataloader)
        self.total_steps = self.steps_per_epoch * self.config.training.epochs
        self.scheduler = build_scheduler(self.optimizer, self.config, self.total_steps)

        # Build loss function
        self.loss_fn = CausalLMLoss(ignore_index=-100)

        # Set up Mixed Precision
        self._setup_precision()

        # State trackers
        self.current_epoch = 0
        self.global_step = 0
        self.metrics: dict[str, float] = {}
        self.should_stop = False

        # Set up profiler
        self.profiler = Profiler()

    def _setup_device(self) -> None:
        """Determines the hardware device automatically or manually."""
        cfg_device = self.config.training.device.lower()
        if cfg_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(cfg_device)
        self.logger.info("Using device: %s", self.device)

    def _set_seed(self) -> None:
        """Sets global seeds for reproducibility."""
        seed = self.config.training.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _setup_precision(self) -> None:
        """Sets up Automatic Mixed Precision (AMP) utilities."""
        mp = self.config.training.mixed_precision.lower()
        device_type = "cuda" if "cuda" in str(self.device) else "cpu"

        self.scaler = None
        self.autocast_context: contextlib.AbstractContextManager[Any]

        if mp == "fp16" and device_type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")
            self.autocast_context = torch.amp.autocast(
                device_type="cuda", dtype=torch.float16
            )
            self.logger.info("Mixed precision enabled: FP16 with GradScaler")
        elif mp == "bf16":
            # BF16 on CPU/GPU requires PyTorch 1.10+
            self.autocast_context = torch.amp.autocast(
                device_type=device_type, dtype=torch.bfloat16
            )
            self.logger.info("Mixed precision enabled: BF16 autocast")
        else:
            self.autocast_context = contextlib.nullcontext()
            self.logger.info("Mixed precision disabled: running in FP32")

    def train(self) -> dict[str, Any]:
        """Runs the entire training and validation protocol."""
        self.logger.info("Starting training loop...")
        self.profiler.start_training()

        # Trigger on_train_begin callbacks
        for callback in self.callbacks:
            callback.on_train_begin(self)

        for epoch in range(self.current_epoch, self.config.training.epochs):
            if self.should_stop:
                break

            self.current_epoch = epoch
            self.profiler.start_epoch()

            # Trigger on_epoch_begin callbacks
            for callback in self.callbacks:
                callback.on_epoch_begin(self, epoch)

            self.model.train()
            epoch_loss = 0.0

            for step, batch in enumerate(self.train_dataloader):
                if self.should_stop:
                    break

                self.global_step += 1
                self.profiler.start_step()

                # Trigger on_step_begin callbacks
                for callback in self.callbacks:
                    callback.on_step_begin(self, self.global_step)

                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                targets = batch["labels"].to(self.device)
                attn_mask = batch["attention_mask"].to(self.device)

                # Autocast context
                with self.autocast_context:
                    logits, _ = self.model(input_ids, mask=attn_mask)
                    loss = self.loss_fn(logits, targets)

                    # Scale down the loss by gradient accumulation steps
                    grad_accum = self.config.training.gradient_accumulation_steps
                    if grad_accum > 1:
                        loss = loss / grad_accum

                # Backpropagation
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Optimizer step with gradient accumulation
                if (step + 1) % self.config.training.gradient_accumulation_steps == 0:
                    if self.scaler is not None:
                        # Unscale before clipping
                        self.scaler.unscale_(self.optimizer)

                        # Gradient clipping
                        if self.config.training.grad_clip is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.config.training.grad_clip
                            )

                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        if self.config.training.grad_clip is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.config.training.grad_clip
                            )
                        self.optimizer.step()

                    self.optimizer.zero_grad()

                    # Learning rate scheduler step
                    if self.scheduler is not None:
                        self.scheduler.step()

                # Metrics tracking
                step_loss = (
                    loss.item() * self.config.training.gradient_accumulation_steps
                )
                epoch_loss += step_loss
                self.metrics["loss"] = step_loss

                # Track CPU and GPU memory
                self.metrics["cpu_memory_mb"] = get_cpu_memory_mb()
                self.metrics["gpu_memory_mb"] = get_gpu_memory_mb()

                # Track steps in profiler
                # Total tokens in step = batch_size * seq_len
                num_tokens = input_ids.numel()
                self.profiler.end_step(num_tokens)

                # Log to tracker
                if self.tracker is not None:
                    self.tracker.log_metrics(self.global_step, epoch, self.metrics)

                # Trigger on_step_end callbacks
                for callback in self.callbacks:
                    callback.on_step_end(self, self.global_step)

            epoch_duration = self.profiler.end_epoch()
            avg_epoch_loss = epoch_loss / max(1, len(self.train_dataloader))
            self.logger.info(
                "Epoch %d Completed | Avg Loss: %.4f | Duration: %.2fs",
                epoch,
                avg_epoch_loss,
                epoch_duration,
            )

            # Run evaluation/validation
            val_metrics = {}
            if self.val_dataloader is not None:
                val_metrics = self.validate()
                self.metrics.update(val_metrics)

                if self.tracker is not None:
                    self.tracker.log_metrics(self.global_step, epoch, self.metrics)

            # Trigger on_epoch_end callbacks
            for callback in self.callbacks:
                callback.on_epoch_end(self, epoch)

        # Trigger on_train_end callbacks
        for callback in self.callbacks:
            callback.on_train_end(self)

        summary = self.profiler.get_summary()
        self.logger.info("Training finished. Summary of performance: %s", summary)

        if self.tracker is not None:
            self.tracker.save_benchmarks(summary)
            self.tracker.save_results(self.metrics)

        return self.metrics

    def validate(self) -> dict[str, float]:
        """Runs the validation/evaluation loop."""
        if self.val_dataloader is None:
            return {}

        self.logger.info("Running validation...")
        self.model.eval()

        # Trigger on_validation_begin
        for callback in self.callbacks:
            callback.on_validation_begin(self)

        total_loss = 0.0
        total_tokens = 0
        total_correct = 0

        with torch.no_grad():
            for batch in self.val_dataloader:
                input_ids = batch["input_ids"].to(self.device)
                targets = batch["labels"].to(self.device)
                attn_mask = batch["attention_mask"].to(self.device)

                with self.autocast_context:
                    logits, _ = self.model(input_ids, mask=attn_mask)
                    loss = self.loss_fn(logits, targets)

                total_loss += loss.item()

                # Accuracy metric calculation (exclude ignored target indices)
                predictions = logits.argmax(dim=-1)
                valid_mask = targets != -100
                correct = (predictions == targets) & valid_mask
                total_correct += correct.sum().item()
                total_tokens += valid_mask.sum().item()

        avg_loss = total_loss / max(1, len(self.val_dataloader))
        accuracy = total_correct / max(1, total_tokens)

        val_metrics = {
            "val_loss": avg_loss,
            "val_accuracy": accuracy,
        }

        self.logger.info(
            "Validation Results | Loss: %.4f | Accuracy: %.2f%%",
            avg_loss,
            accuracy * 100,
        )

        # Trigger on_validation_end
        for callback in self.callbacks:
            callback.on_validation_end(self, val_metrics)

        return val_metrics

    def resume_from_checkpoint(self, filepath: str | Path) -> None:
        """Resumes trainer, model, and optimizer states from a saved checkpoint file.

        Args:
            filepath: Path to the checkpoint .pt file.
        """
        path = Path(filepath)
        if not path.exists():
            msg = f"Checkpoint path does not exist: {path}"
            raise FileNotFoundError(msg)

        self.logger.info("Resuming training from checkpoint: %s", path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        # Load weights
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)

        # Load optimizer
        if "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

        # Load scheduler
        if (
            "scheduler" in checkpoint
            and checkpoint["scheduler"] is not None
            and self.scheduler is not None
        ):
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        # Load scaler
        if (
            "scaler" in checkpoint
            and checkpoint["scaler"] is not None
            and self.scaler is not None
        ):
            self.scaler.load_state_dict(checkpoint["scaler"])

        # Load metadata
        metadata = checkpoint.get("metadata", {})
        extra = metadata.get("extra", {})

        self.current_epoch = extra.get("epoch", 0)
        self.global_step = extra.get("step", 0)
        self.metrics = extra.get("metrics", {})

        best_loss = extra.get("best_loss", float("inf"))
        # Update best_loss on CheckpointCallback if exists
        for callback in self.callbacks:
            if isinstance(callback, CheckpointCallback):
                callback.best_loss = best_loss

        # Load RNG states
        rng_state = extra.get("rng_state", {})
        if "torch" in rng_state:
            torch.set_rng_state(torch.ByteTensor(rng_state["torch"]))
        if "cuda" in rng_state and torch.cuda.is_available() and rng_state["cuda"]:
            # cuda RNG states is a list of ByteTensors
            torch.cuda.set_rng_state_all(
                [torch.ByteTensor(s) for s in rng_state["cuda"]]
            )

        self.logger.info(
            "Resumed successfully at Epoch %d, Global Step %d",
            self.current_epoch,
            self.global_step,
        )
