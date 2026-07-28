"""Callback system and standard training hooks for Forge."""

import contextlib
import time
from pathlib import Path
from typing import Any

import torch


class Callback:
    """Base class for all training callbacks."""

    def on_train_begin(self, _trainer: Any) -> None:
        """Hook called at the start of training."""

    def on_train_end(self, _trainer: Any) -> None:
        """Hook called at the end of training."""

    def on_epoch_begin(self, _trainer: Any, _epoch: int) -> None:
        """Hook called at the start of each epoch."""

    def on_epoch_end(self, _trainer: Any, _epoch: int) -> None:
        """Hook called at the end of each epoch."""

    def on_step_begin(self, _trainer: Any, _step: int) -> None:
        """Hook called at the start of each step."""

    def on_step_end(self, _trainer: Any, _step: int) -> None:
        """Hook called at the end of each step."""

    def on_validation_begin(self, _trainer: Any) -> None:
        """Hook called at the start of validation."""

    def on_validation_end(self, _trainer: Any, _metrics: dict[str, float]) -> None:
        """Hook called at the end of validation."""


class LoggingCallback(Callback):
    """Logs training and evaluation metrics periodically."""

    def __init__(self, log_interval: int = 10) -> None:
        self.log_interval = log_interval
        self.step_start_time = 0.0

    def on_step_begin(self, _trainer: Any, _step: int) -> None:
        self.step_start_time = time.perf_counter()

    def on_step_end(self, trainer: Any, step: int) -> None:
        if step % self.log_interval == 0:
            elapsed = time.perf_counter() - self.step_start_time
            lr = trainer.optimizer.param_groups[0]["lr"]
            loss = trainer.metrics.get("loss", 0.0)

            # Calculate throughput if profiler exists
            throughput_str = ""
            if hasattr(trainer, "profiler") and trainer.profiler is not None:
                # Get current batch size and sequence length
                batch_size = trainer.config.training.batch_size
                seq_len = trainer.config.dataset.max_seq_len
                tokens_per_sec = (batch_size * seq_len) / max(1e-6, elapsed)
                throughput_str = f" | {tokens_per_sec:.1f} tok/s"

            trainer.logger.info(
                "Step %d | Loss: %.4f | LR: %.2e%s | Step Time: %.3fs",
                step,
                loss,
                lr,
                throughput_str,
                elapsed,
            )


class CheckpointCallback(Callback):
    """Handles automatic saving of best and latest checkpoints."""

    def __init__(self, config: Any) -> None:
        self.cfg = config.checkpoint
        self.save_dir = Path(self.cfg.save_dir)
        self.save_best = self.cfg.save_best
        self.keep_last_n = self.cfg.keep_last_n
        self.best_loss = float("inf")

    def on_train_begin(self, _trainer: Any) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, trainer: Any, epoch: int) -> None:
        if (
            trainer.config.checkpoint.save_interval_epochs > 0
            and (epoch + 1) % trainer.config.checkpoint.save_interval_epochs == 0
        ):
            self._save_checkpoint(trainer, f"checkpoint_epoch_{epoch + 1}.pt")

    def on_step_end(self, trainer: Any, step: int) -> None:
        if (
            self.cfg.save_interval_steps is not None
            and step % self.cfg.save_interval_steps == 0
        ):
            self._save_checkpoint(trainer, f"checkpoint_step_{step}.pt")

    def on_validation_end(self, trainer: Any, metrics: dict[str, float]) -> None:
        val_loss = metrics.get("val_loss", float("inf"))
        # Save latest checkpoint
        self._save_checkpoint(trainer, "latest.pt")

        # Save best checkpoint
        if self.save_best and val_loss < self.best_loss:
            trainer.logger.info(
                "Validation loss improved from %.4f to %.4f. Saving best model.",
                self.best_loss,
                val_loss,
            )
            self.best_loss = val_loss
            self._save_checkpoint(trainer, "best.pt")

    def _save_checkpoint(self, trainer: Any, filename: str) -> None:
        filepath = self.save_dir / filename
        trainer.logger.info("Saving checkpoint to %s", filepath)

        extra_metadata = {
            "epoch": trainer.current_epoch,
            "step": trainer.global_step,
            "best_loss": self.best_loss,
            "metrics": trainer.metrics,
            "rng_state": {
                "torch": torch.get_rng_state().tolist(),
                "cuda": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            },
        }

        # Build full checkpoint dict
        checkpoint = {
            "state_dict": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict() if trainer.scheduler else None,
            "scaler": (
                trainer.scaler.state_dict()
                if hasattr(trainer, "scaler") and trainer.scaler
                else None
            ),
            "metadata": {
                "config": trainer.config.to_dict(),
                "extra": extra_metadata,
            },
        }

        torch.save(checkpoint, filepath)
        self._rotate_checkpoints()

    def _rotate_checkpoints(self) -> None:
        """Keeps only the keep_last_n checkpoint files in the save directory."""
        checkpoint_files = []
        for p in self.save_dir.glob("checkpoint_*.pt"):
            stat = p.stat()
            checkpoint_files.append((p, stat.st_mtime))

        checkpoint_files.sort(key=lambda x: x[1])

        if len(checkpoint_files) > self.keep_last_n:
            to_delete = checkpoint_files[: len(checkpoint_files) - self.keep_last_n]
            for p, _ in to_delete:
                with contextlib.suppress(Exception):
                    p.unlink()


class EarlyStoppingCallback(Callback):
    """Stops training early if validation loss does not improve."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        monitor: str = "val_loss",
        restore_best_weights: bool = True,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.restore_best_weights = restore_best_weights

        self.best_loss = float("inf")
        self.patience_counter = 0
        self.best_weights: dict[str, Any] | None = None

    def on_validation_end(self, trainer: Any, metrics: dict[str, float]) -> None:
        metric_value = metrics.get(self.monitor)
        if metric_value is None:
            return

        if metric_value < self.best_loss - self.min_delta:
            self.best_loss = metric_value
            self.patience_counter = 0
            if self.restore_best_weights:
                self.best_weights = {
                    k: v.cpu().clone() for k, v in trainer.model.state_dict().items()
                }
        else:
            self.patience_counter += 1
            trainer.logger.info(
                "Early stopping patience: %d/%d", self.patience_counter, self.patience
            )
            if self.patience_counter >= self.patience:
                trainer.logger.info("Early stopping triggered.")
                trainer.should_stop = True

    def on_train_end(self, trainer: Any) -> None:
        if self.restore_best_weights and self.best_weights is not None:
            trainer.logger.info("Restoring best model weights.")
            trainer.model.load_state_dict(self.best_weights)


class LearningRateMonitor(Callback):
    """Monitors and logs learning rate changes."""

    def on_epoch_end(self, trainer: Any, epoch: int) -> None:
        lr = trainer.optimizer.param_groups[0]["lr"]
        trainer.logger.info("Epoch %d ended | Learning Rate: %.2e", epoch, lr)


class ProgressBarCallback(Callback):
    """Lightweight progress logger for step completion."""

    def on_epoch_begin(self, trainer: Any, epoch: int) -> None:
        trainer.logger.info("=== Epoch %d ===", epoch)

    def on_epoch_end(self, trainer: Any, epoch: int) -> None:
        trainer.logger.info("=== Epoch %d Completed ===", epoch)
