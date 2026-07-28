"""Command Line Interface (CLI) for Epic 4 - Forge Training Platform."""

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from cortex.config import CortexConfig
from cortex.model.model import CortexModel
from datasets.engine import DatasetEngine
from logger.logger import get_logger, setup_logging
from tokenizer.tokenizer import CharacterTokenizer
from training.callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    LearningRateMonitor,
    LoggingCallback,
    ProgressBarCallback,
)
from training.config import ForgeConfig
from training.dataset import CollateCausalLM, CortexDataset
from training.experiment import ExperimentTracker
from training.trainer import Trainer


def setup_cli_dataset(
    config: ForgeConfig, tokenizer: CharacterTokenizer
) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
    """Helper to set up the dataloaders from configuration paths."""
    logger = get_logger()
    paths = config.dataset.paths

    if not paths:
        paths = ["."]
        config.dataset.paths = paths
        logger.info(
            "No dataset paths provided; defaulting to scanning current directory '.'"
        )

    engine = DatasetEngine(
        extensions=config.dataset.extensions,
        ignore_patterns=config.dataset.ignore_patterns,
    )

    all_contents: list[str] = []
    for path_str in paths:
        path = Path(path_str)
        if path.exists():
            scan_results = engine.scan(path)
            for file_info in scan_results["files"]:
                if file_info["content"].strip():
                    all_contents.append(file_info["content"])

    if not all_contents:
        logger.warning(
            "No source files found during scan. Using synthetic placeholder dataset for training."
        )
        all_contents = [
            "def hello_world():\n    print('Hello World from Kihan OS!')\n",
            "class KihanModel:\n    def __init__(self):\n        pass\n",
        ]

    num_val = max(1, int(len(all_contents) * config.dataset.val_ratio))
    if len(all_contents) > 2 and num_val < len(all_contents):
        train_contents = all_contents[:-num_val]
        val_contents = all_contents[-num_val:]
    else:
        train_contents = all_contents
        val_contents = all_contents

    train_dataset = CortexDataset(
        train_contents,
        tokenizer,
        max_seq_len=config.dataset.max_seq_len,
        chunk_mode=config.dataset.chunk_mode,
    )

    val_dataset = (
        CortexDataset(
            val_contents,
            tokenizer,
            max_seq_len=config.dataset.max_seq_len,
            chunk_mode=config.dataset.chunk_mode,
        )
        if val_contents
        else None
    )

    collator = CollateCausalLM(pad_token_id=0, ignore_index=-100)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            collate_fn=collator,
        )
        if val_dataset
        else None
    )

    return train_loader, val_loader


def handle_train(args: argparse.Namespace) -> None:
    """Handles the 'kihan train' command."""
    logger = get_logger()
    logger.info("Initializing train subcommand...")

    if args.config:
        config = ForgeConfig.load_from_yaml(args.config)
    else:
        config = ForgeConfig()
        config.model = CortexConfig(
            num_layers=1, hidden_size=64, num_heads=2, vocab_size=128
        )

    tracker = ExperimentTracker(run_name=config.run_name)
    tracker.setup_run_logger()
    tracker.save_config(config)

    tokenizer = CharacterTokenizer()
    tokenizer.build(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n\t :()[]{}='\"_.,;!+-*/%"
    )

    train_loader, val_loader = setup_cli_dataset(config, tokenizer)

    model = CortexModel(config.model)

    callbacks = [
        LoggingCallback(log_interval=config.logging.log_interval),
        CheckpointCallback(config=config),
        LearningRateMonitor(),
        ProgressBarCallback(),
    ]
    if config.early_stopping.enabled:
        callbacks.append(
            EarlyStoppingCallback(
                patience=config.early_stopping.patience,
                min_delta=config.early_stopping.min_delta,
                monitor=config.early_stopping.monitor,
            )
        )

    trainer = Trainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        callbacks=callbacks,
        tracker=tracker,
    )

    trainer.train()


def handle_validate(args: argparse.Namespace) -> None:
    """Handles the 'kihan validate' command."""
    logger = get_logger()
    logger.info("Initializing validate subcommand...")

    if not args.checkpoint:
        logger.error("Error: --checkpoint path is required for validation.")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    metadata = checkpoint.get("metadata", {})
    config_dict = metadata.get("config", {})

    config = ForgeConfig.from_dict(config_dict) if config_dict else ForgeConfig()

    model = CortexModel(config.model)
    model.load_state_dict(checkpoint["state_dict"])

    tokenizer = CharacterTokenizer()
    tokenizer.build(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n\t :()[]{}='\"_.,;!+-*/%"
    )

    _, val_loader = setup_cli_dataset(config, tokenizer)

    if val_loader is None:
        logger.error("No validation dataset available.")
        sys.exit(1)

    trainer = Trainer(
        model=model,
        config=config,
        train_dataloader=val_loader,
        val_dataloader=val_loader,
    )

    results = trainer.validate()
    logger.info("Validation complete. Results: %s", results)


def handle_resume(args: argparse.Namespace) -> None:
    """Handles the 'kihan resume' command."""
    logger = get_logger()
    logger.info("Initializing resume subcommand...")

    if not args.checkpoint:
        logger.error("Error: --checkpoint path is required to resume training.")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = checkpoint.get("metadata", {})
    config_dict = metadata.get("config", {})

    config = ForgeConfig.from_dict(config_dict) if config_dict else ForgeConfig()

    if args.config:
        config = ForgeConfig.load_from_yaml(args.config)

    tracker = ExperimentTracker(run_name=config.run_name)
    tracker.setup_run_logger()

    tokenizer = CharacterTokenizer()
    tokenizer.build(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n\t :()[]{}='\"_.,;!+-*/%"
    )
    train_loader, val_loader = setup_cli_dataset(config, tokenizer)

    model = CortexModel(config.model)

    callbacks = [
        LoggingCallback(log_interval=config.logging.log_interval),
        CheckpointCallback(config=config),
        LearningRateMonitor(),
        ProgressBarCallback(),
    ]

    trainer = Trainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        callbacks=callbacks,
        tracker=tracker,
    )

    trainer.resume_from_checkpoint(checkpoint_path)

    trainer.train()


def handle_benchmark(_args: argparse.Namespace) -> None:
    """Handles the 'kihan benchmark' command."""
    logger = get_logger()
    logger.info("Initializing benchmark subcommand...")

    config = ForgeConfig()
    config.model = CortexConfig(
        num_layers=1, hidden_size=64, num_heads=2, vocab_size=128
    )
    config.training.epochs = 1
    config.training.batch_size = 4

    tokenizer = CharacterTokenizer()
    tokenizer.build("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\n")

    train_loader, _ = setup_cli_dataset(config, tokenizer)
    model = CortexModel(config.model)

    trainer = Trainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
    )

    logger.info("Running speed/throughput benchmark for 1 epoch...")
    trainer.train()

    summary = trainer.profiler.get_summary()
    logger.info("Benchmark complete!")
    logger.info("Throughput: %.2f tokens/sec", summary["throughput_tokens_per_sec"])
    logger.info("Average step time: %.4f sec", summary["avg_step_time_sec"])


def handle_profile(_args: argparse.Namespace) -> None:
    """Handles the 'kihan profile' command."""
    logger = get_logger()
    logger.info("Initializing profile subcommand...")

    config = ForgeConfig()
    config.model = CortexConfig(
        num_layers=2, hidden_size=128, num_heads=4, vocab_size=256
    )
    model = CortexModel(config.model)

    logger.info("Profiling Model parameters and memory footprints:")
    logger.info("Total Parameters: %d", model.get_parameter_count())
    logger.info("Trainable Parameters: %d", model.get_trainable_parameter_count())

    x = torch.randint(0, 100, (2, 32))
    start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

    if start and end:
        start.record()
        logits, _ = model(x)
        loss = logits.sum()
        loss.backward()
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end)
        logger.info("Forward+Backward GPU step execution time: %.2f ms", elapsed)
    else:
        import time

        start_time = time.perf_counter()
        logits, _ = model(x)
        loss = logits.sum()
        loss.backward()
        elapsed = (time.perf_counter() - start_time) * 1000.0
        logger.info("Forward+Backward CPU step execution time: %.2f ms", elapsed)


def handle_checkpoint(args: argparse.Namespace) -> None:
    """Handles the 'kihan checkpoint' command."""
    logger = get_logger()
    if not args.checkpoint:
        logger.error("Error: --checkpoint path is required.")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error("Checkpoint file not found: %s", checkpoint_path)
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = checkpoint.get("metadata", {})
    extra = metadata.get("extra", {})

    logger.info("=== Checkpoint Details ===")
    logger.info("Path: %s", checkpoint_path)
    logger.info("Kihan training version: 1.0.0")
    logger.info("Epoch: %s", extra.get("epoch", "N/A"))
    logger.info("Step: %s", extra.get("step", "N/A"))
    logger.info("Best loss achieved: %s", extra.get("best_loss", "N/A"))
    logger.info("Last step metrics: %s", extra.get("metrics", "N/A"))


def main() -> None:
    """Main entrypoint for Kihan CLI."""
    setup_logging(level="INFO")

    parser = argparse.ArgumentParser(
        description="Kihan Forge: Industrial-grade training command line interface."
    )
    subparsers = parser.add_subparsers(dest="command", help="Forge CLI commands")

    train_parser = subparsers.add_parser("train", help="Train a Kihan neural model")
    train_parser.add_argument("--config", type=str, help="Path to config.yaml file")

    validate_parser = subparsers.add_parser(
        "validate", help="Validate a model checkpoint"
    )
    validate_parser.add_argument("--config", type=str, help="Path to config.yaml file")
    validate_parser.add_argument(
        "--checkpoint", type=str, help="Path to checkpoint file"
    )

    resume_parser = subparsers.add_parser(
        "resume", help="Resume training from checkpoint"
    )
    resume_parser.add_argument("--config", type=str, help="Path to config.yaml file")
    resume_parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to checkpoint file"
    )

    subparsers.add_parser(
        "benchmark", help="Benchmark model throughput and training speed"
    )

    subparsers.add_parser("profile", help="Profile parameters, hardware, and latency")

    checkpoint_parser = subparsers.add_parser(
        "checkpoint", help="Inspect model checkpoint file"
    )
    checkpoint_parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to checkpoint file"
    )

    args = parser.parse_args()

    if args.command == "train":
        handle_train(args)
    elif args.command == "validate":
        handle_validate(args)
    elif args.command == "resume":
        handle_resume(args)
    elif args.command == "benchmark":
        handle_benchmark(args)
    elif args.command == "profile":
        handle_profile(args)
    elif args.command == "checkpoint":
        handle_checkpoint(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
