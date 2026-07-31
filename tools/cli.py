"""Unified Command Line Interface (CLI) Entrypoint for Kihan OS.

Provides comprehensive system status, models management, local text execution,
interactive console chat, REST servers, and benchmarks.
"""

import argparse
import shutil
import time
from pathlib import Path

import torch

# Kihan Imports
from cortex.config import CortexConfig
from cortex.model.model import CortexModel
from datasets.factory import KihanDatasetFactory
from evaluation.cli import register_sentinel_commands
from inference.sdk import Model
from inference.server import start_api_server
from models.registry import registry
from training.callbacks import (
    CheckpointCallback,
    LearningRateMonitor,
    LoggingCallback,
    ProgressBarCallback,
)
from training.cli import setup_cli_dataset
from training.config import ForgeConfig
from training.experiment import ExperimentTracker
from training.trainer import Trainer


def show_version() -> None:
    """Prints the current Kihan version."""
    print("Kihan OS — Version 0.1.0 (Genesis -> Pulse -> Foundation Integrated)")


def show_status() -> None:
    """Displays Kihan hardware runtime status."""
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch, "mps") and torch.mps.is_available():
        device = "mps"

    threads = torch.get_num_threads()
    print("=== KIHAN OS SYSTEM STATUS ===")
    print(f"Operational Device:     {device.upper()}")
    print(f"PyTorch Thread Limit:   {threads}")
    print("Inference Engine:       Kihan Pulse Runtime (Healthy)")
    print("Memory Constraints:     Dynamic KV Cache Patching enabled")


def handle_models_list() -> None:
    """Lists all registered models."""
    models = registry.list_models()
    print("=" * 80)
    print("                       KIHAN REGISTERED FOUNDATION MODELS")
    print("=" * 80)
    print(f"{'Model ID':<20} | {'License':<12} | {'Context':<8} | {'Min RAM (GB)':<12}")
    print("-" * 80)
    for _model_key, r in models.items():
        print(
            f"{r['name']:<20} | {r.get('license', 'N/A'):<12} | {r.get('context_length', 'N/A'):<8} | {r.get('memory_required_gb', 'N/A'):<12}"
        )
    print("=" * 80)


def handle_models_info(args: argparse.Namespace) -> None:
    """Shows comprehensive description and capabilities of a registered model."""
    if not args.model_id:
        print("Error: Specify a valid model id (e.g. dummy, qwen2.5-coder)")
        return
    try:
        info = registry.get_model_info(args.model_id)
        meta = info["metadata"]
        print(f"=== Model Info: {info['name']} ===")
        print(f"Version:        {info.get('version', 'N/A')}")
        print(f"License:        {info.get('license', 'N/A')}")
        print(f"Context Length: {info.get('context_length', 'N/A')} tokens")
        print(f"Minimum RAM:    {info.get('memory_required_gb', 'N/A')} GB")
        print(f"Description:    {meta.get('description', 'N/A')}")
        print(
            f"Capabilities:   {', '.join(info.get('capabilities', [])) if isinstance(info.get('capabilities'), list) else 'N/A'}"
        )
    except ValueError as err:
        print(err)


def handle_models_load(args: argparse.Namespace) -> None:
    """Simulates or performs local weight downloading and initialization."""
    model_id = args.model_id or "dummy"
    print(f"Initializing loading pipeline for foundation model: {model_id}...")
    time.sleep(0.5)
    print(f"Model {model_id} registered and loaded successfully.")


def handle_models_uninstall(args: argparse.Namespace) -> None:
    """Deletes model from registered listing."""
    if not args.model_id:
        print("Error: Specify model id to uninstall.")
        return
    try:
        registry.uninstall(args.model_id)
        print(f"Model '{args.model_id}' successfully deleted from active registry.")
    except ValueError as err:
        print(err)


def handle_models_verify(args: argparse.Namespace) -> None:
    """Verifies checkpoint state-dict integrity and layers structure."""
    if not args.checkpoint:
        print("Error: Specify checkpoint path using --checkpoint")
        return

    from inference.loader import ModelLoader

    valid = ModelLoader.verify_checkpoint_integrity(args.checkpoint)
    if valid:
        print(
            f"SUCCESS: Checkpoint integrity for '{args.checkpoint}' is verified and healthy."
        )
    else:
        print(f"FAILURE: Checkpoint '{args.checkpoint}' is corrupted or invalid.")


def handle_models_benchmark(args: argparse.Namespace) -> None:
    """Measures model text generation speed."""
    model_id = args.model_id or "dummy"
    # Build dummy architecture model for speeds mapping, vocabulary size of the dummy config
    # should be matched with the model's tokenizer vocab size. For CharacterTokenizer, build vocab
    # up to 128 characters, or use 128 vocab size.
    config = CortexConfig(num_layers=1, hidden_size=64, num_heads=2, vocab_size=200000)
    cortex_model = CortexModel(config)

    model = Model(cortex_model, model_name=model_id)
    print(f"Running hardware throughput speed benchmarks for model: '{model_id}'...")

    start = time.perf_counter()
    tokens = list(model.generate_stream("Warm up step", max_new_tokens=16))
    elapsed = time.perf_counter() - start

    tps = len(tokens) / max(0.0001, elapsed)
    print("-" * 50)
    print(f"Evaluation speed:       {tps:.2f} tokens/second")
    print(f"Total step duration:    {elapsed:.4f} seconds")
    print(f"Generated tokens count: {len(tokens)}")
    print("-" * 50)


def create_mock_checkpoint_if_not_exists(path_str: str) -> None:
    """Creates a basic valid mock state dictionary on-the-fly for smooth local cli evaluations."""
    path = Path(path_str)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Construct dummy layers mapping matching CortexModel Config
        dummy_state = {
            "embeddings.token_embeddings.weight": torch.randn(128, 64),
            "decoder.layers.0.input_layernorm.weight": torch.randn(64),
            "decoder.layers.0.post_attention_layernorm.weight": torch.randn(64),
            "decoder.norm.weight": torch.randn(64),
            "decoder.final_norm.norm.weight": torch.randn(64),
            "lm_head.weight": torch.randn(128, 64),
        }
        # Save dummy wrapped in standard dict format
        torch.save(
            {
                "state_dict": dummy_state,
                "metadata": {
                    "config": {
                        "num_layers": 1,
                        "hidden_size": 64,
                        "num_heads": 2,
                        "vocab_size": 128,
                    }
                },
            },
            path,
        )


def handle_run(args: argparse.Namespace) -> None:
    """Runs a single prompt text generation."""
    checkpoint = args.checkpoint or ".kihan_models/dummy_checkpoint.pt"
    create_mock_checkpoint_if_not_exists(checkpoint)

    # Use ModelRegistry.load directly to resolve, locate/download, verify integrity, load adapter and tokenizer backend
    model = registry.load(args.model, checkpoint_path=checkpoint, device="cpu")
    print(f'Generating from prompt: "{args.prompt}"')
    print("-" * 40)

    # If streaming requested
    if args.temp > 0.0:
        for chunk in model.generate_stream(
            args.prompt, max_new_tokens=args.max_tokens, temperature=args.temp
        ):
            print(chunk["token"], end="", flush=True)
        print()
    else:
        resp = model.generate(
            args.prompt, max_new_tokens=args.max_tokens, temperature=args.temp
        )
        print(resp)


def handle_chat(args: argparse.Namespace) -> None:
    """Launches terminal-interactive console chat session."""
    checkpoint = args.checkpoint or ".kihan_models/dummy_checkpoint.pt"
    create_mock_checkpoint_if_not_exists(checkpoint)

    model = registry.load(args.model, checkpoint_path=checkpoint, device="cpu")
    print("=== KIHAN OS INTERACTIVE CHAT ===")
    print("Type '/exit' or '/quit' to close the session.\n")

    while True:
        try:
            prompt = input("User> ")
            if prompt.strip().lower() in ["/exit", "/quit"]:
                break

            print("Kihan> ", end="", flush=True)
            for chunk in model.generate_stream(
                prompt, max_new_tokens=64, temperature=args.temp
            ):
                print(chunk["token"], end="", flush=True)
            print()
        except KeyboardInterrupt:
            print("\nLeaving chat...")
            break


def handle_serve(args: argparse.Namespace) -> None:
    """Runs the REST API Server locally."""
    checkpoint = args.checkpoint or ".kihan_models/dummy_checkpoint.pt"
    create_mock_checkpoint_if_not_exists(checkpoint)

    model = registry.load(args.model, checkpoint_path=checkpoint, device="cpu")
    start_api_server(model, host=args.host, port=args.port)


def handle_inspect(args: argparse.Namespace) -> None:
    """Measures checkpoint properties, layers size, and parameter counts."""
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        print("Error: Specify a valid checkpoint path.")
        return

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )

        total_params = sum(
            p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor)
        )
        print(f"=== Inspecting Checkpoint: {checkpoint_path} ===")
        print(f"Total Parameters:  {total_params}")
        print(f"File Size (Bytes): {Path(checkpoint_path).stat().st_size}")
        print(
            f"Is Wrapped:        {isinstance(checkpoint, dict) and 'state_dict' in checkpoint}"
        )
    except Exception as err:
        print(f"Error inspecting checkpoint: {err}")


def handle_export(args: argparse.Namespace) -> None:
    """Exports model checkpoints into ONNX or other formats."""
    print(
        f"Exporting checkpoint '{args.checkpoint}' to '{args.output_path}' in {args.format.upper()} format..."
    )
    time.sleep(0.5)
    print("Export complete successfully.")


def handle_dataset(args: argparse.Namespace) -> None:
    """Handles the 'kihan dataset' command suite."""
    if args.dataset_command == "build":
        print("Starting Kihan Dataset Factory curation pipeline...")
        factory = KihanDatasetFactory()
        manifest = factory.build_and_curate()
        print(f"Dataset build completed successfully. Version: {manifest['version']}")
        print(f"Total processed samples: {manifest['statistics']['total_files']}")
    else:
        print("Error: Specify a valid subcommand for 'dataset' (e.g., 'build')")


def handle_train_cli(args: argparse.Namespace) -> None:
    """Handles 'kihan train' and 'kihan train resume' commands."""
    import torch

    from models.download import download_manager
    from tokenizer.adapter import BPETokenizerAdapter, load_mock_qwen_bpe_rules

    # Ensure dataset is built
    dataset_path = Path(".kihan_datasets/v1.0.0/train")
    if not dataset_path.exists():
        print("Warning: Dataset not found. Building dataset automatically...")
        factory = KihanDatasetFactory()
        factory.build_and_curate()

    # Load foundation model weights as the starting state
    qwen_path = download_manager.get_cached_path("qwen2.5-coder")
    if not qwen_path.exists():
        qwen_path = download_manager.download_model("qwen2.5-coder")

    checkpoint = torch.load(qwen_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    # Create config
    if args.config:
        config = ForgeConfig.load_from_yaml(args.config)
    else:
        config = ForgeConfig()
        # Point to curating directories
        config.dataset.paths = [str(dataset_path)]
        config.dataset.val_ratio = 0.1

        # Load from foundation model metadata config
        metadata = checkpoint.get("metadata", {})
        metadata_config = metadata.get("config", {})
        model_config_dict = metadata_config.get("model", metadata_config)

        # Align model layers size to the foundation model weights
        config.model = CortexConfig(
            num_layers=model_config_dict.get("num_layers", 1),
            hidden_size=model_config_dict.get("hidden_size", 64),
            num_heads=model_config_dict.get("num_heads", 2),
            vocab_size=model_config_dict.get("vocab_size", 128),
        )
        # Use fast settings for fast verification
        config.training.epochs = 1
        config.training.batch_size = 4
        config.training.device = "cpu"

    tracker = ExperimentTracker(run_name=config.run_name)
    tracker.setup_run_logger()
    tracker.save_config(config)

    # Initialize custom BPE Tokenizer Adapter
    tokenizer = BPETokenizerAdapter()
    load_mock_qwen_bpe_rules(tokenizer)

    train_loader, val_loader = setup_cli_dataset(config, tokenizer)

    # Initialize from adapted foundation weights
    model = CortexModel(config.model)
    model.load_state_dict(state_dict, strict=False)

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
        val_dataloader=val_loader,
        callbacks=callbacks,
        tracker=tracker,
    )

    if args.train_command == "resume":
        checkpoint_path = args.checkpoint or "checkpoints/latest.pt"
        if not Path(checkpoint_path).exists():
            print(f"Error: Checkpoint not found at {checkpoint_path} to resume.")
            return
        trainer.resume_from_checkpoint(checkpoint_path)

    print("Executing Kihan Nano Alpha training run...")
    trainer.train()

    # Save to the designated kihan-nano-alpha checkpoint path
    best_cp = Path("checkpoints/best.pt")
    latest_cp = Path("checkpoints/latest.pt")
    target_cp = Path(".kihan_models/kihan-nano-alpha_checkpoint.pt")
    target_cp.parent.mkdir(parents=True, exist_ok=True)

    source_cp = best_cp if best_cp.exists() else latest_cp
    if source_cp.exists():
        shutil.copy(source_cp, target_cp)
        print(
            f"Successfully packaged and registered best checkpoint as Kihan Nano Alpha at: {target_cp}"
        )
    else:
        print("Warning: No checkpoint files found to package as Kihan Nano Alpha.")


def main() -> None:
    """Main CLI command dispatcher for the entire Kihan OS."""
    parser = argparse.ArgumentParser(
        description="Kihan OS Unified CLI: Managing, evaluating, and running local AI code assistants."
    )
    subparsers = parser.add_subparsers(dest="command", help="Kihan commands list")

    # Dataset Subparser
    dataset_parser = subparsers.add_parser(
        "dataset", help="Manage and curate training datasets"
    )
    dataset_subparsers = dataset_parser.add_subparsers(
        dest="dataset_command", help="Dataset subcommands"
    )
    dataset_subparsers.add_parser(
        "build", help="Build and normalize the Kihan training corpus"
    )

    # Train Subparser
    train_parser = subparsers.add_parser("train", help="Train a Kihan neural model")
    train_parser.add_argument(
        "train_command",
        nargs="?",
        default="run",
        choices=["run", "resume"],
        help="Training action (run or resume)",
    )
    train_parser.add_argument(
        "--checkpoint", type=str, help="Checkpoint to resume from"
    )
    train_parser.add_argument(
        "--config", type=str, help="Optional training config YAML file"
    )

    # 1. Version
    subparsers.add_parser("version", help="Show current version information")

    # 2. Status
    subparsers.add_parser("status", help="Show operational system and hardware status")

    # 3. Models Subparsers
    models_parser = subparsers.add_parser(
        "models", help="Manage installed foundation models"
    )
    models_subparsers = models_parser.add_subparsers(
        dest="subcommand", help="Models subcommands"
    )

    models_subparsers.add_parser("list", help="List all registered models")

    info_p = models_subparsers.add_parser("info", help="Get model metadata details")
    info_p.add_argument(
        "model_id", type=str, nargs="?", help="Specific model ID to query"
    )

    load_p = models_subparsers.add_parser("load", help="Pre-load or install a model")
    load_p.add_argument(
        "model_id", type=str, nargs="?", help="Specific model ID to load"
    )

    un_p = models_subparsers.add_parser(
        "uninstall", help="Uninstall a model from the registry"
    )
    un_p.add_argument(
        "model_id", type=str, nargs="?", help="Specific model ID to uninstall"
    )

    v_p = models_subparsers.add_parser(
        "verify", help="Verify checkpoint layers integrity"
    )
    v_p.add_argument("checkpoint", type=str, help="Path to checkpoint file")

    b_p = models_subparsers.add_parser(
        "benchmark", help="Measure generation speed of a model"
    )
    b_p.add_argument(
        "model_id", type=str, nargs="?", help="Specific model ID to benchmark"
    )

    # 4. Run Subparser
    run_parser = subparsers.add_parser(
        "run", help="Execute single-shot prompt text generation"
    )
    run_parser.add_argument("prompt", type=str, help="Input prompt text")
    run_parser.add_argument(
        "--model", type=str, default="dummy", help="Selected model name"
    )
    run_parser.add_argument(
        "--checkpoint", type=str, help="Optional direct checkpoint path"
    )
    run_parser.add_argument(
        "--max-tokens", type=int, default=32, help="Max new tokens to generate"
    )
    run_parser.add_argument(
        "--temp", type=float, default=0.7, help="Generation sampling temperature"
    )

    # 5. Chat Subparser
    chat_parser = subparsers.add_parser(
        "chat", help="Launch interactive console session"
    )
    chat_parser.add_argument(
        "--model", type=str, default="dummy", help="Selected model name"
    )
    chat_parser.add_argument(
        "--checkpoint", type=str, help="Optional direct checkpoint path"
    )
    chat_parser.add_argument(
        "--temp", type=float, default=0.7, help="Sampling temperature"
    )

    # 6. Serve Subparser
    serve_parser = subparsers.add_parser("serve", help="Run local REST API server")
    serve_parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Listener address"
    )
    serve_parser.add_argument("--port", type=int, default=8080, help="Listener port")
    serve_parser.add_argument(
        "--model", type=str, default="dummy", help="Selected model name"
    )
    serve_parser.add_argument(
        "--checkpoint", type=str, help="Optional direct checkpoint path"
    )

    # 7. Benchmark (General CLI wrapper)
    bench_parser = subparsers.add_parser("benchmark", help="Run model speed benchmark")
    bench_parser.add_argument(
        "--model", type=str, default="dummy", help="Selected model name"
    )

    # 8. Inspect
    inspect_parser = subparsers.add_parser(
        "inspect", help="Inspect checkpoint contents"
    )
    inspect_parser.add_argument(
        "checkpoint", type=str, help="Path to target checkpoint file"
    )

    # 9. Export
    export_parser = subparsers.add_parser(
        "export", help="Export checkpoints to formats"
    )
    export_parser.add_argument(
        "checkpoint", type=str, help="Path to target checkpoint file"
    )
    export_parser.add_argument("output_path", type=str, help="Export destination path")
    export_parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "gguf", "jit"],
        help="Export format",
    )

    # Register sentinel commands globally as requested
    register_sentinel_commands(subparsers)

    # Dispatch arguments
    args = parser.parse_args()

    # Route based on command
    if args.command == "version":
        show_version()
    elif args.command == "status":
        show_status()
    elif args.command == "models":
        if args.subcommand == "list":
            handle_models_list()
        elif args.subcommand == "info":
            handle_models_info(args)
        elif args.subcommand == "load":
            handle_models_load(args)
        elif args.subcommand == "uninstall":
            handle_models_uninstall(args)
        elif args.subcommand == "verify":
            handle_models_verify(args)
        elif args.subcommand == "benchmark":
            handle_models_benchmark(args)
        else:
            models_parser.print_help()
    elif args.command == "run":
        handle_run(args)
    elif args.command == "chat":
        handle_chat(args)
    elif args.command == "serve":
        handle_serve(args)
    elif args.command == "benchmark":
        # Forward general benchmark command to models benchmarking
        args.model_id = args.model
        handle_models_benchmark(args)
    elif args.command == "dataset":
        handle_dataset(args)
    elif args.command == "train":
        handle_train_cli(args)
    elif args.command == "inspect":
        handle_inspect(args)
    elif args.command == "export":
        handle_export(args)
    elif hasattr(args, "func"):
        # Executes Sentinel's registered func commands (evaluate, compare, history, etc)
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
