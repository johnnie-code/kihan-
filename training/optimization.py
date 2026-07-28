"""Optimization and learning rate scheduling modules for Forge."""

import math
from typing import Any

from torch import nn
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from training.config import ForgeConfig


def get_optimizer_params(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Splits parameters into decay and no-decay groups.

    Excludes biases and 1D parameters (like LayerNorm/RMSNorm weights) from weight decay.

    Args:
        model: nn.Module whose parameters to group.
        weight_decay: Weight decay factor.

    Returns:
        List of parameter groups to pass to the optimizer.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Biases and 1D weights (like RMSNorm/LayerNorm scales) do not decay
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name or "ln_" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, config: ForgeConfig) -> Optimizer:
    """Builds the optimizer based on configuration and parameter grouping.

    Args:
        model: nn.Module instance to optimize.
        config: Forge training configuration.

    Returns:
        An instantiated PyTorch Optimizer.
    """
    opt_cfg = config.optimizer
    params = get_optimizer_params(model, opt_cfg.weight_decay)

    if opt_cfg.type.lower() == "adamw":
        return AdamW(
            params,
            lr=opt_cfg.lr,
            betas=(opt_cfg.beta1, opt_cfg.beta2),
            eps=opt_cfg.epsilon,
        )
    if opt_cfg.type.lower() == "sgd":
        return SGD(
            params,
            lr=opt_cfg.lr,
            momentum=opt_cfg.momentum,
        )
    # Fallback (validation should prevent this)
    return AdamW(params, lr=opt_cfg.lr)


def build_scheduler(
    optimizer: Optimizer, config: ForgeConfig, num_training_steps: int
) -> LambdaLR:
    """Builds a learning rate scheduler with linear warmup and configurable decay.

    Args:
        optimizer: PyTorch Optimizer instance.
        config: Forge configuration containing scheduler parameters.
        num_training_steps: Total training steps across all epochs.

    Returns:
        A LambdaLR learning rate scheduler.
    """
    sched_cfg = config.scheduler

    # Calculate warmup steps
    warmup_steps = sched_cfg.warmup_steps
    if sched_cfg.warmup_ratio > 0.0 and warmup_steps == 0:
        warmup_steps = int(num_training_steps * sched_cfg.warmup_ratio)

    warmup_steps = max(0, min(warmup_steps, num_training_steps))

    def lr_lambda(current_step: int) -> float:
        # 1. Warmup phase
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))

        # 2. Decay phase
        progress = float(current_step - warmup_steps) / float(
            max(1, num_training_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))

        if sched_cfg.type.lower() == "constant":
            return 1.0

        if sched_cfg.type.lower() == "linear":
            decay = 1.0 - progress
            return sched_cfg.min_lr_ratio + (1.0 - sched_cfg.min_lr_ratio) * decay

        if sched_cfg.type.lower() == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return sched_cfg.min_lr_ratio + (1.0 - sched_cfg.min_lr_ratio) * decay

        return 1.0

    return LambdaLR(optimizer, lr_lambda)
