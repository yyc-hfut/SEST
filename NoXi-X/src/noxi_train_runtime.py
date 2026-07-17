# -*- coding: utf-8 -*-
"""Runtime helpers shared by the SEST training script."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR


class WarmUpLR:
    def __init__(self, optimizer, warmup_steps, base_lr):
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.base_lr = float(base_lr)
        self.completed_updates = 0
        if self.warmup_steps > 0:
            self._set_lr(self.base_lr / self.warmup_steps)

    def _set_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def step(self):
        if self.warmup_steps <= 0 or self.completed_updates >= self.warmup_steps:
            return
        self.completed_updates += 1
        if self.completed_updates < self.warmup_steps:
            next_lr = self.base_lr * (self.completed_updates + 1) / self.warmup_steps
        else:
            next_lr = self.base_lr
        self._set_lr(next_lr)


def current_learning_rate(optimizer):
    return optimizer.param_groups[0]["lr"]


def initialize_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0, std=1 / np.sqrt(module.weight.size(1)))
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


def unwrap_model(model):
    if isinstance(model, nn.DataParallel):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def update_model_ema(model, model_ema, decay):
    net_g_params = dict(unwrap_model(model).named_parameters())
    net_g_ema_params = dict(unwrap_model(model_ema).named_parameters())
    for key in net_g_ema_params:
        net_g_ema_params[key].data.mul_(decay).add_(net_g_params[key].data, alpha=1 - decay)


def parallelize_model(model, args, device):
    model = model.to(device)
    if args.use_data_parallel:
        return nn.DataParallel(model)
    return model


def maybe_compile_model(model, args):
    if not args.compile_model:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile requires PyTorch 2.0 or newer.")
    print(
        "[INFO] Compiling model with torch.compile "
        f"(mode={args.compile_mode}, fullgraph={args.compile_fullgraph}, dynamic={args.compile_dynamic})"
    )
    return torch.compile(
        model,
        mode=args.compile_mode,
        fullgraph=args.compile_fullgraph,
        dynamic=args.compile_dynamic,
    )


def build_optimizer(model, args):
    if args.optimizer_name == "adam":
        return optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    raise ValueError(f"Unsupported optimizer: {args.optimizer_name}")


def build_scheduler(optimizer, args):
    if args.scheduler_name == "none":
        return None
    if args.scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=args.scheduler_t_max, eta_min=args.scheduler_eta_min)
    raise ValueError(f"Unsupported scheduler: {args.scheduler_name}")


def checkpoint_run_dir(args):
    return args.checkpoint_run_dir


def ensure_checkpoint_run_dir_available(args):
    run_dir = checkpoint_run_dir(args)
    os.makedirs(run_dir, exist_ok=True)
    existing_checkpoints = [name for name in os.listdir(run_dir) if name.endswith(".pt")]
    if existing_checkpoints and not args.overwrite_existing:
        raise FileExistsError(
            f"Checkpoint run directory already contains .pt files: {run_dir}. "
            "Use a new checkpoint_file_prefix or set overwrite_existing=true."
        )
    return run_dir
