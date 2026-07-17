# -*- coding: utf-8 -*-
"""Train SEST for NoXi/Noxi-J engagement prediction."""

import argparse
import copy
import os
import sys

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.SEST import SEST
from src.loss import CCCLoss
from src.metric import concordance_correlation_coefficient
from src.noxi_feature_processing import format_clip_ranges
from src.noxi_gemini_data import GeminiOverlapDataset, GeminiWindowStore
from src.noxi_overlap_data import build_overlap_datasets, dense_lengths
from src.noxi_train_config import model_sequence_length, parse_training_config, update_checkpoint_dir
from src.noxi_train_data import dataset_display_name, format_dataset_names
from src.noxi_train_runtime import (
    WarmUpLR,
    build_optimizer,
    build_scheduler,
    current_learning_rate,
    ensure_checkpoint_run_dir_available,
    initialize_weights,
    maybe_compile_model,
    parallelize_model,
    update_model_ema,
    unwrap_model,
)
from src.utils import set_random_seed


DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "train_noxi_config.yml")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--feature-preset", "--feature_preset", dest="feature_preset", type=str, default=None)
    parser.add_argument("--train-dataset", "--train_dataset", dest="train_dataset", type=str, default=None)
    parser.add_argument("--val-dataset", "--val_dataset", dest="val_dataset", type=str, default=None)
    parser.add_argument(
        "--checkpoint-file-prefix",
        "--checkpoint_file_prefix",
        dest="checkpoint_file_prefix",
        type=str,
        default=None,
    )
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=None)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=None)
    parser.add_argument("--val-batch-size", "--val_batch_size", dest="val_batch_size", type=int, default=None)
    parser.add_argument("--clip-norm", "--clip_norm", dest="clip_norm", action="store_true", default=None)
    parser.add_argument("--no-clip-norm", "--no_clip_norm", dest="clip_norm", action="store_false")
    parser.add_argument("--normalization", dest="normalization_enabled", action="store_true", default=None)
    parser.add_argument("--no-normalization", dest="normalization_enabled", action="store_false")
    parser.add_argument("--gemini", "--use-gemini", dest="gemini_enabled", action="store_true", default=None)
    parser.add_argument("--no-gemini", dest="gemini_enabled", action="store_false")
    parser.add_argument(
        "--partner-mode",
        "--partner_mode",
        choices=["role", "no_partner"],
        default=None,
        help="Use the other participant as context or run a target-only ablation.",
    )
    parser.add_argument(
        "--window-stride",
        "--window_stride",
        "--overlap-core-stride",
        "--overlap_core_stride",
        dest="overlap_core_stride",
        type=int,
        default=288,
        help="Dense-frame core_start stride. It should match the Gemini feature stride.",
    )
    parser.add_argument(
        "--gemini-suffix",
        "--gemini_suffix",
        dest="gemini_suffix",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--gemini-hidden-dim",
        "--gemini_hidden_dim",
        dest="gemini_hidden_dim",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--gemini-missing",
        "--gemini_missing",
        dest="gemini_missing",
        choices=["error", "nearest", "zero"],
        default=None,
    )
    parser.add_argument(
        "--gemini-cache-size",
        "--gemini_cache_size",
        dest="gemini_cache_size",
        type=int,
        default=None,
    )
    parser.add_argument("--five-fold", "--five_fold", dest="five_fold_enabled", action="store_true", default=None)
    parser.add_argument("--no-five-fold", "--no_five_fold", dest="five_fold_enabled", action="store_false")
    parser.add_argument("--fold-index", "--fold_index", dest="fold_index", type=int, default=None)
    parser.add_argument("--num-folds", "--num_folds", dest="num_folds", type=int, default=None)
    return parser.parse_args()


def apply_window_and_gemini_settings(args, cli_args):
    if cli_args.batch_size is not None:
        if cli_args.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {cli_args.batch_size}")
        args.batch_size = cli_args.batch_size
    if cli_args.val_batch_size is not None:
        if cli_args.val_batch_size < 1:
            raise ValueError(f"val_batch_size must be >= 1, got {cli_args.val_batch_size}")
        args.val_batch_size = cli_args.val_batch_size

    context_length, core_length, window_length = dense_lengths(args)
    args.overlap_context_length = context_length
    args.overlap_core_length = core_length
    args.overlap_window_length = window_length
    args.overlap_core_stride = int(cli_args.overlap_core_stride)
    if args.overlap_core_stride < 1:
        raise ValueError("window_stride must be >= 1.")

    args.overlap_lazy_load = True
    args.overlap_preload_sequences = True
    args.overlap_cache_size = 2
    args.use_dataset_embedding = True
    if cli_args.gemini_enabled is not None:
        args.gemini_enabled = cli_args.gemini_enabled
    if cli_args.partner_mode is not None:
        args.partner_mode = cli_args.partner_mode
    if cli_args.gemini_suffix is not None:
        args.gemini_suffix = cli_args.gemini_suffix
    if cli_args.gemini_hidden_dim is not None:
        args.gemini_hidden_dim = int(cli_args.gemini_hidden_dim)
    if cli_args.gemini_missing is not None:
        args.gemini_missing = cli_args.gemini_missing
    if cli_args.gemini_cache_size is not None:
        args.gemini_cache_size = int(cli_args.gemini_cache_size)
    if args.gemini_hidden_dim < 1:
        raise ValueError("gemini_hidden_dim must be >= 1.")
    if args.gemini_cache_size < 0:
        raise ValueError("gemini_cache_size must be >= 0.")
    return args


def format_summary_value(value, precision):
    if value is None:
        return "N/A"
    return f"{value:.{precision}f}"


def seed_range(args):
    seed_end = args.seed_start if args.seed_end is None else args.seed_end
    if seed_end < args.seed_start:
        raise ValueError(
            f"seed_end ({seed_end}) must be greater than or equal to seed_start ({args.seed_start})."
        )
    print(f"[INFO] Seed range: {args.seed_start}-{seed_end}")
    return range(args.seed_start, seed_end + 1)


def fold_indices_to_run(args, cli_args):
    if not args.five_fold_enabled:
        return [None]
    if cli_args.fold_index is not None:
        return [args.fold_index]
    return list(range(1, args.num_folds + 1))


def dataloader_kwargs(args, shuffle):
    kwargs = {
        "batch_size": args.batch_size if shuffle else args.val_batch_size,
        "num_workers": args.num_workers,
        "shuffle": shuffle,
    }
    if args.num_workers > 0:
        kwargs["prefetch_factor"] = args.prefetch_factor
    return kwargs


def move_batch_to_device(batch, device, use_gemini):
    if use_gemini:
        (
            a_inputs,
            a_labels,
            b_inputs,
            b_labels,
            a_gemini,
            b_gemini,
            domain_label,
            a_starts,
            a_lengths,
            a_keys,
            b_starts,
            b_lengths,
            b_keys,
        ) = batch
    else:
        (
            a_inputs,
            a_labels,
            b_inputs,
            b_labels,
            domain_label,
            a_starts,
            a_lengths,
            a_keys,
            b_starts,
            b_lengths,
            b_keys,
        ) = batch
        a_gemini = None
        b_gemini = None
    return {
        "a_inputs": a_inputs.to(device),
        "a_labels": a_labels.to(device),
        "b_inputs": b_inputs.to(device),
        "b_labels": b_labels.to(device),
        "a_gemini": None if a_gemini is None else a_gemini.to(device),
        "b_gemini": None if b_gemini is None else b_gemini.to(device),
        "domain_label": domain_label.to(device).long(),
        "a_starts": a_starts,
        "a_lengths": a_lengths,
        "a_keys": a_keys,
        "b_starts": b_starts,
        "b_lengths": b_lengths,
        "b_keys": b_keys,
    }


def build_model(args, dataset_dims, gemini_dim, device):
    seq_len = model_sequence_length(args)
    model = SEST(
        modalities_dim=dataset_dims,
        gemini_dim=gemini_dim,
        num_datasets=args.num_datasets,
        seq_len=seq_len,
        embedding_dim=args.embedding_dim,
        gemini_hidden_dim=args.gemini_hidden_dim,
        dense_output_len=args.overlap_window_length,
        sparse=args.sparse,
        sparse_num=args.sparse_num,
        use_gemini=args.gemini_enabled,
        partner_mode=args.partner_mode,
    )
    model.apply(initialize_weights)
    model_ema = copy.deepcopy(model)
    model = parallelize_model(model, args, device)
    model_ema = parallelize_model(model_ema, args, device)
    model = maybe_compile_model(model, args)
    model_ema = maybe_compile_model(model_ema, args)
    return model, model_ema


def full_window_loss(criterion, outputs, labels):
    if outputs.shape != labels.shape:
        raise ValueError(f"Output/label shape mismatch: outputs={tuple(outputs.shape)}, labels={tuple(labels.shape)}")
    return criterion(outputs, labels)


def add_full_window_predictions(store, keys, starts, lengths, predictions, labels, args):
    keys = list(keys) if isinstance(keys, (list, tuple)) else [str(key) for key in keys]
    starts = starts.detach().cpu().numpy() if torch.is_tensor(starts) else np.asarray(starts)
    lengths = lengths.detach().cpu().numpy() if torch.is_tensor(lengths) else np.asarray(lengths)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    context_length = int(args.overlap_context_length)
    window_length = int(args.overlap_window_length)

    for index, key in enumerate(keys):
        sequence_length = int(lengths[index])
        dense_start = int(starts[index]) - context_length
        dense_end = dense_start + window_length
        valid_start = max(0, dense_start)
        valid_end = min(sequence_length, dense_end)
        valid_length = max(0, valid_end - valid_start)
        if valid_length <= 0:
            continue
        pred_start = valid_start - dense_start
        pred_end = pred_start + valid_length
        entry = store.get(key)
        if entry is None:
            entry = {
                "pred_sum": np.zeros(sequence_length, dtype=np.float64),
                "pred_count": np.zeros(sequence_length, dtype=np.float64),
                "label_sum": np.zeros(sequence_length, dtype=np.float64),
                "label_count": np.zeros(sequence_length, dtype=np.float64),
            }
            store[key] = entry
        entry["pred_sum"][valid_start:valid_end] += predictions[index, pred_start:pred_end]
        entry["pred_count"][valid_start:valid_end] += 1.0
        entry["label_sum"][valid_start:valid_end] += labels[index, pred_start:pred_end]
        entry["label_count"][valid_start:valid_end] += 1.0


def flatten_prediction_store(store):
    predictions = []
    labels = []
    covered_frames = 0
    total_frames = 0
    for key in sorted(store):
        entry = store[key]
        mask = entry["pred_count"] > 0
        covered_frames += int(np.count_nonzero(mask))
        total_frames += int(mask.size)
        if not np.any(mask):
            continue
        predictions.append(entry["pred_sum"][mask] / entry["pred_count"][mask])
        labels.append(entry["label_sum"][mask] / entry["label_count"][mask])
    if not predictions:
        raise ValueError("No validation predictions were accumulated.")
    return np.concatenate(predictions), np.concatenate(labels), covered_frames, total_frames


def train_epoch(model, model_ema, trainloader, criterion, optimizer, device, epoch, warmup_scheduler, args):
    model.train()
    total_loss = 0.0
    total_items = 0

    for batch in tqdm(trainloader, total=len(trainloader), desc=f"Epoch {epoch + 1} train"):
        batch = move_batch_to_device(batch, device, args.gemini_enabled)
        batch_size = batch["a_inputs"].size(0)
        pair_steps = (
            (batch["a_inputs"], batch["a_labels"], batch["b_inputs"], batch["a_gemini"], batch["b_gemini"]),
            (batch["b_inputs"], batch["b_labels"], batch["a_inputs"], batch["b_gemini"], batch["a_gemini"]),
        )
        for inputs, labels, partners, target_gemini, partner_gemini in pair_steps:
            optimizer.zero_grad()
            if args.partner_mode == "no_partner":
                partners = None
                partner_gemini = None
            outputs = model(inputs, partners, target_gemini, partner_gemini, batch["domain_label"])
            loss = full_window_loss(criterion, outputs, labels)
            loss.backward()
            optimizer.step()
            update_model_ema(model, model_ema, decay=args.ema_decay)
            total_loss += loss.item() * batch_size
            total_items += batch_size
            warmup_scheduler.step()
    return total_loss / max(total_items, 1)


def validate_epoch(model_ema, valloader, criterion, device, args):
    model_ema.eval()
    total_loss = 0.0
    total_items = 0
    store = {}

    with torch.no_grad():
        for batch in tqdm(valloader, total=len(valloader), desc="Validation"):
            batch = move_batch_to_device(batch, device, args.gemini_enabled)
            batch_size = batch["a_inputs"].size(0)
            pair_steps = (
                (
                    batch["a_inputs"],
                    batch["a_labels"],
                    batch["b_inputs"],
                    batch["a_gemini"],
                    batch["b_gemini"],
                    batch["a_keys"],
                    batch["a_starts"],
                    batch["a_lengths"],
                ),
                (
                    batch["b_inputs"],
                    batch["b_labels"],
                    batch["a_inputs"],
                    batch["b_gemini"],
                    batch["a_gemini"],
                    batch["b_keys"],
                    batch["b_starts"],
                    batch["b_lengths"],
                ),
            )
            for inputs, labels, partners, target_gemini, partner_gemini, keys, starts, lengths in pair_steps:
                if args.partner_mode == "no_partner":
                    partners = None
                    partner_gemini = None
                outputs = model_ema(inputs, partners, target_gemini, partner_gemini, batch["domain_label"])
                loss = full_window_loss(criterion, outputs, labels)
                total_loss += loss.item() * batch_size
                total_items += batch_size
                add_full_window_predictions(
                    store,
                    keys,
                    starts,
                    lengths,
                    outputs.detach().cpu().numpy(),
                    labels.detach().cpu().numpy(),
                    args,
                )

    predictions, labels, covered_frames, total_frames = flatten_prediction_store(store)
    ccc = concordance_correlation_coefficient(labels, predictions)
    coverage = covered_frames / max(total_frames, 1)
    print(f"Validation CCC: {ccc:.4f} (covered_frames={covered_frames}/{total_frames}, coverage={coverage:.2%})")
    return total_loss / max(total_items, 1), ccc


def checkpoint_file_name(args, seed, epoch=None, ccc=None):
    train_tag = format_dataset_names(args.train_datasets)
    val_tag = dataset_display_name(args.val_dataset)
    name = [
        "SEST",
        args.feature_preset,
        "gemini" if args.gemini_enabled else "nogemini",
        args.partner_mode,
        f"win{args.overlap_window_length}",
        f"stride{args.overlap_core_stride}",
        f"train{train_tag}",
        f"val{val_tag}",
        f"seed{seed}",
        f"sparse{args.sparse_num}" if args.sparse else "dense",
    ]
    if epoch is not None:
        name.append(f"epoch{epoch}")
    if ccc is not None:
        name.append(f"ccc{ccc:.4f}")
    return "_".join(name) + ".pt"


def save_model(model_ema, checkpoint_dir, args, seed, epoch=None, ccc=None):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, checkpoint_file_name(args, seed, epoch=epoch, ccc=ccc))
    if os.path.exists(path) and not args.overwrite_existing:
        raise FileExistsError(
            f"Model file already exists: {path}. Use overwrite_existing=true to replace it."
        )
    torch.save(unwrap_model(model_ema).state_dict(), path)
    print(f"[INFO] Saved model to {path}")
    return path


def remove_previous_best_checkpoint(path):
    if path and os.path.exists(path):
        os.remove(path)
        print(f"[INFO] Removed previous best checkpoint: {path}")


def train_one_seed(seed, args, train_dataset, val_dataset, dataset_dims, gemini_dim, device):
    set_random_seed(seed)
    trainloader = DataLoader(train_dataset, **dataloader_kwargs(args, shuffle=True))
    valloader = DataLoader(val_dataset, **dataloader_kwargs(args, shuffle=False))
    model, model_ema = build_model(args, dataset_dims, gemini_dim, device)
    criterion = CCCLoss()
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    warmup_scheduler = WarmUpLR(optimizer, warmup_steps=args.warmup_steps, base_lr=args.learning_rate)

    if args.merge_val:
        print("[INFO] Merging train and validation datasets for final training.")
        merged_dataset = ConcatDataset([train_dataset, val_dataset])
        merged_loader = DataLoader(merged_dataset, **dataloader_kwargs(args, shuffle=True))
        for epoch in range(args.final_epochs):
            train_loss = train_epoch(
                model, model_ema, merged_loader, criterion, optimizer, device, epoch, warmup_scheduler, args
            )
            print(f"Merged epoch {epoch + 1}, Train Loss={train_loss:.8f}, LR={current_learning_rate(optimizer):.8g}")
        checkpoint_path = save_model(model_ema, args.checkpoint_run_dir, args, seed)
        return {
            "seed": seed,
            "best_epoch": args.final_epochs,
            "best_val_loss": None,
            "best_ccc": None,
            "checkpoint_path": checkpoint_path,
            "epochs_ran": args.final_epochs,
        }

    best_val_loss = None
    best_epoch = None
    best_ccc = -float("inf")
    best_checkpoint_path = None
    keep_train = 0
    epochs_ran = 0
    for epoch in range(args.epochs):
        epochs_ran = epoch + 1
        train_loss = train_epoch(model, model_ema, trainloader, criterion, optimizer, device, epoch, warmup_scheduler, args)
        val_loss, ccc = validate_epoch(model_ema, valloader, criterion, device, args)
        if scheduler is not None:
            scheduler.step()
        print(
            f"Epoch {epoch + 1}, Train Loss={train_loss:.8f}, "
            f"Val Loss={val_loss:.8f}, CCC={ccc:.4f}, LR={current_learning_rate(optimizer):.8g}"
        )
        if ccc > best_ccc:
            best_val_loss = val_loss
            keep_train = 0
            best_epoch = epoch + 1
            best_ccc = ccc
            previous_checkpoint_path = best_checkpoint_path
            best_checkpoint_path = save_model(model_ema, args.checkpoint_run_dir, args, seed, epoch=epoch + 1, ccc=ccc)
            remove_previous_best_checkpoint(previous_checkpoint_path)
        else:
            keep_train += 1
        if keep_train > 0 and keep_train >= args.early_stop_patience:
            print("[INFO] Early stopping triggered.")
            break

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_ccc": None if best_epoch is None else best_ccc,
        "checkpoint_path": best_checkpoint_path,
        "epochs_ran": epochs_ran,
    }


def print_run_summary(args, modalities, dataset_dims, gemini_dim):
    print(f"[INFO] Config path: {args.config}")
    print(f"[INFO] DATA_ROOT: {args.data_root}")
    print(f"[INFO] Checkpoint run dir: {args.checkpoint_run_dir}")
    print(f"[INFO] Train datasets: {format_dataset_names(args.train_datasets)}")
    print(f"[INFO] Val dataset: {dataset_display_name(args.val_dataset)}")
    print(f"[INFO] Feature preset: {args.feature_preset}")
    print(f"[INFO] Modalities: {modalities}")
    print(f"[INFO] Dataset feature dims: {dataset_dims}")
    print(f"[INFO] Gemini enabled: {args.gemini_enabled}")
    print(f"[INFO] Partner mode: {args.partner_mode}")
    if args.gemini_enabled:
        print(f"[INFO] Gemini suffix: {args.gemini_suffix}")
        print(f"[INFO] Gemini dim: {gemini_dim}")
        print(f"[INFO] Model: SEST, gemini_hidden_dim={args.gemini_hidden_dim}, missing={args.gemini_missing}")
    else:
        print("[INFO] Model: SEST without Gemini features")
    print(f"[INFO] Dataset embedding: True, num_datasets={args.num_datasets}")
    print(
        f"[INFO] Dense window={args.overlap_window_length}, context={args.overlap_context_length}, "
        f"core={args.overlap_core_length}, core_start stride={args.overlap_core_stride}"
    )
    print(
        f"[INFO] Sparse input: enabled={args.sparse}, sparse_num={args.sparse_num}, "
        f"model input length={model_sequence_length(args)}"
    )
    print(f"[INFO] Batch size: train={args.batch_size}, val={args.val_batch_size}")
    print(f"[INFO] Clip norm: {args.clip_norm}; ranges: {format_clip_ranges(args.clip_ranges) or 'none'}")
    print(f"[INFO] Min-Max normalization: {args.normalization_enabled}")
    print(f"[INFO] Optimizer: {args.optimizer_name}, lr={args.learning_rate}, weight_decay={args.weight_decay}")
    print(f"[INFO] Scheduler: {args.scheduler_name}, t_max={args.scheduler_t_max}, eta_min={args.scheduler_eta_min}")


def print_seed_results_summary(seed_results, run_dir):
    if not seed_results:
        return
    print("\n[SUMMARY] Best checkpoint by seed")
    print(f"[SUMMARY] Checkpoint run dir: {run_dir}")
    header = f"{'Seed':>6} {'BestEpoch':>10} {'BestValLoss':>13} {'BestCCC':>9} {'Epochs':>8} Checkpoint"
    print(header)
    print("-" * len(header))
    for result in seed_results:
        checkpoint_name = os.path.basename(result["checkpoint_path"]) if result["checkpoint_path"] else "N/A"
        print(
            f"{result['seed']:>6} "
            f"{str(result['best_epoch']):>10} "
            f"{format_summary_value(result['best_val_loss'], 8):>13} "
            f"{format_summary_value(result['best_ccc'], 4):>9} "
            f"{result['epochs_ran']:>8} "
            f"{checkpoint_name}"
        )

    valid_results = [result for result in seed_results if result["best_ccc"] is not None]
    if not valid_results:
        print("[SUMMARY] No validation CCC is available because merge_val=true skips validation.")
        return
    ccc_values = [result["best_ccc"] for result in valid_results]
    mean_ccc = sum(ccc_values) / len(ccc_values)
    std_ccc = (sum((ccc - mean_ccc) ** 2 for ccc in ccc_values) / len(ccc_values)) ** 0.5
    best_result = max(valid_results, key=lambda result: result["best_ccc"])
    print(
        "[SUMMARY] "
        f"Mean best CCC: {mean_ccc:.4f}, Std: {std_ccc:.4f}, "
        f"Best seed: {best_result['seed']} "
        f"(epoch {best_result['best_epoch']}, CCC {best_result['best_ccc']:.4f})"
    )


def train_one_run(args, feature_presets):
    preset = feature_presets[args.feature_preset]
    modalities = preset["modalities"]
    dataset_dims = preset["dims"]
    store = None
    gemini_dim = 0
    if args.gemini_enabled:
        store = GeminiWindowStore(
            args.data_root,
            suffix=args.gemini_suffix,
            missing=args.gemini_missing,
            cache_size=args.gemini_cache_size,
        )
        gemini_dim = store.gemini_dim
    print_run_summary(args, modalities, dataset_dims, gemini_dim)
    run_dir = ensure_checkpoint_run_dir_available(args)

    train_dataset, val_dataset = build_overlap_datasets(args, modalities, dataset_dims, use_domain_labels=True)
    if args.gemini_enabled:
        train_dataset = GeminiOverlapDataset(train_dataset, store, use_domain_labels=True, core_length=args.overlap_core_length)
        val_dataset = GeminiOverlapDataset(val_dataset, store, use_domain_labels=True, core_length=args.overlap_core_length)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    seed_results = []
    for seed in seed_range(args):
        print(f"\n[INFO] Training with seed {seed}")
        seed_results.append(train_one_seed(seed, args, train_dataset, val_dataset, dataset_dims, gemini_dim, device))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print_seed_results_summary(seed_results, run_dir)
    return seed_results


def main():
    cli_args = parse_arguments()
    args, feature_presets = parse_training_config(cli_args.config, PROJECT_ROOT, cli_args)
    args = apply_window_and_gemini_settings(args, cli_args)

    fold_indices = fold_indices_to_run(args, cli_args)
    for fold_index in fold_indices:
        run_args = copy.deepcopy(args)
        if fold_index is not None:
            run_args.fold_index = fold_index
            update_checkpoint_dir(run_args)
            print(f"\n[INFO] ===== Fold {fold_index}/{run_args.num_folds} =====")
        train_one_run(run_args, feature_presets)


if __name__ == "__main__":
    main()
