"""Train SEST on MPIIGroupInteraction."""

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
NOXI_SRC = PACKAGE_ROOT / "NoXi-X" / "src"
NOXI_ROOT = PACKAGE_ROOT / "NoXi-X"
for path in (PACKAGE_ROOT, NOXI_ROOT, NOXI_SRC, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from SEST import SEST
from dataset import MPIIGIWindowDataset
from shared_data import ccc_score, load_yaml, reconstruct_window_outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "train_mpiigi_config.yml"))
    parser.add_argument("--feature-preset")
    parser.add_argument(
        "--partner-mode",
        choices=["mean", "random", "no_partner", "role"],
        help="Partner strategy. 'role' is a backward-compatible alias for 'mean'.",
    )
    parser.add_argument(
        "--partner-seed",
        type=int,
        default=None,
        help="Base seed for deterministic random-partner selection.",
    )
    parser.add_argument("--gemini", dest="gemini_enabled", action="store_true", default=None)
    parser.add_argument("--no-gemini", dest="gemini_enabled", action="store_false")
    parser.add_argument("--train-dir")
    parser.add_argument("--val-dir")
    parser.add_argument("--checkpoint-file-prefix", default="SEST_MPIIGI")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--val-batch-size", type=int)
    parser.add_argument("--window-stride", type=int)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--seed-end", type=int)
    parser.add_argument("--normalization", dest="normalization", action="store_true", default=None)
    parser.add_argument("--no-normalization", dest="normalization", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def settings(cli):
    config = load_yaml(cli.config)
    paths = config["paths"]
    training = config["training"]
    model = config["model"]
    features = config["features"]
    preset_name = cli.feature_preset or features["preset"]
    if preset_name not in features["presets"]:
        raise ValueError(f"Unknown feature preset: {preset_name}")
    preset = features["presets"][preset_name]
    partner_mode = cli.partner_mode or model["partner_mode"]
    if partner_mode == "role":
        partner_mode = "mean"
    values = argparse.Namespace(
        config=cli.config,
        train_dir=cli.train_dir or paths["train_dir"],
        val_dir=cli.val_dir or paths["val_dir"],
        checkpoint_dir=str(Path(paths["checkpoint_root"]) / "MPIIGI" / cli.checkpoint_file_prefix),
        feature_preset=preset_name,
        modalities=list(preset["modalities"]),
        dims=[int(value) for value in preset["dims"]],
        epochs=int(training["epochs"]),
        batch_size=cli.batch_size or int(training["batch_size"]),
        val_batch_size=cli.val_batch_size or int(training["val_batch_size"]),
        num_workers=int(training["num_workers"]),
        learning_rate=cli.learning_rate or float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        ema_decay=float(training["ema_decay"]),
        patience=int(training["early_stop_patience"]),
        seed_start=cli.seed_start if cli.seed_start is not None else int(training["seed_start"]),
        seed_end=cli.seed_end if cli.seed_end is not None else int(training["seed_end"]),
        stride=cli.window_stride or int(training["window_stride"]),
        sparse_num=int(training["sparse_num"]),
        normalization=bool(training["normalization"]) if cli.normalization is None else cli.normalization,
        partner_mode=partner_mode,
        partner_seed=(
            cli.partner_seed
            if cli.partner_seed is not None
            else int(model.get("partner_seed", 0))
        ),
        dataset_embedding=bool(model["dataset_embedding"]),
        embedding_dim=int(model["embedding_dim"]),
        num_datasets=int(model["num_datasets"]),
        domain_id=int(model["domain_id"]),
        gemini_enabled=bool(model["gemini_enabled"]) if cli.gemini_enabled is None else cli.gemini_enabled,
        gemini_suffix=model["gemini_suffix"],
        gemini_hidden_dim=int(model["gemini_hidden_dim"]),
        gemini_missing=model["gemini_missing"],
        overwrite=cli.overwrite,
    )
    if values.partner_mode not in {"mean", "random", "no_partner"}:
        raise ValueError("partner_mode must be mean, random, or no_partner.")
    if values.seed_end < values.seed_start:
        raise ValueError("seed_end must be >= seed_start.")
    return values


class CCCLoss(nn.Module):
    def forward(self, prediction, target):
        prediction = prediction.reshape(-1)
        target = target.reshape(-1)
        prediction_mean = prediction.mean()
        target_mean = target.mean()
        covariance = ((prediction - prediction_mean) * (target - target_mean)).mean()
        denominator = prediction.var(unbiased=False) + target.var(unbiased=False)
        denominator = denominator + (prediction_mean - target_mean).pow(2)
        return 1 - 2 * covariance / (denominator + 1e-8)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def update_ema(model, ema, decay):
    with torch.no_grad():
        for target, source in zip(ema.parameters(), model.parameters()):
            target.mul_(decay).add_(source, alpha=1 - decay)


def build_model(args, gemini_dim, device):
    model = SEST(
        modalities_dim=args.dims,
        gemini_dim=gemini_dim,
        num_datasets=args.num_datasets if args.dataset_embedding else 0,
        seq_len=288 // args.sparse_num,
        embedding_dim=args.embedding_dim,
        gemini_hidden_dim=args.gemini_hidden_dim,
        dense_output_len=288,
        sparse=args.sparse_num > 1,
        sparse_num=args.sparse_num,
        use_gemini=args.gemini_enabled,
        partner_mode="no_partner" if args.partner_mode == "no_partner" else "role",
        output_dim=1,
    ).to(device)
    ema = copy.deepcopy(model).to(device).eval()
    return model, ema


def forward(model, batch, args, device):
    target = batch["target"].to(device)
    partner = batch["partner"].to(device) if args.partner_mode != "no_partner" else None
    target_gemini = batch["target_gemini"].to(device) if args.gemini_enabled else None
    partner_gemini = (
        batch["partner_gemini"].to(device)
        if args.gemini_enabled and args.partner_mode != "no_partner"
        else None
    )
    domain = (
        torch.full((target.size(0),), args.domain_id, dtype=torch.long, device=device)
        if args.dataset_embedding
        else None
    )
    return model(target, partner, target_gemini, partner_gemini, domain)


def train_epoch(model, ema, loader, optimizer, criterion, args, device):
    model.train()
    total = 0.0
    count = 0
    for batch in tqdm(loader, desc="MPIIGI train", leave=False):
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = forward(model, batch, args, device)
        loss = criterion(output, labels)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss: {loss.item()}")
        loss.backward()
        optimizer.step()
        update_ema(model, ema, args.ema_decay)
        total += loss.item() * labels.size(0)
        count += labels.size(0)
    return total / max(count, 1)


def validate(ema, loader, criterion, args, device):
    ema.eval()
    stores = {}
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="MPIIGI validation", leave=False):
            labels = batch["labels"].to(device)
            output = forward(ema, batch, args, device)
            loss = criterion(output, labels)
            total += loss.item() * labels.size(0)
            count += labels.size(0)
            output = output.cpu().numpy()
            dense_labels = labels.cpu().numpy()
            for index, (session, role) in enumerate(zip(batch["session"], batch["role"])):
                key = f"{session}/{role}"
                item = stores.setdefault(
                    key,
                    {"outputs": [], "labels": [], "starts": [], "length": int(batch["length"][index])},
                )
                item["outputs"].append(output[index])
                item["labels"].append(dense_labels[index])
                item["starts"].append(int(batch["start"][index]))
    predictions = []
    labels = []
    for key in sorted(stores):
        item = stores[key]
        prediction = reconstruct_window_outputs(item["outputs"], item["starts"], item["length"])
        target = reconstruct_window_outputs(item["labels"], item["starts"], item["length"])
        score = ccc_score(target, prediction)
        print(f"[VALIDATION] {key}: CCC={score:.4f}, frames={item['length']}")
        predictions.append(prediction)
        labels.append(target)
    score = ccc_score(np.concatenate(labels), np.concatenate(predictions))
    return total / max(count, 1), score


def checkpoint_name(args, seed, epoch, score):
    gemini = "gemini" if args.gemini_enabled else "nogemini"
    return (
        f"SEST_MPIIGI_{args.partner_mode}_{gemini}_{args.feature_preset}_"
        f"seed{seed}_epoch{epoch}_ccc{score:.4f}.pt"
    )


def main():
    cli = parse_args()
    args = settings(cli)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Config: {args.config}")
    print(f"[INFO] Partner mode: {args.partner_mode}")
    if args.partner_mode == "random":
        print(f"[INFO] Random partner seed: {args.partner_seed}")
    print(f"[INFO] Gemini enabled: {args.gemini_enabled}")
    print(f"[INFO] Train: {args.train_dir}")
    print(f"[INFO] Validation: {args.val_dir}")
    train_data = MPIIGIWindowDataset(
        args.train_dir, args.modalities, args.dims, args.partner_mode,
        args.gemini_enabled, args.gemini_suffix, args.gemini_missing,
        args.stride, args.sparse_num, True,
    )
    val_data = MPIIGIWindowDataset(
        args.val_dir, args.modalities, args.dims, args.partner_mode,
        args.gemini_enabled, args.gemini_suffix, args.gemini_missing,
        args.stride, args.sparse_num, True,
    )
    if args.normalization:
        minimum, maximum = train_data.feature_min_max()
        train_data.apply_min_max(minimum, maximum)
        val_data.apply_min_max(minimum, maximum)
        np.savez(Path(args.checkpoint_dir) / "normalization_stats.npz", global_min=minimum, global_max=maximum)
        print(f"[INFO] Applied feature-wise Min-Max normalization ({minimum.size} dimensions).")
    gemini_dim = train_data.gemini_dim if args.gemini_enabled else 0
    if args.gemini_enabled and val_data.gemini_dim != gemini_dim:
        raise ValueError("Train/validation Gemini dimensions differ.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_scores = []
    for seed in range(args.seed_start, args.seed_end + 1):
        set_seed(seed)
        model, ema = build_model(args, gemini_dim, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        criterion = CCCLoss()
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_data, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
        )
        best = -float("inf")
        best_path = None
        stale = 0
        for epoch in range(1, args.epochs + 1):
            train_data.set_random_state(args.partner_seed, epoch)
            val_data.set_random_state(args.partner_seed, 0)
            train_loss = train_epoch(model, ema, train_loader, optimizer, criterion, args, device)
            val_loss, score = validate(ema, val_loader, criterion, args, device)
            print(
                f"Epoch {epoch}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, "
                f"CCC={score:.4f}"
            )
            if score > best:
                best = score
                stale = 0
                path = Path(args.checkpoint_dir) / checkpoint_name(args, seed, epoch, score)
                if path.exists() and not args.overwrite:
                    raise FileExistsError(f"Checkpoint already exists: {path}")
                torch.save(
                    {
                        "state_dict": ema.state_dict(),
                        "metadata": {
                            "dataset": "mpiigi",
                            "feature_preset": args.feature_preset,
                            "partner_mode": args.partner_mode,
                            "partner_seed": args.partner_seed,
                            "gemini_enabled": args.gemini_enabled,
                            "normalization": args.normalization,
                        },
                    },
                    path,
                )
                if best_path and best_path.exists() and best_path != path:
                    best_path.unlink()
                best_path = path
                print(f"[INFO] Saved: {path}")
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"[INFO] Early stopping at epoch {epoch}.")
                    break
        print(f"[SUMMARY] seed={seed}, best_CCC={best:.4f}, checkpoint={best_path}")
        seed_scores.append(best)
    print(
        f"[SUMMARY] MPIIGI CCC across seeds: Mean={np.mean(seed_scores):.4f}, "
        f"Var={np.var(seed_scores):.8f}, Values={seed_scores}"
    )


if __name__ == "__main__":
    main()
