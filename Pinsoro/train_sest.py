"""Train task-specific SEST classifiers on PinSoRo CC and CR."""

import argparse
import copy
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
from dataset import PinSoRoWindowDataset
from shared_data import classification_metrics, load_yaml, reconstruct_core_outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "train_pinsoro_config.yml"))
    parser.add_argument("--task", choices=["social", "task"])
    parser.add_argument("--partner-mode", choices=["role", "env", "no_partner"])
    parser.add_argument("--feature-preset")
    parser.add_argument("--env-feature-preset")
    parser.add_argument("--checkpoint-file-prefix", default="SEST_PinSoRo")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--val-batch-size", type=int)
    parser.add_argument("--window-stride", type=int)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--seed-end", type=int)
    parser.add_argument("--class-weighted", dest="class_weighted", action="store_true", default=None)
    parser.add_argument("--no-class-weighted", dest="class_weighted", action="store_false")
    parser.add_argument("--normalization", dest="normalization", action="store_true", default=None)
    parser.add_argument("--no-normalization", dest="normalization", action="store_false")
    parser.add_argument("--clip-norm", dest="clip_norm", action="store_true", default=None)
    parser.add_argument("--no-clip-norm", dest="clip_norm", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def settings(cli):
    config = load_yaml(cli.config)
    paths = config["paths"]
    training = config["training"]
    model = config["model"]
    feature_config = config["features"]
    task = cli.task or training["task"]
    preset_name = cli.feature_preset or feature_config["preset"]
    env_name = cli.env_feature_preset or feature_config["env_preset"]
    preset = feature_config["presets"][preset_name]
    env_preset = feature_config["env_presets"][env_name]
    clip_config = config.get("clip_norm", {})
    clip_enabled = bool(clip_config.get("enabled", False)) if cli.clip_norm is None else cli.clip_norm
    values = argparse.Namespace(
        config=cli.config,
        task=task,
        classes=list(config["labels"][task]),
        train_roots=[("cc", paths["train_cc"]), ("cr", paths["train_cr"])],
        val_roots=[("cc", paths["val_cc"]), ("cr", paths["val_cr"])],
        checkpoint_dir=str(Path(paths["checkpoint_root"]) / "PinSoRo" / cli.checkpoint_file_prefix),
        feature_preset=preset_name,
        modalities=list(preset["modalities"]),
        dims=[int(value) for value in preset["dims"]],
        env_feature_preset=env_name,
        env_modalities=list(env_preset["modalities"]),
        env_dims=[int(value) for value in env_preset["dims"]],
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
        ignore_index=int(training["ignore_index"]),
        class_weighted=(
            bool(training["class_weighted"]) if cli.class_weighted is None else cli.class_weighted
        ),
        normalization=(
            bool(training["normalization"]) if cli.normalization is None else cli.normalization
        ),
        clip_ranges=clip_config.get("ranges", {}) if clip_enabled else {},
        partner_mode=cli.partner_mode or model["partner_mode"],
        dataset_embedding=bool(model["dataset_embedding"]),
        embedding_dim=int(model["embedding_dim"]),
        num_datasets=int(model["num_datasets"]),
        overwrite=cli.overwrite,
    )
    if not 1 <= values.stride <= 96:
        raise ValueError("PinSoRo window_stride must be between 1 and 96 for core reconstruction.")
    return values


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def update_ema(model, ema, decay):
    with torch.no_grad():
        for target, source in zip(ema.parameters(), model.parameters()):
            target.mul_(decay).add_(source, alpha=1 - decay)


def build_model(args, device):
    model = SEST(
        modalities_dim=args.dims,
        partner_modalities_dim=args.env_dims if args.partner_mode == "env" else None,
        gemini_dim=0,
        num_datasets=args.num_datasets if args.dataset_embedding else 0,
        seq_len=288 // args.sparse_num,
        embedding_dim=args.embedding_dim,
        dense_output_len=288,
        sparse=args.sparse_num > 1,
        sparse_num=args.sparse_num,
        use_gemini=False,
        partner_mode=args.partner_mode,
        output_dim=len(args.classes),
    ).to(device)
    return model, copy.deepcopy(model).to(device).eval()


def forward(model, batch, args, device):
    target = batch["target"].to(device)
    partner = batch["partner"].to(device) if args.partner_mode != "no_partner" else None
    if args.dataset_embedding:
        ids = torch.tensor(
            [0 if name == "cc" else 1 for name in batch["split"]],
            dtype=torch.long,
            device=device,
        )
    else:
        ids = None
    return model(target, partner, dataset_ids=ids)


def train_epoch(model, ema, loader, optimizer, criterion, args, device):
    model.train()
    total = 0.0
    items = 0
    for batch in tqdm(loader, desc=f"PinSoRo {args.task} train", leave=False):
        labels = batch["labels"].to(device)
        valid = labels != args.ignore_index
        if not torch.any(valid):
            continue
        optimizer.zero_grad(set_to_none=True)
        logits = forward(model, batch, args, device)
        loss = criterion(logits.reshape(-1, len(args.classes)), labels.reshape(-1))
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss: {loss.item()}")
        loss.backward()
        optimizer.step()
        update_ema(model, ema, args.ema_decay)
        total += loss.item() * int(valid.sum())
        items += int(valid.sum())
    return total / max(items, 1)


def validate(ema, loader, criterion, args, device):
    ema.eval()
    stores = {}
    total = 0.0
    items = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"PinSoRo {args.task} validation", leave=False):
            labels = batch["labels"].to(device)
            logits = forward(ema, batch, args, device)
            valid = labels != args.ignore_index
            if torch.any(valid):
                loss = criterion(logits.reshape(-1, len(args.classes)), labels.reshape(-1))
                total += loss.item() * int(valid.sum())
                items += int(valid.sum())
            logits = logits.cpu().numpy()
            dense_labels = labels.cpu().numpy()
            for index, (split, session, role) in enumerate(
                zip(batch["split"], batch["session"], batch["role"])
            ):
                key = (split, session, role)
                item = stores.setdefault(
                    key,
                    {"logits": [], "labels": [], "starts": [], "length": int(batch["length"][index])},
                )
                item["logits"].append(logits[index])
                item["labels"].append(dense_labels[index])
                item["starts"].append(int(batch["start"][index]))
    split_values = {"cc": {"pred": [], "label": []}, "cr": {"pred": [], "label": []}}
    for (split, session, role), item in sorted(stores.items()):
        logits = reconstruct_core_outputs(item["logits"], item["starts"], item["length"])
        labels = reconstruct_core_outputs(item["labels"], item["starts"], item["length"])
        labels = np.rint(labels).astype(np.int64)
        predictions = logits.argmax(axis=-1)
        split_values[split]["pred"].append(predictions)
        split_values[split]["label"].append(labels)
    metrics = {}
    for split in ("cc", "cr"):
        predictions = np.concatenate(split_values[split]["pred"])
        labels = np.concatenate(split_values[split]["label"])
        metrics[split] = classification_metrics(
            labels, predictions, len(args.classes), args.ignore_index
        )
        print(
            f"[VALIDATION] PinSoRo-{split.upper()}: "
            f"Accuracy={metrics[split]['accuracy']:.4f}, Kappa={metrics[split]['kappa']:.4f}"
        )
    mean_kappa = (metrics["cc"]["kappa"] + metrics["cr"]["kappa"]) / 2
    mean_accuracy = (metrics["cc"]["accuracy"] + metrics["cr"]["accuracy"]) / 2
    print(
        f"[VALIDATION] Mean split Accuracy={mean_accuracy:.4f}, "
        f"Mean split Kappa={mean_kappa:.4f}"
    )
    return total / max(items, 1), metrics


def checkpoint_name(args, split, seed, epoch, metrics):
    return (
        f"SEST_PinSoRo_{args.task}_{args.partner_mode}_{args.feature_preset}_"
        f"best-{split}_seed{seed}_epoch{epoch}_kappa{metrics['kappa']:.4f}.pt"
    )


def main():
    args = settings(parse_args())
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Task: {args.task}_engagement ({len(args.classes)} classes)")
    print(f"[INFO] Partner mode: {args.partner_mode}")
    print(f"[INFO] Target feature preset: {args.feature_preset}")
    if args.partner_mode == "env":
        print(f"[INFO] Environment feature preset: {args.env_feature_preset}")
    train_data = PinSoRoWindowDataset(
        args.train_roots, args.modalities, args.dims, args.classes, args.task,
        args.partner_mode, args.env_modalities, args.env_dims, args.stride,
        args.sparse_num, True, args.ignore_index, args.clip_ranges,
    )
    val_data = PinSoRoWindowDataset(
        args.val_roots, args.modalities, args.dims, args.classes, args.task,
        args.partner_mode, args.env_modalities, args.env_dims, args.stride,
        args.sparse_num, True, args.ignore_index, args.clip_ranges,
    )
    if args.normalization:
        stats = train_data.feature_min_max()
        train_data.apply_min_max(*stats)
        val_data.apply_min_max(*stats)
        np.savez(
            checkpoint_dir / "normalization_stats.npz",
            global_min=stats[0], global_max=stats[1],
            partner_min=stats[2], partner_max=stats[3],
        )
        print("[INFO] Applied feature-wise Min-Max normalization.")
    weights = None
    if args.class_weighted:
        counts = train_data.class_counts()
        total = counts.sum()
        weights = total / (len(args.classes) * np.maximum(counts, 1))
        weights[counts == 0] = 0
        weights = torch.tensor(weights, dtype=torch.float32)
        print(f"[INFO] Class counts: {counts.tolist()}")
        print(f"[INFO] Class weights: {weights.tolist()}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_results = []
    for seed in range(args.seed_start, args.seed_end + 1):
        set_seed(seed)
        model, ema = build_model(args, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss(
            weight=None if weights is None else weights.to(device),
            ignore_index=args.ignore_index,
        )
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_data, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
        )
        best = {"cc": -float("inf"), "cr": -float("inf")}
        stale = {"cc": 0, "cr": 0}
        paths = {"cc": None, "cr": None}
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, ema, train_loader, optimizer, criterion, args, device)
            val_loss, metrics = validate(ema, val_loader, criterion, args, device)
            print(f"Epoch {epoch}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
            for split in ("cc", "cr"):
                if metrics[split]["kappa"] > best[split]:
                    best[split] = metrics[split]["kappa"]
                    stale[split] = 0
                    path = checkpoint_dir / checkpoint_name(args, split, seed, epoch, metrics[split])
                    if path.exists() and not args.overwrite:
                        raise FileExistsError(f"Checkpoint already exists: {path}")
                    torch.save(
                        {
                            "state_dict": ema.state_dict(),
                            "metadata": {
                                "dataset": "pinsoro",
                                "task": args.task,
                                "feature_preset": args.feature_preset,
                                "env_feature_preset": args.env_feature_preset,
                                "partner_mode": args.partner_mode,
                                "normalization": args.normalization,
                                "clip_norm": bool(args.clip_ranges),
                            },
                        },
                        path,
                    )
                    if paths[split] and paths[split].exists() and paths[split] != path:
                        paths[split].unlink()
                    paths[split] = path
                    print(f"[INFO] Saved {split.upper()} best: {path}")
                else:
                    stale[split] += 1
            if all(stale[split] >= args.patience for split in ("cc", "cr")):
                print(f"[INFO] Both CC and CR exceeded patience at epoch {epoch}.")
                break
        print(
            f"[SUMMARY] seed={seed}, CC Kappa={best['cc']:.4f}, "
            f"CR Kappa={best['cr']:.4f}, Mean={(best['cc'] + best['cr']) / 2:.4f}"
        )
        seed_results.append((best["cc"], best["cr"]))
    cc_values = np.asarray([value[0] for value in seed_results])
    cr_values = np.asarray([value[1] for value in seed_results])
    mean_values = (cc_values + cr_values) / 2
    print(
        f"[SUMMARY] CC Kappa across seeds: Mean={cc_values.mean():.4f}, "
        f"Var={cc_values.var():.8f}, Values={cc_values.tolist()}"
    )
    print(
        f"[SUMMARY] CR Kappa across seeds: Mean={cr_values.mean():.4f}, "
        f"Var={cr_values.var():.8f}, Values={cr_values.tolist()}"
    )
    print(
        f"[SUMMARY] Mean-split Kappa across seeds: Mean={mean_values.mean():.4f}, "
        f"Var={mean_values.var():.8f}, Values={mean_values.tolist()}"
    )


if __name__ == "__main__":
    main()
