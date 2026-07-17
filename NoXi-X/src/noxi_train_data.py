# -*- coding: utf-8 -*-
"""Dataset construction helpers for NoXi/Noxi-J training."""

import os

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from dataset import CustomDataset


DATASET_ALIASES = {
    "noxi": "noxi",
    "noxi-base": "noxi",
    "noxi_base": "noxi",
    "noxi_j": "noxi_j",
    "noxi-j": "noxi_j",
    "noxij": "noxi_j",
}


DATASET_DISPLAY_NAMES = {
    "noxi": "Noxi",
    "noxi_j": "Noxi-j",
}


DOMAIN_LABELS = {
    "noxi": 0,
    "noxi_j": 1,
}


def normalize_dataset_name(name):
    """Normalize a user-facing dataset name to the internal key."""
    if not isinstance(name, str):
        raise ValueError(f"Dataset name must be a string, got: {name}")
    key = name.strip().lower()
    if key not in DATASET_ALIASES:
        choices = ", ".join(sorted(DATASET_ALIASES))
        raise ValueError(f"Unknown dataset '{name}'. Available dataset names: {choices}")
    return DATASET_ALIASES[key]


def normalize_dataset_list(value):
    """Parse a comma/plus separated dataset list."""
    if isinstance(value, str):
        raw_items = value.replace(",", "+").split("+")
    else:
        raw_items = []
        for item in value:
            if isinstance(item, str):
                raw_items.extend(item.replace(",", "+").split("+"))
            else:
                raw_items.append(item)

    datasets = []
    for item in raw_items:
        if isinstance(item, str) and not item.strip():
            continue
        dataset = normalize_dataset_name(item)
        if dataset not in datasets:
            datasets.append(dataset)

    if not datasets:
        raise ValueError("At least one training dataset must be specified.")
    return datasets


def dataset_display_name(dataset):
    """Return the display name used in logs."""
    return DATASET_DISPLAY_NAMES[dataset]


def dataset_checkpoint_dir_name(dataset):
    """Return the checkpoint directory segment for a dataset."""
    return DATASET_DISPLAY_NAMES[dataset]


def format_dataset_names(datasets):
    """Format one or more dataset keys for logs and checkpoint names."""
    return "+".join(dataset_display_name(dataset) for dataset in datasets)


class DomainLabeledDataset(Dataset):
    """Attach a fixed dataset/domain id to every pair sample."""

    def __init__(self, dataset, domain_label):
        self.dataset = dataset
        self.domain_label = domain_label

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        novice_inputs, novice_labels, expert_inputs, expert_labels = self.dataset[idx]
        return novice_inputs, novice_labels, expert_inputs, expert_labels, self.domain_label


class FeatureNormalizedPairDataset(Dataset):
    """Apply shared Min-Max statistics to both target and partner inputs."""

    def __init__(self, dataset, global_min, global_max):
        self.dataset = dataset
        self.global_min = torch.as_tensor(global_min, dtype=torch.float32)
        self.global_max = torch.as_tensor(global_max, dtype=torch.float32)

    def __len__(self):
        return len(self.dataset)

    def normalize(self, inputs):
        return (inputs - self.global_min) / (self.global_max - self.global_min + 1e-8)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if len(sample) < 4:
            raise ValueError("NoXi pair normalization expects at least four sample fields.")
        return (
            self.normalize(sample[0]),
            sample[1],
            self.normalize(sample[2]),
            *sample[3:],
        )


def compute_pair_min_max(dataloader):
    """Compute feature-wise Min-Max over both target and partner inputs."""

    global_min = None
    global_max = None
    for batch in dataloader:
        inputs = (batch[0], batch[2])
        for data in inputs:
            batch_min = torch.amin(data, dim=(0, 1))
            batch_max = torch.amax(data, dim=(0, 1))
            if global_min is None:
                global_min = batch_min
                global_max = batch_max
            else:
                global_min = torch.minimum(global_min, batch_min)
                global_max = torch.maximum(global_max, batch_max)
    if global_min is None:
        raise ValueError("Cannot compute Min-Max normalization from an empty dataset.")
    return global_min.cpu().numpy(), global_max.cpu().numpy()


def noxi_paths(data_root):
    """Return the NoXi/Noxi-J train and validation split paths."""
    return {
        "noxi": {
            "train": os.path.join(data_root, "NoXi", "train"),
            "val": os.path.join(data_root, "NoXi", "val"),
        },
        "noxi_j": {
            "train": os.path.join(data_root, "Noxi-J", "train"),
            "val": os.path.join(data_root, "Noxi-J", "val"),
        },
    }


def numeric_session_names(path):
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Dataset split path does not exist: {path}")
    return sorted(
        (
            name
            for name in os.listdir(path)
            if name.isdigit() and os.path.isdir(os.path.join(path, name))
        ),
        key=lambda name: int(name),
    )


def round_robin_folds(session_names, num_folds):
    folds = [[] for _ in range(num_folds)]
    for index, session_name in enumerate(sorted(set(session_names), key=lambda name: int(name))):
        folds[index % num_folds].append(session_name)
    return folds


def fold_session_sets(paths, dataset_name, args):
    all_sessions = []
    for split in ("train", "val"):
        all_sessions.extend(numeric_session_names(paths[dataset_name][split]))
    folds = round_robin_folds(all_sessions, args.num_folds)
    val_sessions = set(folds[args.fold_index - 1])
    train_sessions = set(sorted(set(all_sessions) - val_sessions, key=lambda name: int(name)))
    if not val_sessions:
        raise ValueError(
            f"Fold {args.fold_index}/{args.num_folds} for {dataset_display_name(dataset_name)} "
            "has no validation sessions."
        )
    if not train_sessions:
        raise ValueError(
            f"Fold {args.fold_index}/{args.num_folds} for {dataset_display_name(dataset_name)} "
            "has no training sessions."
        )
    print(
        f"[INFO] {dataset_display_name(dataset_name)} fold {args.fold_index}/{args.num_folds}: "
        f"val sessions={','.join(sorted(val_sessions, key=lambda name: int(name)))}"
    )
    return train_sessions, val_sessions


def build_custom_dataset(dataset_name, path, modalities, dims, phase, args, session_names=None):
    """Instantiate the frame-window pair dataset for one split."""
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Dataset split path does not exist: {path}")
    return CustomDataset(
        path,
        modalities,
        phase,
        dims,
        sparse=args.sparse,
        sparse_num=args.sparse_num,
        norm_data=args.norm_data,
        clip_norm=args.clip_norm,
        clip_ranges=args.clip_ranges,
        session_names=session_names,
    )


def build_dataset_from_paths(dataset_name, split_paths, session_names, phase, modalities, dims, args, use_domain_labels):
    parts = []
    names = []
    requested_sessions = None if session_names is None else {str(name) for name in session_names}
    for path in split_paths:
        selected_sessions = None
        if requested_sessions is not None:
            selected_sessions = sorted(
                requested_sessions & set(numeric_session_names(path)),
                key=lambda name: int(name),
            )
            if not selected_sessions:
                continue
        dataset = build_custom_dataset(
            dataset_name,
            path,
            modalities,
            dims,
            f"{phase}_{os.path.basename(path)}",
            args,
            session_names=selected_sessions,
        )
        if use_domain_labels:
            dataset = DomainLabeledDataset(dataset, domain_label=DOMAIN_LABELS[dataset_name])
        parts.append(dataset)
        session_text = "all" if selected_sessions is None else ",".join(selected_sessions)
        names.append(f"{dataset_display_name(dataset_name)} {os.path.basename(path)} sessions={session_text}")
    if not parts:
        split_names = ", ".join(os.path.basename(path) for path in split_paths)
        raise FileNotFoundError(
            f"No sessions from {dataset_display_name(dataset_name)} matched {phase} in {split_names}."
        )
    return (parts[0] if len(parts) == 1 else ConcatDataset(parts)), names


def build_fold_datasets(args, modalities, dataset_dims, use_domain_labels, paths):
    train_parts = []
    train_part_names = []
    fold_cache = {}

    def get_fold_sets(dataset_name):
        if dataset_name not in fold_cache:
            fold_cache[dataset_name] = fold_session_sets(paths, dataset_name, args)
        return fold_cache[dataset_name]

    for dataset_name in args.train_datasets:
        if dataset_name == args.val_dataset:
            train_sessions, _ = get_fold_sets(dataset_name)
            dataset, names = build_dataset_from_paths(
                dataset_name,
                [paths[dataset_name]["train"], paths[dataset_name]["val"]],
                train_sessions,
                f"{dataset_name}_fold_train",
                modalities,
                dataset_dims,
                args,
                use_domain_labels,
            )
            train_parts.append(dataset)
            train_part_names.extend(names)
        else:
            for split in ("train", "val"):
                dataset, names = build_dataset_from_paths(
                    dataset_name,
                    [paths[dataset_name][split]],
                    None,
                    f"{dataset_name}_{split}",
                    modalities,
                    dataset_dims,
                    args,
                    use_domain_labels,
                )
                train_parts.append(dataset)
                train_part_names.extend(names)

    if not train_parts:
        raise ValueError("No training split was selected. Please check train_dataset/train_datasets.")

    _, val_sessions = get_fold_sets(args.val_dataset)
    val_dataset, val_part_names = build_dataset_from_paths(
        args.val_dataset,
        [paths[args.val_dataset]["train"], paths[args.val_dataset]["val"]],
        val_sessions,
        f"{args.val_dataset}_fold_val",
        modalities,
        dataset_dims,
        args,
        use_domain_labels,
    )
    train_dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    print(f"[INFO] Five-fold validation enabled: fold={args.fold_index}/{args.num_folds}")
    print(f"[INFO] Train splits: {', '.join(train_part_names)}")
    print(f"[INFO] Val split: {', '.join(val_part_names)}")
    return train_dataset, val_dataset


def apply_normalization_if_needed(args, train_dataset, val_dataset):
    if not getattr(args, "normalization_enabled", False):
        return train_dataset, val_dataset

    if getattr(args, "five_fold_enabled", False):
        print("[INFO] Computing NoXi Min-Max normalization from training fold only.")
        norm_source = train_dataset
    else:
        print("[INFO] Computing NoXi Min-Max normalization from train + val splits.")
        norm_source = ConcatDataset([train_dataset, val_dataset])

    norm_loader = torch.utils.data.DataLoader(
        norm_source,
        batch_size=args.normalization_batch_size,
        shuffle=False,
        num_workers=0,
    )
    global_min, global_max = compute_pair_min_max(norm_loader)
    norm_stats_path = os.path.join(args.checkpoint_run_dir, "global_min_max.npz")
    if args.overwrite_existing or not os.path.exists(norm_stats_path):
        os.makedirs(args.checkpoint_run_dir, exist_ok=True)
        np.savez(norm_stats_path, global_min=global_min, global_max=global_max)
        print(f"[INFO] Saved NoXi normalization stats to {norm_stats_path}")
    else:
        print(f"[INFO] Normalization stats already exist, keeping: {norm_stats_path}")

    train_dataset = FeatureNormalizedPairDataset(train_dataset, global_min, global_max)
    val_dataset = FeatureNormalizedPairDataset(val_dataset, global_min, global_max)
    return train_dataset, val_dataset


def build_datasets(args, modalities, dataset_dims, use_domain_labels):
    """Build train/validation datasets from configured NoXi paths."""
    paths = noxi_paths(args.data_root)
    if getattr(args, "five_fold_enabled", False):
        train_dataset, val_dataset = build_fold_datasets(args, modalities, dataset_dims, use_domain_labels, paths)
        return apply_normalization_if_needed(args, train_dataset, val_dataset)

    split_cache = {}

    def get_split(dataset_name, split):
        key = (dataset_name, split)
        if key not in split_cache:
            phase = f"{dataset_name}_{split}"
            dataset = build_custom_dataset(dataset_name, paths[dataset_name][split], modalities, dataset_dims, phase, args)
            if use_domain_labels:
                dataset = DomainLabeledDataset(dataset, domain_label=DOMAIN_LABELS[dataset_name])
            split_cache[key] = dataset
        return split_cache[key]

    train_parts = []
    train_part_names = []
    for dataset_name in args.train_datasets:
        train_parts.append(get_split(dataset_name, "train"))
        train_part_names.append(f"{dataset_display_name(dataset_name)} train")

        if dataset_name != args.val_dataset:
            train_parts.append(get_split(dataset_name, "val"))
            train_part_names.append(f"{dataset_display_name(dataset_name)} val")

    if not train_parts:
        raise ValueError("No training split was selected. Please check train_dataset/train_datasets.")

    val_dataset = get_split(args.val_dataset, "val")
    train_dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    train_dataset, val_dataset = apply_normalization_if_needed(args, train_dataset, val_dataset)

    print(f"[INFO] Train splits: {', '.join(train_part_names)}")
    print(f"[INFO] Val split: {dataset_display_name(args.val_dataset)} val")
    return train_dataset, val_dataset
