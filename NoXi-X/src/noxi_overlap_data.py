# -*- coding: utf-8 -*-
"""Overlap-window datasets for NoXi-style regression training.

The standard NoXi training dataset builds dense 288-frame windows when
``sparse=true`` and then feeds every third frame to the model, so the model sees
96 sparse tokens and predicts 288 dense labels.  This module keeps that input
shape intact and indexes each sample by ``core_start``.  The dense window covers
``[core_start - context, core_start + core + context]``; downstream trainers
decide whether to compute losses/metrics on only the center core or on the full
valid dense window.
"""

import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset
from tqdm import tqdm

from ssi_stream_utils import Stream
from src.noxi_feature_processing import clip_feature_blocks
from src.noxi_train_data import (
    DOMAIN_LABELS,
    apply_normalization_if_needed,
    dataset_display_name,
    fold_session_sets,
    noxi_paths,
    numeric_session_names,
)


LABEL_SUFFIX = ".engagement.annotation.csv"

def dense_lengths(args):
    """Return dense context/core/window lengths in original-frame units."""

    scale = int(getattr(args, "dense_window_scale", args.sparse_num if args.sparse else 1))
    context_length = args.extended_length * scale
    core_length = args.core_length * scale
    window_length = context_length * 2 + core_length
    return context_length, core_length, window_length


def overlap_core_stride(args):
    value = int(getattr(args, "overlap_core_stride", 12))
    if value < 1:
        raise ValueError(f"overlap_core_stride must be >= 1, got {value}")
    return value


def core_start_indices(num_frames, core_length, core_stride):
    """Build core starts and append a tail start so the final frame is covered."""

    if num_frames <= 0:
        return []
    if num_frames <= core_length:
        return [0]
    starts = list(range(0, num_frames - core_length + 1, core_stride))
    tail_start = max(0, num_frames - core_length)
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)
    return starts


def slice_with_edge_padding(values, start, end):
    """Slice [start:end] and pad with sequence edges outside valid bounds."""

    length = end - start
    if length <= 0:
        raise ValueError(f"Invalid slice bounds: start={start}, end={end}")
    if values.shape[0] == 0:
        raise ValueError("Cannot build windows from an empty sequence.")

    pieces = []
    if start < 0:
        pieces.append(np.repeat(values[0:1], -start, axis=0))

    valid_start = max(0, start)
    valid_end = min(values.shape[0], end)
    if valid_end > valid_start:
        pieces.append(values[valid_start:valid_end])

    if end > values.shape[0]:
        pieces.append(np.repeat(values[-1:], end - values.shape[0], axis=0))

    output = np.concatenate(pieces, axis=0) if pieces else values[:0]
    if output.shape[0] < length:
        output = np.concatenate(
            (output, np.repeat(values[-1:], length - output.shape[0], axis=0)),
            axis=0,
        )
    elif output.shape[0] > length:
        output = output[:length]
    return output


def read_regression_labels(path):
    raw_labels = np.atleast_1d(np.genfromtxt(path, delimiter="\n", dtype=str))
    values = []
    for label in raw_labels:
        if label == "-nan(ind)":
            values.append(0.0)
            continue
        try:
            values.append(float(label))
        except ValueError:
            values.append(0.0)
    return np.nan_to_num(values).astype(np.float32, copy=False)


def read_feature_file(path):
    if path.endswith(".stream"):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing feature file: {path}")
        data = Stream().load(path).data
    elif path.endswith(".npy"):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing feature file: {path}")
        data = np.load(path)
    else:
        raise ValueError(f"Unsupported feature format: {path}")
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got {data.shape}: {path}")
    return np.nan_to_num(data).astype(np.float32, copy=False)


def apply_legacy_norm(features, feature_len):
    """Keep the lightweight clipping behavior used by the original dataset."""

    features = features.copy()
    if feature_len >= 88:
        features[:, 0:88] = np.clip(features[:, 0:88], -300, 300)
    if feature_len >= 88 + 1280:
        features[:, 88 : 88 + 1280] = np.clip(features[:, 88 : 88 + 1280], -2.2, 2.2)
    if feature_len >= 88 + 1280 + 512:
        features[:, 88 + 1280 : 88 + 1280 + 512] = np.clip(
            features[:, 88 + 1280 : 88 + 1280 + 512],
            -1.5,
            1.5,
        )
    if feature_len > 88 + 1280 + 512:
        start = 88 + 1280 + 512
        minimum = np.min(features[:, start:feature_len], axis=0)
        maximum = np.max(features[:, start:feature_len], axis=0)
        features[:, start:feature_len] = (
            features[:, start:feature_len] - minimum
        ) / (maximum - minimum + 1e-8)
    return features.astype(np.float32, copy=False)


def preprocess_role_features(features, modalities, dims, args):
    if args.clip_norm:
        features = clip_feature_blocks(features, modalities, dims, args.clip_ranges)
    if args.norm_data:
        features = apply_legacy_norm(features, sum(dims))
    return features.astype(np.float32, copy=False)


def build_overlap_windows(features, labels, sequence_key, args):
    context_length, core_length, window_length = dense_lengths(args)
    stride = overlap_core_stride(args)
    starts = core_start_indices(features.shape[0], core_length, stride)
    windows = []
    for core_start in starts:
        dense_start = core_start - context_length
        dense_end = core_start + core_length + context_length
        dense_features = slice_with_edge_padding(features, dense_start, dense_end)
        dense_labels = slice_with_edge_padding(labels.reshape(-1, 1), dense_start, dense_end).reshape(-1)
        if dense_features.shape[0] != window_length or dense_labels.shape[0] != window_length:
            raise ValueError(
                f"Overlap window length mismatch for {sequence_key}: "
                f"features={dense_features.shape}, labels={dense_labels.shape}, "
                f"expected={window_length}."
            )
        if args.sparse:
            model_features = dense_features[:: args.sparse_num]
        else:
            model_features = dense_features
        windows.append(
            {
                "inputs": model_features.astype(np.float32, copy=False),
                "labels": dense_labels.astype(np.float32, copy=False),
                "core_start": int(core_start),
                "seq_len": int(features.shape[0]),
                "key": sequence_key,
            }
        )
    return windows


def build_overlap_window(features, labels, core_start, sequence_key, args):
    context_length, core_length, window_length = dense_lengths(args)
    dense_start = core_start - context_length
    dense_end = core_start + core_length + context_length
    dense_features = slice_with_edge_padding(features, dense_start, dense_end)
    dense_labels = slice_with_edge_padding(labels.reshape(-1, 1), dense_start, dense_end).reshape(-1)
    if dense_features.shape[0] != window_length or dense_labels.shape[0] != window_length:
        raise ValueError(
            f"Overlap window length mismatch for {sequence_key}: "
            f"features={dense_features.shape}, labels={dense_labels.shape}, "
            f"expected={window_length}."
        )
    model_features = dense_features[:: args.sparse_num] if args.sparse else dense_features
    return {
        "inputs": model_features.astype(np.float32, copy=False),
        "labels": dense_labels.astype(np.float32, copy=False),
        "core_start": int(core_start),
        "seq_len": int(features.shape[0]),
        "key": sequence_key,
    }


def overlap_cache_size(args):
    return max(0, int(getattr(args, "overlap_cache_size", 2)))


def overlap_preload_sequences(args):
    return bool(getattr(args, "overlap_preload_sequences", True))


class NoxiOverlapPairDataset(Dataset):
    """NoXi/Noxi-J novice-expert pairs with overlapping center cores."""

    def __init__(self, data_dir, dataset_name, modalities, phase, dims, args, session_names=None):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.modalities = list(modalities)
        self.dims = [int(dim) for dim in dims]
        self.phase = phase
        self.args = args
        self.session_names = None if session_names is None else {str(name) for name in session_names}
        self.feature_len = sum(self.dims)

        self.a_inputs = []
        self.a_labels = []
        self.a_starts = []
        self.a_lengths = []
        self.a_keys = []
        self.b_inputs = []
        self.b_labels = []
        self.b_starts = []
        self.b_lengths = []
        self.b_keys = []
        self.process_data()

    def label_pairs(self):
        pairs = {}
        for path, _, files in os.walk(self.data_dir):
            session_id = os.path.basename(path)
            if self.session_names is not None and session_id not in self.session_names:
                continue
            novice_path = ""
            expert_path = ""
            for file_name in files:
                if file_name == "novice.engagement.annotation.csv":
                    novice_path = os.path.join(path, file_name)
                elif file_name == "expert.engagement.annotation.csv":
                    expert_path = os.path.join(path, file_name)
            if novice_path and expert_path:
                pairs[session_id] = (path, novice_path, expert_path)
        return dict(sorted(pairs.items(), key=lambda item: int(item[0])))

    def load_role_features(self, base_path, role):
        features = []
        lengths = []
        for modality, dim in zip(self.modalities, self.dims):
            path = os.path.join(base_path, role + modality)
            data = read_feature_file(path)
            if data.shape[1] != dim:
                raise ValueError(f"Feature dim mismatch for {path}: expected {dim}, got {data.shape}.")
            features.append(data)
            lengths.append(data.shape[0])
        num_frames = min(lengths)
        role_features = np.concatenate([data[:num_frames] for data in features], axis=1)
        if role_features.shape[1] != self.feature_len:
            raise ValueError(
                f"Feature dim mismatch for {base_path}/{role}: "
                f"expected {self.feature_len}, got {role_features.shape[1]}."
            )
        return role_features.astype(np.float32, copy=False)

    def append_pair_windows(self, novice_windows, expert_windows):
        count = min(len(novice_windows), len(expert_windows))
        for index in range(count):
            novice = novice_windows[index]
            expert = expert_windows[index]
            self.a_inputs.append(novice["inputs"])
            self.a_labels.append(novice["labels"])
            self.a_starts.append(novice["core_start"])
            self.a_lengths.append(novice["seq_len"])
            self.a_keys.append(novice["key"])
            self.b_inputs.append(expert["inputs"])
            self.b_labels.append(expert["labels"])
            self.b_starts.append(expert["core_start"])
            self.b_lengths.append(expert["seq_len"])
            self.b_keys.append(expert["key"])

    def process_data(self):
        pairs = self.label_pairs()
        if not pairs:
            raise FileNotFoundError(f"No NoXi novice/expert label pairs found under: {self.data_dir}")
        for session_id, (base_path, novice_label_path, expert_label_path) in tqdm(
            pairs.items(),
            desc="Loading " + self.phase + " overlap data",
        ):
            novice_features = self.load_role_features(base_path, "novice")
            expert_features = self.load_role_features(base_path, "expert")
            novice_labels = read_regression_labels(novice_label_path)
            expert_labels = read_regression_labels(expert_label_path)
            num_frames = min(
                novice_features.shape[0],
                expert_features.shape[0],
                novice_labels.shape[0],
                expert_labels.shape[0],
            )
            novice_features = preprocess_role_features(
                novice_features[:num_frames],
                self.modalities,
                self.dims,
                self.args,
            )
            expert_features = preprocess_role_features(
                expert_features[:num_frames],
                self.modalities,
                self.dims,
                self.args,
            )
            novice_key = f"{self.dataset_name}:{self.phase}:{session_id}:novice"
            expert_key = f"{self.dataset_name}:{self.phase}:{session_id}:expert"
            novice_windows = build_overlap_windows(
                novice_features,
                novice_labels[:num_frames],
                novice_key,
                self.args,
            )
            expert_windows = build_overlap_windows(
                expert_features,
                expert_labels[:num_frames],
                expert_key,
                self.args,
            )
            self.append_pair_windows(novice_windows, expert_windows)

    def __len__(self):
        return len(self.a_inputs)

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.a_inputs[index]).float(),
            torch.from_numpy(self.a_labels[index]).float(),
            torch.from_numpy(self.b_inputs[index]).float(),
            torch.from_numpy(self.b_labels[index]).float(),
            int(self.a_starts[index]),
            int(self.a_lengths[index]),
            self.a_keys[index],
            int(self.b_starts[index]),
            int(self.b_lengths[index]),
            self.b_keys[index],
        )



class LazyNoxiOverlapPairDataset(NoxiOverlapPairDataset):
    """NoXi/Noxi-J overlap dataset that materializes windows in __getitem__."""

    def __init__(self, data_dir, dataset_name, modalities, phase, dims, args, session_names=None):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.modalities = list(modalities)
        self.dims = [int(dim) for dim in dims]
        self.phase = phase
        self.args = args
        self.session_names = None if session_names is None else {str(name) for name in session_names}
        self.feature_len = sum(self.dims)
        self.cache_size = overlap_cache_size(args)
        self.preload_sequences = overlap_preload_sequences(args)
        self.sequence_cache = OrderedDict()
        self.pair_metadata = {}
        self.samples = []
        self.process_data()

    def _load_pair(self, pair_id):
        meta = self.pair_metadata[pair_id]
        novice_features = self.load_role_features(meta["base_path"], "novice")
        expert_features = self.load_role_features(meta["base_path"], "expert")
        novice_labels = read_regression_labels(meta["novice_label_path"])
        expert_labels = read_regression_labels(meta["expert_label_path"])
        num_frames = min(
            novice_features.shape[0],
            expert_features.shape[0],
            novice_labels.shape[0],
            expert_labels.shape[0],
        )
        novice_features = preprocess_role_features(
            novice_features[:num_frames],
            self.modalities,
            self.dims,
            self.args,
        )
        expert_features = preprocess_role_features(
            expert_features[:num_frames],
            self.modalities,
            self.dims,
            self.args,
        )
        return {
            "novice_features": novice_features,
            "expert_features": expert_features,
            "novice_labels": novice_labels[:num_frames],
            "expert_labels": expert_labels[:num_frames],
            "num_frames": num_frames,
        }

    def _cached_pair(self, pair_id):
        if self.preload_sequences:
            return self.sequence_cache[pair_id]
        if self.cache_size <= 0:
            return self._load_pair(pair_id)
        cached = self.sequence_cache.get(pair_id)
        if cached is not None:
            self.sequence_cache.move_to_end(pair_id)
            return cached
        loaded = self._load_pair(pair_id)
        self.sequence_cache[pair_id] = loaded
        while len(self.sequence_cache) > self.cache_size:
            self.sequence_cache.popitem(last=False)
        return loaded

    def process_data(self):
        pairs = self.label_pairs()
        if not pairs:
            raise FileNotFoundError(f"No NoXi novice/expert label pairs found under: {self.data_dir}")
        _, core_length, _ = dense_lengths(self.args)
        stride = overlap_core_stride(self.args)
        for session_id, (base_path, novice_label_path, expert_label_path) in tqdm(
            pairs.items(),
            desc="Indexing " + self.phase + " overlap data",
        ):
            pair_id = f"{self.dataset_name}:{self.phase}:{session_id}"
            self.pair_metadata[pair_id] = {
                "base_path": base_path,
                "novice_label_path": novice_label_path,
                "expert_label_path": expert_label_path,
            }
            pair = self._load_pair(pair_id)
            if self.preload_sequences:
                self.sequence_cache[pair_id] = pair
            starts = core_start_indices(pair["num_frames"], core_length, stride)
            for core_start in starts:
                self.samples.append(
                    {
                        "pair_id": pair_id,
                        "core_start": int(core_start),
                        "num_frames": int(pair["num_frames"]),
                        "novice_key": f"{self.dataset_name}:{self.phase}:{session_id}:novice",
                        "expert_key": f"{self.dataset_name}:{self.phase}:{session_id}:expert",
                    }
                )
            if not self.preload_sequences:
                self.sequence_cache.clear()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        pair = self._cached_pair(sample["pair_id"])
        novice = build_overlap_window(
            pair["novice_features"],
            pair["novice_labels"],
            sample["core_start"],
            sample["novice_key"],
            self.args,
        )
        expert = build_overlap_window(
            pair["expert_features"],
            pair["expert_labels"],
            sample["core_start"],
            sample["expert_key"],
            self.args,
        )
        return (
            torch.from_numpy(novice["inputs"]).float(),
            torch.from_numpy(novice["labels"]).float(),
            torch.from_numpy(expert["inputs"]).float(),
            torch.from_numpy(expert["labels"]).float(),
            int(novice["core_start"]),
            int(novice["seq_len"]),
            novice["key"],
            int(expert["core_start"]),
            int(expert["seq_len"]),
            expert["key"],
        )



class OverlapDomainLabeledDataset(Dataset):
    """Attach a dataset/domain id while preserving overlap metadata."""

    def __init__(self, dataset, domain_label):
        self.dataset = dataset
        self.domain_label = int(domain_label)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        a_inputs, a_labels, b_inputs, b_labels, *metadata = self.dataset[index]
        return (
            a_inputs,
            a_labels,
            b_inputs,
            b_labels,
            self.domain_label,
            *metadata,
        )


def build_overlap_custom_dataset(dataset_name, path, modalities, dims, phase, args, session_names=None):
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Dataset split path does not exist: {path}")
    lazy_load = bool(getattr(args, "overlap_lazy_load", True))
    dataset_cls = LazyNoxiOverlapPairDataset if lazy_load else NoxiOverlapPairDataset
    if lazy_load:
        print(
            f"[INFO] Indexed overlap loading enabled for {dataset_display_name(dataset_name)} "
            f"{os.path.basename(path)}; preload_sequences={overlap_preload_sequences(args)}, "
            f"cache_size={overlap_cache_size(args)}"
        )
    return dataset_cls(
        path,
        dataset_name,
        modalities,
        phase,
        dims,
        args,
        session_names=session_names,
    )


def build_overlap_dataset_from_paths(
    dataset_name,
    split_paths,
    session_names,
    phase,
    modalities,
    dims,
    args,
    use_domain_labels,
):
    requested_sessions = None if session_names is None else {str(name) for name in session_names}
    parts = []
    names = []
    for path in split_paths:
        selected_sessions = None
        if requested_sessions is not None:
            selected_sessions = sorted(
                requested_sessions & set(numeric_session_names(path)),
                key=lambda name: int(name),
            )
            if not selected_sessions:
                continue
        dataset = build_overlap_custom_dataset(
            dataset_name,
            path,
            modalities,
            dims,
            f"{phase}_{os.path.basename(path)}",
            args,
            session_names=selected_sessions,
        )
        if use_domain_labels:
            dataset = OverlapDomainLabeledDataset(
                dataset,
                domain_label=DOMAIN_LABELS[dataset_name],
            )
        parts.append(dataset)
        session_text = "all" if selected_sessions is None else ",".join(selected_sessions)
        names.append(
            f"{dataset_display_name(dataset_name)} {os.path.basename(path)} sessions={session_text}"
        )
    if not parts:
        split_names = ", ".join(os.path.basename(path) for path in split_paths)
        raise FileNotFoundError(
            f"No sessions from {dataset_display_name(dataset_name)} matched {phase} in {split_names}."
        )
    return (parts[0] if len(parts) == 1 else ConcatDataset(parts)), names


def build_overlap_fold_datasets(args, modalities, dims, use_domain_labels, paths):
    train_parts = []
    train_names = []
    fold_cache = {}

    def get_fold_sets(dataset_name):
        if dataset_name not in fold_cache:
            fold_cache[dataset_name] = fold_session_sets(paths, dataset_name, args)
        return fold_cache[dataset_name]

    for dataset_name in args.train_datasets:
        if dataset_name == args.val_dataset:
            train_sessions, _ = get_fold_sets(dataset_name)
            dataset, names = build_overlap_dataset_from_paths(
                dataset_name,
                [paths[dataset_name]["train"], paths[dataset_name]["val"]],
                train_sessions,
                f"{dataset_name}_fold_train_overlap",
                modalities,
                dims,
                args,
                use_domain_labels,
            )
            train_parts.append(dataset)
            train_names.extend(names)
        else:
            for split in ("train", "val"):
                dataset, names = build_overlap_dataset_from_paths(
                    dataset_name,
                    [paths[dataset_name][split]],
                    None,
                    f"{dataset_name}_{split}_overlap",
                    modalities,
                    dims,
                    args,
                    use_domain_labels,
                )
                train_parts.append(dataset)
                train_names.extend(names)

    if not train_parts:
        raise ValueError("No training split was selected.")

    _, val_sessions = get_fold_sets(args.val_dataset)
    val_dataset, val_names = build_overlap_dataset_from_paths(
        args.val_dataset,
        [paths[args.val_dataset]["train"], paths[args.val_dataset]["val"]],
        val_sessions,
        f"{args.val_dataset}_fold_val_overlap",
        modalities,
        dims,
        args,
        use_domain_labels,
    )
    train_dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    print(f"[INFO] Five-fold overlap validation enabled: fold={args.fold_index}/{args.num_folds}")
    print(f"[INFO] Overlap train splits: {', '.join(train_names)}")
    print(f"[INFO] Overlap val split: {', '.join(val_names)}")
    return train_dataset, val_dataset


def build_overlap_datasets(args, modalities, dims, use_domain_labels):
    paths = noxi_paths(args.data_root)
    if getattr(args, "five_fold_enabled", False):
        train_dataset, val_dataset = build_overlap_fold_datasets(args, modalities, dims, use_domain_labels, paths)
        return apply_normalization_if_needed(args, train_dataset, val_dataset)

    split_cache = {}

    def get_split(dataset_name, split):
        key = (dataset_name, split)
        if key not in split_cache:
            dataset = build_overlap_custom_dataset(
                dataset_name,
                paths[dataset_name][split],
                modalities,
                dims,
                f"{dataset_name}_{split}_overlap",
                args,
            )
            if use_domain_labels:
                dataset = OverlapDomainLabeledDataset(
                    dataset,
                    domain_label=DOMAIN_LABELS[dataset_name],
                )
            split_cache[key] = dataset
        return split_cache[key]

    train_parts = []
    train_names = []
    for dataset_name in args.train_datasets:
        train_parts.append(get_split(dataset_name, "train"))
        train_names.append(f"{dataset_display_name(dataset_name)} train")
        if dataset_name != args.val_dataset:
            train_parts.append(get_split(dataset_name, "val"))
            train_names.append(f"{dataset_display_name(dataset_name)} val")

    if not train_parts:
        raise ValueError("No training split was selected.")
    val_dataset = get_split(args.val_dataset, "val")
    train_dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    train_dataset, val_dataset = apply_normalization_if_needed(args, train_dataset, val_dataset)
    print(f"[INFO] Overlap train splits: {', '.join(train_names)}")
    print(f"[INFO] Overlap val split: {dataset_display_name(args.val_dataset)} val")
    return train_dataset, val_dataset
