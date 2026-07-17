# -*- coding: utf-8 -*-
"""Gemini feature adapters for NoXi training."""

import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from src.noxi_train_data import noxi_paths


class GeminiWindowStore:
    """Load role-specific Gemini window embeddings and index them by core_start."""

    def __init__(
        self,
        data_root,
        suffix=".gemini_avt_288_stride288.npz",
        missing="error",
        cache_size=64,
    ):
        self.data_root = data_root
        self.suffix = suffix
        self.missing = missing
        self.cache_size = max(0, int(cache_size))
        self.paths = {}
        self.cache = OrderedDict()
        self.gemini_dim = None
        self._scan_paths()
        self._infer_dim()

    def _scan_paths(self):
        paths = noxi_paths(self.data_root)
        for dataset_name, split_paths in paths.items():
            for split_name, split_path in split_paths.items():
                if not os.path.isdir(split_path):
                    continue
                for session in sorted(os.listdir(split_path)):
                    session_dir = os.path.join(split_path, session)
                    if not os.path.isdir(session_dir):
                        continue
                    for file_name in os.listdir(session_dir):
                        if not file_name.endswith(self.suffix):
                            continue
                        role = file_name[: -len(self.suffix)]
                        key = (dataset_name, split_name, session, role)
                        self.paths[key] = os.path.join(session_dir, file_name)

    def _infer_dim(self):
        for path in self.paths.values():
            with np.load(path, allow_pickle=False) as data:
                embedding = data["embedding"]
                if embedding.ndim != 2:
                    raise ValueError(f"Gemini embedding must be 2D, got {embedding.shape}: {path}")
                self.gemini_dim = int(embedding.shape[1])
                return
        raise FileNotFoundError(
            f"No Gemini feature files ending with '{self.suffix}' were found under {self.data_root}."
        )

    def _load_path(self, path):
        cached = self.cache.get(path)
        if cached is not None:
            self.cache.move_to_end(path)
            return cached
        with np.load(path, allow_pickle=False) as data:
            embedding = np.asarray(data["embedding"], dtype=np.float32)
            starts = np.asarray(data["core_starts"], dtype=np.int64).reshape(-1)
        if embedding.ndim != 2:
            raise ValueError(f"Gemini embedding must be 2D, got {embedding.shape}: {path}")
        if starts.shape[0] != embedding.shape[0]:
            raise ValueError(
                f"Gemini start/embedding count mismatch for {path}: "
                f"starts={starts.shape[0]}, embedding={embedding.shape[0]}"
            )
        index = {int(start): row for start, row in zip(starts, embedding)}
        loaded = {"embedding": embedding, "starts": starts, "index": index}
        if self.cache_size > 0:
            self.cache[path] = loaded
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return loaded

    @staticmethod
    def _split_hint(phase):
        phase = str(phase).lower()
        if "train" in phase:
            return "train"
        if "val" in phase:
            return "val"
        return None

    @staticmethod
    def parse_sample_key(sample_key):
        parts = str(sample_key).split(":")
        if len(parts) < 4:
            raise ValueError(f"Cannot parse overlap sample key: {sample_key}")
        dataset_name = parts[0]
        role = parts[-1]
        session = parts[-2]
        phase = ":".join(parts[1:-2])
        return dataset_name, phase, session, role

    def _resolve_path(self, dataset_name, phase, session, role):
        split_hint = self._split_hint(phase)
        if split_hint is not None:
            path = self.paths.get((dataset_name, split_hint, session, role))
            if path is not None:
                return path

        matches = [
            path
            for (ds, _split, sess, item_role), path in self.paths.items()
            if ds == dataset_name and sess == session and item_role == role
        ]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(
                f"Missing Gemini feature for dataset={dataset_name}, phase={phase}, "
                f"session={session}, role={role}, suffix={self.suffix}"
            )
        raise ValueError(
            f"Ambiguous Gemini feature for dataset={dataset_name}, phase={phase}, "
            f"session={session}, role={role}: {matches}"
        )

    def get(self, sample_key, core_start, sequence_length=None, core_length=96):
        dataset_name, phase, session, role = self.parse_sample_key(sample_key)
        path = self._resolve_path(dataset_name, phase, session, role)
        loaded = self._load_path(path)
        core_start = int(core_start)
        embedding = loaded["index"].get(core_start)
        if embedding is not None:
            return embedding.astype(np.float32, copy=False)

        if self.missing == "zero":
            return np.zeros(self.gemini_dim, dtype=np.float32)
        if self.missing == "nearest":
            starts = loaded["starts"]
            nearest_index = int(np.argmin(np.abs(starts - core_start)))
            return loaded["embedding"][nearest_index].astype(np.float32, copy=False)

        preview = ", ".join(str(int(value)) for value in loaded["starts"][:10])
        tail_preview = ", ".join(str(int(value)) for value in loaded["starts"][-10:])
        raise KeyError(
            f"Missing Gemini core_start={core_start} in {path}. "
            f"Available starts begin with: {preview}; end with: {tail_preview}. "
            "Use matching --overlap-core-stride or set --gemini-missing nearest/zero."
        )


class GeminiOverlapDataset(Dataset):
    """Attach target/partner Gemini embeddings to an existing overlap dataset."""

    def __init__(self, dataset, store, use_domain_labels, core_length=96):
        self.dataset = dataset
        self.store = store
        self.use_domain_labels = bool(use_domain_labels)
        self.core_length = int(core_length)
        self.gemini_dim = store.gemini_dim

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if self.use_domain_labels:
            (
                a_inputs,
                a_labels,
                b_inputs,
                b_labels,
                domain_label,
                a_start,
                a_length,
                a_key,
                b_start,
                b_length,
                b_key,
            ) = sample
        else:
            (
                a_inputs,
                a_labels,
                b_inputs,
                b_labels,
                a_start,
                a_length,
                a_key,
                b_start,
                b_length,
                b_key,
            ) = sample
            domain_label = None

        a_gemini = torch.from_numpy(
            self.store.get(a_key, a_start, sequence_length=a_length, core_length=self.core_length)
        ).float()
        b_gemini = torch.from_numpy(
            self.store.get(b_key, b_start, sequence_length=b_length, core_length=self.core_length)
        ).float()

        if self.use_domain_labels:
            return (
                a_inputs,
                a_labels,
                b_inputs,
                b_labels,
                a_gemini,
                b_gemini,
                domain_label,
                a_start,
                a_length,
                a_key,
                b_start,
                b_length,
                b_key,
            )

        return (
            a_inputs,
            a_labels,
            b_inputs,
            b_labels,
            a_gemini,
            b_gemini,
            a_start,
            a_length,
            a_key,
            b_start,
            b_length,
            b_key,
        )
