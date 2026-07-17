"""PinSoRo session windows for SEST classification."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from evaluation_utils import align_context_to_target, load_feature_stack
from shared_data import (
    core_starts,
    discover_roles,
    make_dense_labels,
    make_window,
    numeric_session_dirs,
    read_classification_labels,
)


def clip_features(features, modalities, dims, ranges):
    output = features.copy()
    start = 0
    for modality, dim in zip(modalities, dims):
        end = start + int(dim)
        name = modality.lower()
        for key, bounds in ranges.items():
            if key.lower() in name:
                output[:, start:end] = np.clip(output[:, start:end], bounds[0], bounds[1])
                break
        start = end
    return output.astype(np.float32, copy=False)


class PinSoRoWindowDataset(Dataset):
    """Load complete sessions once and keep only window indices per sample."""

    def __init__(
        self,
        split_roots,
        modalities,
        dims,
        classes,
        task,
        partner_mode="role",
        env_modalities=None,
        env_dims=None,
        stride=96,
        sparse_num=3,
        require_labels=True,
        ignore_index=-100,
        clip_ranges=None,
    ):
        if partner_mode not in {"role", "env", "no_partner"}:
            raise ValueError("PinSoRo partner_mode must be role, env, or no_partner.")
        self.split_roots = [(str(name), Path(root)) for name, root in split_roots]
        self.modalities = list(modalities)
        self.dims = [int(dim) for dim in dims]
        self.classes = list(classes)
        self.task = task
        self.label_name = f"{task}_engagement"
        self.partner_mode = partner_mode
        self.env_modalities = list(env_modalities or [])
        self.env_dims = [int(dim) for dim in (env_dims or [])]
        self.stride = int(stride)
        self.sparse_num = int(sparse_num)
        self.require_labels = bool(require_labels)
        self.ignore_index = int(ignore_index)
        self.clip_ranges = dict(clip_ranges or {})
        self.sessions = []
        self.records = []
        self._load()

    @staticmethod
    def target_roles(split_name):
        return ("purple", "yellow") if split_name == "cc" else ("purple",)

    def _load(self):
        for split_name, root in self.split_roots:
            if split_name not in {"cc", "cr"}:
                raise ValueError(f"Unknown PinSoRo split: {split_name}")
            for session_dir in numeric_session_dirs(root):
                available_roles = discover_roles(session_dir, self.modalities[0], "")
                available_roles = [role for role in available_roles if role in {"purple", "yellow"}]
                for role in self.target_roles(split_name):
                    if role not in available_roles:
                        raise FileNotFoundError(f"Missing target role features: {session_dir}/{role}")
                    target = load_feature_stack(session_dir, role, self.modalities, self.dims)
                    if self.clip_ranges:
                        target = clip_features(target, self.modalities, self.dims, self.clip_ranges)
                    partner = None
                    if self.partner_mode == "role":
                        partner_role = "yellow" if role == "purple" else "purple"
                        if partner_role not in available_roles:
                            raise FileNotFoundError(
                                f"Missing role partner {partner_role} for {session_dir}/{role}"
                            )
                        partner = load_feature_stack(session_dir, partner_role, self.modalities, self.dims)
                        if self.clip_ranges:
                            partner = clip_features(partner, self.modalities, self.dims, self.clip_ranges)
                    elif self.partner_mode == "env":
                        partner = load_feature_stack(session_dir, "env", self.env_modalities, self.env_dims)
                        if self.clip_ranges:
                            partner = clip_features(
                                partner, self.env_modalities, self.env_dims, self.clip_ranges
                            )
                    labels = None
                    if self.require_labels:
                        label_path = session_dir / f"{role}.{self.label_name}.annotation.csv"
                        labels = read_classification_labels(
                            label_path, self.classes, ignore_index=self.ignore_index
                        )
                    lengths = [target.shape[0]]
                    if labels is not None:
                        lengths.append(labels.shape[0])
                    length = min(lengths)
                    target = target[:length]
                    if partner is not None:
                        partner = align_context_to_target(partner, length)
                    if labels is None:
                        labels = np.full(length, self.ignore_index, dtype=np.int64)
                    else:
                        labels = labels[:length]
                    session_index = len(self.sessions)
                    self.sessions.append(
                        {
                            "split": split_name,
                            "name": session_dir.name,
                            "role": role,
                            "target": target,
                            "partner": partner,
                            "labels": labels,
                            "length": length,
                        }
                    )
                    for start in core_starts(length, core_length=96, stride=self.stride):
                        self.records.append((session_index, int(start)))
        if not self.records:
            raise ValueError("No PinSoRo windows were created.")

    def class_counts(self):
        counts = np.zeros(len(self.classes), dtype=np.int64)
        for session in self.sessions:
            valid = session["labels"] != self.ignore_index
            counts += np.bincount(session["labels"][valid], minlength=len(self.classes))
        return counts

    def feature_min_max(self):
        target_arrays = [session["target"] for session in self.sessions]
        target_min = np.minimum.reduce([array.min(axis=0) for array in target_arrays])
        target_max = np.maximum.reduce([array.max(axis=0) for array in target_arrays])
        partner_arrays = [session["partner"] for session in self.sessions if session["partner"] is not None]
        if self.partner_mode == "env":
            partner_min = np.minimum.reduce([array.min(axis=0) for array in partner_arrays])
            partner_max = np.maximum.reduce([array.max(axis=0) for array in partner_arrays])
        else:
            partner_min = target_min
            partner_max = target_max
        return tuple(np.asarray(value, dtype=np.float32) for value in (target_min, target_max, partner_min, partner_max))

    def apply_min_max(self, target_min, target_max, partner_min=None, partner_max=None):
        for session in self.sessions:
            session["target"] = (
                (session["target"] - target_min) / (target_max - target_min + 1e-8)
            ).astype(np.float32)
            if session["partner"] is not None:
                minimum = target_min if partner_min is None else partner_min
                maximum = target_max if partner_max is None else partner_max
                session["partner"] = (
                    (session["partner"] - minimum) / (maximum - minimum + 1e-8)
                ).astype(np.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        session_index, start = self.records[index]
        session = self.sessions[session_index]
        partner = session["partner"]
        return {
            "target": torch.from_numpy(
                make_window(session["target"], start, sparse_num=self.sparse_num)
            ).float(),
            "partner": (
                torch.from_numpy(make_window(partner, start, sparse_num=self.sparse_num)).float()
                if partner is not None
                else torch.zeros(0, dtype=torch.float32)
            ),
            "labels": torch.from_numpy(
                make_dense_labels(
                    session["labels"], start, ignore_index=self.ignore_index
                )
            ).long(),
            "split": session["split"],
            "session": session["name"],
            "role": session["role"],
            "start": start,
            "length": session["length"],
        }
