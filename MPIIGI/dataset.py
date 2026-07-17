"""Session-grouped MPIIGI windows for SEST."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from evaluation_utils import load_feature_stack
from shared_data import (
    GeminiTable,
    core_starts,
    discover_roles,
    make_dense_labels,
    make_window,
    numeric_session_dirs,
    read_regression_labels,
)


LABEL_SUFFIX = ".engagement.annotation.csv"


class MPIIGIWindowDataset(Dataset):
    """Keep complete sessions in memory and index windows by session and role."""

    def __init__(
        self,
        root,
        modalities,
        dims,
        partner_mode="mean",
        use_gemini=True,
        gemini_suffix=".gemini_avt_288_stride288.npz",
        gemini_missing="nearest",
        stride=288,
        sparse_num=3,
        require_labels=True,
    ):
        if partner_mode == "role":
            partner_mode = "mean"
        if partner_mode not in {"mean", "random", "no_partner"}:
            raise ValueError("MPIIGI partner_mode must be mean, random, or no_partner.")
        self.root = Path(root)
        self.modalities = list(modalities)
        self.dims = [int(dim) for dim in dims]
        self.partner_mode = partner_mode
        self.use_gemini = bool(use_gemini)
        self.gemini_suffix = gemini_suffix
        self.gemini_missing = gemini_missing
        self.stride = int(stride)
        self.sparse_num = int(sparse_num)
        self.require_labels = bool(require_labels)
        self.random_seed = 0
        self.random_epoch = 0
        self.sessions = []
        self.records = []
        self.gemini_dim = 0
        self._load()

    def _target_roles(self, session_dir, feature_roles):
        if not self.require_labels:
            return feature_roles
        roles = []
        for path in session_dir.glob(f"subjectPos*{LABEL_SUFFIX}"):
            role = path.name[: -len(LABEL_SUFFIX)]
            if role in feature_roles:
                roles.append(role)
        return sorted(set(roles))

    def _load(self):
        for session_dir in numeric_session_dirs(self.root):
            feature_roles = discover_roles(session_dir, self.modalities[0], "subjectPos")
            target_roles = self._target_roles(session_dir, feature_roles)
            if not target_roles:
                if self.require_labels:
                    print(f"[WARNING] Skipping MPIIGI session without annotated targets: {session_dir}")
                    continue
                raise FileNotFoundError(f"No subjectPos features found in {session_dir}")
            features = {
                role: load_feature_stack(session_dir, role, self.modalities, self.dims)
                for role in feature_roles
            }
            labels = {}
            for role in target_roles:
                if self.require_labels:
                    labels[role] = read_regression_labels(session_dir / f"{role}{LABEL_SUFFIX}")
            lengths = [array.shape[0] for array in features.values()]
            lengths.extend(array.shape[0] for array in labels.values())
            length = min(lengths)
            features = {role: array[:length] for role, array in features.items()}
            labels = {role: array[:length] for role, array in labels.items()}
            partners = {}
            if self.partner_mode == "mean":
                feature_sum = np.sum(np.stack(list(features.values())), axis=0, dtype=np.float32)
                for role in target_roles:
                    other_count = len(feature_roles) - 1
                    if other_count < 1:
                        raise ValueError(f"No MPIIGI partner is available for {session_dir}/{role}")
                    partners[role] = ((feature_sum - features[role]) / other_count).astype(np.float32)
            gemini = {}
            if self.use_gemini:
                for role in feature_roles:
                    table = GeminiTable(session_dir / f"{role}{self.gemini_suffix}")
                    if self.gemini_dim and table.dim != self.gemini_dim:
                        raise ValueError(
                            f"Gemini dim mismatch: expected {self.gemini_dim}, got {table.dim} in {table.path}"
                        )
                    self.gemini_dim = table.dim
                    gemini[role] = table
            session_index = len(self.sessions)
            self.sessions.append(
                {
                    "name": session_dir.name,
                    "roles": feature_roles,
                    "features": features,
                    "partners": partners,
                    "labels": labels,
                    "gemini": gemini,
                    "length": length,
                }
            )
            for role in target_roles:
                for start in core_starts(length, core_length=96, stride=self.stride):
                    self.records.append((session_index, role, int(start)))
        if not self.records:
            raise ValueError(f"No MPIIGI windows were created from {self.root}")

    def feature_min_max(self):
        arrays = []
        for session in self.sessions:
            arrays.extend(session["features"].values())
        minimum = np.minimum.reduce([array.min(axis=0) for array in arrays]).astype(np.float32)
        maximum = np.maximum.reduce([array.max(axis=0) for array in arrays]).astype(np.float32)
        return minimum, maximum

    def apply_min_max(self, minimum, maximum):
        minimum = np.asarray(minimum, dtype=np.float32)
        maximum = np.asarray(maximum, dtype=np.float32)
        for session in self.sessions:
            session["features"] = {
                role: ((array - minimum) / (maximum - minimum + 1e-8)).astype(np.float32)
                for role, array in session["features"].items()
            }
            if self.partner_mode == "mean":
                session["partners"] = {
                    role: ((array - minimum) / (maximum - minimum + 1e-8)).astype(np.float32)
                    for role, array in session["partners"].items()
                }

    def __len__(self):
        return len(self.records)

    def set_random_state(self, seed, epoch=0):
        """Set deterministic random-partner selection for one training epoch."""

        self.random_seed = int(seed)
        self.random_epoch = int(epoch)

    def _random_partner_role(self, session_index, role, start, partner_roles):
        role_value = sum((index + 1) * ord(char) for index, char in enumerate(role))
        value = (
            self.random_seed * 1000003
            + self.random_epoch * 9176
            + session_index * 6113
            + int(start) * 3571
            + role_value
        ) & 0xFFFFFFFF
        value = (1664525 * value + 1013904223) & 0xFFFFFFFF
        return partner_roles[value % len(partner_roles)]

    def __getitem__(self, index):
        session_index, role, start = self.records[index]
        session = self.sessions[session_index]
        target = session["features"][role]
        partner = None
        partner_roles = [name for name in session["roles"] if name != role]
        selected_partner_roles = []
        if self.partner_mode == "mean":
            partner = session["partners"][role]
            selected_partner_roles = partner_roles
        elif self.partner_mode == "random":
            if not partner_roles:
                raise ValueError(f"No MPIIGI partner is available for {session['name']}/{role}")
            selected_role = self._random_partner_role(session_index, role, start, partner_roles)
            partner = session["features"][selected_role]
            selected_partner_roles = [selected_role]
        labels = session["labels"].get(role)
        if labels is None:
            labels = np.zeros(session["length"], dtype=np.float32)
        target_gemini = np.zeros(0, dtype=np.float32)
        partner_gemini = np.zeros(0, dtype=np.float32)
        if self.use_gemini:
            target_gemini = session["gemini"][role].get(start, self.gemini_missing)
            if self.partner_mode in {"mean", "random"}:
                partner_gemini = np.mean(
                    np.stack(
                        [
                            session["gemini"][name].get(start, self.gemini_missing)
                            for name in selected_partner_roles
                        ]
                    ),
                    axis=0,
                    dtype=np.float32,
                )
        sample = {
            "target": torch.from_numpy(make_window(target, start, sparse_num=self.sparse_num)).float(),
            "labels": torch.from_numpy(make_dense_labels(labels, start)).float(),
            "target_gemini": torch.from_numpy(target_gemini).float(),
            "partner_gemini": torch.from_numpy(partner_gemini).float(),
            "session": session["name"],
            "role": role,
            "start": start,
            "length": session["length"],
        }
        if partner is not None:
            sample["partner"] = torch.from_numpy(make_window(partner, start, sparse_num=self.sparse_num)).float()
        else:
            sample["partner"] = torch.zeros(0, dtype=torch.float32)
        return sample
