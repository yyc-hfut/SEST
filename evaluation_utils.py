# -*- coding: utf-8 -*-
"""Shared helpers for generating MultiMediate test prediction files."""

import csv
import glob
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


CORE_LENGTH = 32
CONTEXT_LENGTH = 32


def read_feature_file(path):
    """Read one SSI stream or NumPy feature file as float32."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature file: {path}")
    if path.suffix == ".npy":
        data = np.load(path)
    elif path.suffix == ".stream":
        from ssi_stream_utils import Stream

        data = Stream().load(str(path)).data
    else:
        raise ValueError(f"Unsupported feature format: {path}")
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise ValueError(f"Expected a 2D feature array, got shape={data.shape}: {path}")
    return np.nan_to_num(data).astype(np.float32, copy=False)


def role_feature_path(session_dir, role, modality):
    """Resolve role-prefixed feature suffixes such as '.clip.stream'."""

    session_dir = Path(session_dir)
    if "{role}" in modality:
        return session_dir / modality.format(role=role)
    if modality.startswith(f"{role}."):
        return session_dir / modality
    return session_dir / f"{role}{modality}"


def load_feature_stack(session_dir, role, modalities, dims):
    """Load and concatenate one role's configured modalities."""

    features = []
    shapes = {}
    for modality in modalities:
        path = role_feature_path(session_dir, role, modality)
        data = read_feature_file(path)
        features.append(data)
        shapes[modality] = tuple(data.shape)
    return concatenate_feature_arrays(features, dims, f"{session_dir}/{role}", shapes)


def concatenate_feature_arrays(features, dims, source, shapes):
    if not features:
        raise ValueError(f"No features configured for {source}.")
    if len(features) != len(dims):
        raise ValueError(f"Feature/dimension count mismatch for {source}.")
    num_frames = min(feature.shape[0] for feature in features)
    combined = np.concatenate([feature[:num_frames] for feature in features], axis=1)
    expected_dim = sum(dims)
    if combined.shape[1] != expected_dim:
        raise ValueError(
            f"Feature dim mismatch for {source}: config sum={expected_dim}, "
            f"actual={combined.shape[1]}, shapes={shapes}."
        )
    return combined.astype(np.float32, copy=False)


def align_context_to_target(context, target_frames):
    """Trim or edge-pad context while preserving the target output length."""

    if context.shape[0] == target_frames:
        return context
    if context.shape[0] > target_frames:
        return context[:target_frames]
    if context.shape[0] == 0:
        raise ValueError("Cannot align an empty context feature sequence.")
    pad = np.repeat(context[-1:, :], target_frames - context.shape[0], axis=0)
    return np.concatenate((context, pad), axis=0)


def context_window_lengths(sparse=False, sparse_num=3, dense_window_scale=None):
    """Return dense-frame context/core/window lengths for SEST windows."""

    scale = int(dense_window_scale if dense_window_scale is not None else (sparse_num if sparse else 1))
    context_length = CONTEXT_LENGTH * scale
    core_length = CORE_LENGTH * scale
    window_length = context_length * 2 + core_length
    return context_length, core_length, window_length


def core_start_indices(num_frames, core_length, core_stride):
    """Build core starts and append a tail start so final frames are covered."""

    if core_stride < 1:
        raise ValueError(f"core_stride must be >= 1, got {core_stride}")
    if num_frames <= 0:
        return []
    if num_frames <= core_length:
        return [0]
    starts = list(range(0, num_frames - core_length + 1, core_stride))
    tail_start = max(0, num_frames - core_length)
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)
    return starts


def slice_context_window(features, start, end, pad_mode):
    """Slice [start:end] and pad outside sequence bounds."""

    length = end - start
    if length <= 0:
        raise ValueError(f"Invalid context window: start={start}, end={end}")
    if features.shape[0] == 0:
        raise ValueError("Cannot build context windows from an empty sequence.")

    pieces = []
    if start < 0:
        pad_length = -start
        if pad_mode == "edge":
            pieces.append(np.repeat(features[:1], pad_length, axis=0))
        elif pad_mode == "zero":
            pieces.append(np.zeros((pad_length, features.shape[1]), dtype=np.float32))
        else:
            raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    valid_start = max(0, start)
    valid_end = min(features.shape[0], end)
    if valid_end > valid_start:
        pieces.append(features[valid_start:valid_end])

    if end > features.shape[0]:
        pad_length = end - features.shape[0]
        if pad_mode == "edge":
            pieces.append(np.repeat(features[-1:], pad_length, axis=0))
        elif pad_mode == "zero":
            pieces.append(np.zeros((pad_length, features.shape[1]), dtype=np.float32))
        else:
            raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    window = np.concatenate(pieces, axis=0) if pieces else features[:0]
    if window.shape[0] < length:
        missing = length - window.shape[0]
        if pad_mode == "edge":
            window = np.concatenate((window, np.repeat(features[-1:], missing, axis=0)), axis=0)
        else:
            window = np.concatenate((window, np.zeros((missing, features.shape[1]), dtype=np.float32)), axis=0)
    elif window.shape[0] > length:
        window = window[:length]
    return window.astype(np.float32, copy=False)


def make_overlap_context_windows(
    features,
    sparse=False,
    sparse_num=3,
    pad_mode="edge",
    core_stride=None,
    dense_window_scale=None,
):
    """Build possibly-overlapping SEST windows and return their core starts."""

    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"Expected non-empty [time, feature] input, got {features.shape}.")
    context_length, core_length, window_length = context_window_lengths(
        sparse=sparse,
        sparse_num=sparse_num,
        dense_window_scale=dense_window_scale,
    )
    if core_stride is None:
        core_stride = core_length
    core_stride = int(core_stride)
    num_frames = features.shape[0]
    starts = core_start_indices(num_frames, core_length, core_stride)
    windows = []
    for core_start in starts:
        start = core_start - context_length
        end = core_start + core_length + context_length
        window = slice_context_window(features, start, end, pad_mode)
        if window.shape[0] != window_length:
            raise ValueError(
                f"Context window length mismatch: got {window.shape[0]}, expected {window_length}."
            )
        if sparse:
            window = window[::sparse_num]
        windows.append(window.astype(np.float32, copy=False))
    return np.stack(windows), num_frames, np.asarray(starts, dtype=np.int64)


def normalize_windows(windows, minimum, maximum, name):
    """Apply feature-wise Min-Max statistics to batched windows."""

    minimum = np.asarray(minimum, dtype=np.float32)
    maximum = np.asarray(maximum, dtype=np.float32)
    if minimum.ndim != 1 or maximum.ndim != 1:
        raise ValueError(f"{name} Min-Max arrays must be one-dimensional.")
    if windows.shape[-1] != minimum.shape[0] or minimum.shape != maximum.shape:
        raise ValueError(
            f"{name} normalization dim mismatch: windows={windows.shape[-1]}, "
            f"min={minimum.shape}, max={maximum.shape}."
        )
    return (windows - minimum) / (maximum - minimum + 1e-8)


def load_normalization_stats(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Normalization statistics do not exist: {path}")
    with np.load(path) as stats:
        result = {key: stats[key] for key in stats.files}
    if "global_min" not in result or "global_max" not in result:
        raise ValueError(f"Missing global_min/global_max in normalization file: {path}")
    return result


def infer_normalization_stats_paths(checkpoints, explicit_path=None):
    """Return one Min-Max stats path per checkpoint.

    When checkpoint ensembling spans multiple run folders, each checkpoint is
    paired with the ``global_min_max.npz`` saved next to it.  Passing an explicit
    stats path keeps the old behavior and reuses that file for every checkpoint.
    """

    if explicit_path:
        explicit = Path(explicit_path).expanduser()
        if explicit.is_dir():
            explicit = explicit / "global_min_max.npz"
        return [explicit for _ in checkpoints]

    paths = []
    missing = []
    for checkpoint in checkpoints:
        stats_path = Path(checkpoint).resolve().parent / "global_min_max.npz"
        if not stats_path.is_file():
            missing.append(str(stats_path))
        paths.append(stats_path)
    if missing:
        raise FileNotFoundError(
            "Could not automatically find normalization stats next to every checkpoint. "
            "Missing: " + ", ".join(missing)
        )
    return paths


def resolve_checkpoint_paths(values, checkpoint_prefix=None):
    """Resolve checkpoint file names against an optional absolute run directory."""

    prefix = None
    if checkpoint_prefix:
        prefix = Path(os.path.expanduser(checkpoint_prefix))
        if not prefix.is_absolute():
            raise ValueError(
                f"--checkpoint-prefix must be an absolute path: {checkpoint_prefix}"
            )
        if not prefix.is_dir():
            raise FileNotFoundError(
                f"Checkpoint prefix directory does not exist: {prefix}"
            )
    checkpoints = []
    for raw_value in values:
        cleaned = str(raw_value).strip().strip("[]")
        for item in cleaned.split(","):
            item = item.strip().strip("'\"")
            if not item:
                continue
            expanded = Path(os.path.expanduser(item))
            search_path = expanded if expanded.is_absolute() or prefix is None else prefix / expanded
            search_text = str(search_path)
            matches = sorted(glob.glob(search_text))
            if glob.has_magic(search_text) and not matches:
                raise FileNotFoundError(
                    f"Checkpoint pattern matched no files: {search_text}"
                )
            candidates = matches if matches else [search_text]
            for candidate in candidates:
                path = Path(candidate)
                if not path.is_file():
                    raise FileNotFoundError(f"Checkpoint does not exist: {path}")
                path = str(path)
                if path not in checkpoints:
                    checkpoints.append(path)
    if not checkpoints:
        raise ValueError("At least one checkpoint must be provided.")
    return checkpoints


def clean_state_dict(state_dict):
    """Remove wrapper prefixes from DataParallel/torch.compile checkpoints."""

    cleaned = {}
    prefixes = ("module.", "_orig_mod.")
    for key, value in state_dict.items():
        clean_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
                    changed = True
        cleaned[clean_key] = value
    return cleaned


def load_checkpoint(model, checkpoint, device):
    """Load a state-dict checkpoint into an already constructed model."""

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    payload = torch.load(checkpoint, map_location=device)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload: {checkpoint}")
    model.load_state_dict(clean_state_dict(payload), strict=True)
    model.eval()
    return model


def infer_dataset_embedding_count(checkpoints):
    """Infer num_datasets from checkpoint dataset_embedding parameters."""

    inferred = None
    for checkpoint in checkpoints:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported checkpoint payload: {checkpoint}")
        state_dict = clean_state_dict(payload)
        if "dataset_embedding" not in state_dict:
            continue
        count = int(state_dict["dataset_embedding"].shape[0])
        if inferred is None:
            inferred = count
        elif inferred != count:
            raise ValueError(
                "Ensemble checkpoints use different dataset_embedding counts: "
                f"{inferred} vs {count} in {checkpoint}."
            )
    return inferred


def predict_ensemble(models, arrays, forward_batch, device, batch_size, num_workers):
    """Average outputs while keeping only one ensemble model on GPU."""

    tensors = [torch.from_numpy(array).float() for array in arrays]
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    summed = None
    for model in models:
        model = model.to(device)
        model.eval()
        batches = []
        with torch.no_grad():
            for batch in loader:
                batch = tuple(item.to(device) for item in batch)
                output = forward_batch(model, batch)
                batches.append(output.detach().cpu().numpy())
        model_output = np.concatenate(batches, axis=0)
        summed = model_output if summed is None else summed + model_output
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if summed is None:
        raise ValueError("At least one checkpoint is required for evaluation.")
    return summed / len(models)


def print_ensemble_summary(checkpoints):
    print(
        f"[ENSEMBLE] {len(checkpoints)} checkpoint(s); "
        "each model is evaluated separately and outputs are averaged."
    )
    for index, checkpoint in enumerate(checkpoints, start=1):
        print(f"[ENSEMBLE] {index}: {checkpoint}")


def expected_session_dirs(data_dir, expected_sessions):
    """Resolve the official session list and fail clearly on missing folders."""

    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Test data directory does not exist: {data_dir}")
    missing = [session for session in expected_sessions if not (data_dir / session).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing expected test session folders under {data_dir}: {', '.join(missing)}"
        )
    return [data_dir / session for session in expected_sessions]


def numeric_session_dirs(data_dir):
    """Return every numeric session folder in a validation split."""

    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Validation data directory does not exist: {data_dir}")
    sessions = sorted(
        (path for path in data_dir.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: path.name,
    )
    if not sessions:
        raise FileNotFoundError(f"No numeric validation session folders under: {data_dir}")
    return sessions


def resolve_validation_data_dir(test_data_dir, explicit_path=None):
    """Resolve a validation split next to a test split."""

    if explicit_path:
        validation_dir = Path(explicit_path)
        if not validation_dir.is_dir():
            raise FileNotFoundError(
                f"Validation data directory does not exist: {validation_dir}"
            )
        return validation_dir

    test_dir = Path(test_data_dir)
    name = test_dir.name.lower()
    candidate_names = {
        "test-cc": ("val-cc",),
        "test-cr": ("val-cr",),
        "test-base": ("val-base", "val"),
        "test-additional": ("val-additional",),
        "test": ("val_new", "val"),
        "test_new": ("val_new", "val"),
    }.get(name, ())
    if not candidate_names and name.startswith("test-"):
        candidate_names += (f"val-{name[5:]}",)

    checked = []
    for candidate_name in dict.fromkeys(candidate_names):
        candidate = test_dir.parent / candidate_name
        checked.append(str(candidate))
        if candidate.is_dir() and candidate.resolve() != test_dir.resolve():
            return candidate
    raise FileNotFoundError(
        "Validation is enabled by default, but no validation split could be "
        f"inferred next to {test_dir}. Pass --validation-data-dir explicitly. "
        f"Checked: {', '.join(checked) or '(no standard candidates)'}"
    )


def read_regression_labels(path):
    """Read engagement regression labels using the training-time invalid-value rule."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation label file: {path}")
    raw_labels = np.atleast_1d(np.genfromtxt(path, delimiter="\n", dtype=str))
    values = []
    for raw_label in raw_labels:
        try:
            value = float(raw_label)
        except (TypeError, ValueError):
            value = 0.0
        values.append(value if np.isfinite(value) else 0.0)
    return np.asarray(values, dtype=np.float32)


def concordance_correlation_coefficient(y_true, y_pred, eps=1e-8):
    """Compute CCC after dropping non-finite label/prediction pairs."""

    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"CCC shape mismatch: labels={y_true.shape}, predictions={y_pred.shape}")
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if y_true.size == 0:
        raise ValueError("Cannot compute CCC without valid samples.")
    mean_true = y_true.mean()
    mean_pred = y_pred.mean()
    var_true = y_true.var()
    var_pred = y_pred.var()
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    return float(
        (2.0 * covariance)
        / (var_true + var_pred + (mean_true - mean_pred) ** 2 + eps)
    )


def write_prediction_csv(path, values, overwrite=False):
    """Write one headerless, one-value-per-row submission CSV."""

    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Prediction file already exists: {path}. Pass --overwrite to replace it.")
    rows = []
    for value in values:
        if isinstance(value, (np.floating, float)):
            if not np.isfinite(value):
                raise ValueError(f"Non-finite prediction for {path}: {value}")
            rows.append([f"{float(value):.10g}"])
        else:
            text = str(value)
            if not text:
                raise ValueError(f"Empty classification prediction for {path}.")
            rows.append([text])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)


def choose_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device
