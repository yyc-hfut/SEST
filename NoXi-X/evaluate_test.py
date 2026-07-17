#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate SEST checkpoints and generate NoXi test CSV files."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
for path in (PROJECT_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


from evaluation_utils import (
    align_context_to_target,
    choose_device,
    clean_state_dict,
    concordance_correlation_coefficient,
    expected_session_dirs,
    infer_dataset_embedding_count,
    infer_normalization_stats_paths,
    load_checkpoint,
    load_feature_stack,
    load_normalization_stats,
    make_overlap_context_windows,
    normalize_windows,
    numeric_session_dirs,
    predict_ensemble,
    print_ensemble_summary,
    read_regression_labels,
    resolve_checkpoint_paths,
    resolve_validation_data_dir,
    write_prediction_csv,
)
from src.SEST import SEST
from src.noxi_feature_processing import clip_feature_blocks
from src.noxi_train_config import (
    build_args_from_config,
    dense_window_lengths,
    load_config,
    load_feature_presets,
    model_sequence_length,
    normalize_feature_preset,
    validate_training_args,
)
from src.noxi_train_data import DOMAIN_LABELS


DATASETS = {
    "noxi-base": {
        "domain": "noxi",
        "sessions": ("002", "006", "012", "018", "024", "025", "032", "033", "034", "035", "036", "037", "078", "080", "083", "084"),
    },
    "noxi-additional": {
        "domain": "noxi",
        "sessions": ("015", "016", "017", "019", "041", "051", "053", "054", "059", "060", "061", "065"),
    },
    "noxi-j": {
        "domain": "noxi_j",
        "sessions": ("127", "128", "129", "130", "131", "132", "147", "148", "149", "150"),
    },
}
ROLES = ("expert", "novice")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_DIR / "train_noxi_config.yml"))
    parser.add_argument("--dataset", choices=["auto", *sorted(DATASETS)], default="auto")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--validation-data-dir")
    parser.add_argument(
        "--checkpoint-prefix",
        "--checkpoint-file-prefix",
        "--checkpoint_file_prefix",
        dest="checkpoint_prefix",
    )
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--feature-preset", "--feature_preset", dest="feature_preset")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=256)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)
    parser.add_argument("--clip-norm", "--clip_norm", dest="clip_norm", action="store_true", default=None)
    parser.add_argument("--no-clip-norm", "--no_clip_norm", dest="clip_norm", action="store_false")
    parser.add_argument("--normalization", dest="normalization_enabled", action="store_true", default=None)
    parser.add_argument("--no-normalization", dest="normalization_enabled", action="store_false")
    parser.add_argument("--normalization-stats", "--normalization_stats", dest="normalization_stats")
    parser.add_argument("--gemini", "--use-gemini", dest="gemini_enabled", action="store_true", default=None)
    parser.add_argument("--no-gemini", dest="gemini_enabled", action="store_false")
    parser.add_argument(
        "--partner-mode",
        "--partner_mode",
        choices=["role", "no_partner"],
        default=None,
    )
    parser.add_argument(
        "--window-stride",
        "--window_stride",
        "--overlap-core-stride",
        "--overlap_core_stride",
        dest="overlap_core_stride",
        type=int,
        default=288,
    )
    parser.add_argument("--gemini-suffix", "--gemini_suffix", dest="gemini_suffix", default=None)
    parser.add_argument("--gemini-hidden-dim", "--gemini_hidden_dim", dest="gemini_hidden_dim", type=int, default=None)
    parser.add_argument("--gemini-missing", "--gemini_missing", dest="gemini_missing", choices=["error", "nearest", "zero"], default=None)
    parser.add_argument("--evaluate-validation", dest="evaluate_validation", action="store_true", default=True)
    parser.add_argument("--no-evaluate-validation", dest="evaluate_validation", action="store_false")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def infer_dataset_from_path(path):
    if not path:
        return None
    path = Path(path)
    parts = [part.lower().replace("_", "-") for part in path.parts]
    name = path.name.lower().replace("_", "-")
    parent = path.parent.name.lower().replace("_", "-")
    if "noxi-j" in parts or "noxij" in parts or parent == "noxi-j":
        return "noxi-j"
    if name in {"noxi-j", "test-j", "val-j"}:
        return "noxi-j"
    if name in {"noxi-additional", "test-additional", "val-additional"}:
        return "noxi-additional"
    if name in {"noxi-base", "test-base", "val-base"}:
        return "noxi-base"
    if name in {"test", "val"} and parent in {"noxi-j", "noxij"}:
        return "noxi-j"
    return None


def resolve_dataset_name(cli):
    inferred_output = infer_dataset_from_path(cli.output_dir)
    inferred_data = infer_dataset_from_path(cli.data_dir)
    if inferred_output and inferred_data and inferred_output != inferred_data:
        raise ValueError(
            f"--output-dir implies {inferred_output}, but --data-dir implies {inferred_data}."
        )
    inferred = inferred_output or inferred_data
    if cli.dataset == "auto":
        if inferred:
            print(f"[INFO] Auto-detected NoXi dataset: {inferred}")
            return inferred
        choices = ", ".join(sorted(DATASETS))
        raise ValueError(f"Could not infer --dataset. Please pass one of: {choices}")
    if inferred and inferred != cli.dataset:
        raise ValueError(f"--dataset {cli.dataset} does not match path-inferred dataset {inferred}.")
    return cli.dataset


def build_eval_args(cli):
    config = load_config(cli.config, str(PROJECT_DIR))
    presets = load_feature_presets(config)
    args = build_args_from_config(config, presets)
    if cli.feature_preset:
        args.feature_preset = normalize_feature_preset(cli.feature_preset, presets)
    if cli.clip_norm is not None:
        args.clip_norm = cli.clip_norm
    if cli.normalization_enabled is not None:
        args.normalization_enabled = cli.normalization_enabled
    if cli.gemini_enabled is not None:
        args.gemini_enabled = cli.gemini_enabled
    if cli.partner_mode is not None:
        args.partner_mode = cli.partner_mode
    args.use_data_parallel = False
    args.compile_model = False
    context_length, core_length, window_length = dense_window_lengths(args)
    args.overlap_context_length = context_length
    args.overlap_core_length = core_length
    args.overlap_window_length = window_length
    args.overlap_core_stride = int(cli.overlap_core_stride)
    if cli.gemini_suffix is not None:
        args.gemini_suffix = cli.gemini_suffix
    if cli.gemini_hidden_dim is not None:
        args.gemini_hidden_dim = int(cli.gemini_hidden_dim)
    if cli.gemini_missing is not None:
        args.gemini_missing = cli.gemini_missing
    validate_training_args(args)
    if args.overlap_core_stride < 1:
        raise ValueError("--window-stride must be >= 1.")
    if args.gemini_hidden_dim < 1:
        raise ValueError("--gemini-hidden-dim must be >= 1.")
    return args, presets[args.feature_preset]


def infer_checkpoint_gemini_enabled(checkpoints):
    inferred = None
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported checkpoint payload: {checkpoint}")
        state_dict = clean_state_dict(payload)
        enabled = any(key.startswith("gemini_pair_mlp.") for key in state_dict)
        if inferred is None:
            inferred = enabled
        elif inferred != enabled:
            raise ValueError("Ensemble checkpoints mix Gemini and no-Gemini model structures.")
    return bool(inferred)


def infer_checkpoint_partner_mode(checkpoints):
    inferred = None
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported checkpoint payload: {checkpoint}")
        state_dict = clean_state_dict(payload)
        mode = "role" if any(key.startswith("cross_attention.") for key in state_dict) else "no_partner"
        if inferred is None:
            inferred = mode
        elif inferred != mode:
            raise ValueError("Ensemble checkpoints mix role and no_partner model structures.")
    return inferred


def apply_feature_processing(features, modalities, dims, args):
    if args.clip_norm:
        features = clip_feature_blocks(features, modalities, dims, args.clip_ranges)
    return features


def find_first_gemini_file(roots, suffix):
    for root in roots:
        if root is None:
            continue
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob(f"*{suffix}")):
            return path
    raise FileNotFoundError(f"No Gemini feature files ending with '{suffix}' were found.")


def infer_gemini_dim(roots, suffix):
    path = find_first_gemini_file(roots, suffix)
    with np.load(path, allow_pickle=False) as data:
        embedding = data["embedding"]
        if embedding.ndim != 2:
            raise ValueError(f"Gemini embedding must be 2D, got {embedding.shape}: {path}")
        print(f"[INFO] Inferred Gemini dim={embedding.shape[1]} from {path}")
        return int(embedding.shape[1])


def load_gemini_for_starts(session_dir, role, suffix, core_starts, missing, gemini_dim):
    path = Path(session_dir) / f"{role}{suffix}"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Gemini feature file: {path}")
    with np.load(path, allow_pickle=False) as data:
        embeddings = np.asarray(data["embedding"], dtype=np.float32)
        starts = np.asarray(data["core_starts"], dtype=np.int64).reshape(-1)
    if embeddings.ndim != 2:
        raise ValueError(f"Gemini embedding must be 2D, got {embeddings.shape}: {path}")
    if embeddings.shape[1] != gemini_dim:
        raise ValueError(f"Gemini dim mismatch for {path}: expected {gemini_dim}, got {embeddings.shape[1]}")
    if starts.shape[0] != embeddings.shape[0]:
        raise ValueError(f"Gemini start/embedding count mismatch for {path}.")
    index = {int(start): row for start, row in zip(starts, embeddings)}
    result = []
    for core_start in np.asarray(core_starts, dtype=np.int64).reshape(-1):
        row = index.get(int(core_start))
        if row is None:
            if missing == "zero":
                row = np.zeros(gemini_dim, dtype=np.float32)
            elif missing == "nearest":
                nearest_index = int(np.argmin(np.abs(starts - int(core_start))))
                row = embeddings[nearest_index]
            else:
                raise KeyError(f"Missing Gemini core_start={int(core_start)} in {path}")
        result.append(row.astype(np.float32, copy=False))
    return np.stack(result).astype(np.float32, copy=False)


def build_model(args, dims, gemini_dim, checkpoint_count):
    num_datasets = checkpoint_count if checkpoint_count is not None else args.num_datasets
    return SEST(
        modalities_dim=dims,
        gemini_dim=gemini_dim,
        num_datasets=num_datasets,
        seq_len=model_sequence_length(args),
        embedding_dim=args.embedding_dim,
        gemini_hidden_dim=args.gemini_hidden_dim,
        dense_output_len=args.overlap_window_length,
        sparse=args.sparse,
        sparse_num=args.sparse_num,
        use_gemini=args.gemini_enabled,
        partner_mode=args.partner_mode,
    )


def create_models(args, dims, gemini_dim, checkpoints):
    checkpoint_num_datasets = infer_dataset_embedding_count(checkpoints)
    models = []
    cpu = torch.device("cpu")
    for checkpoint in checkpoints:
        model = build_model(args, dims, gemini_dim, checkpoint_num_datasets)
        models.append(load_checkpoint(model, checkpoint, cpu))
        print(f"[INFO] Loaded checkpoint: {checkpoint}")
    return models


def reconstruct_full_window_predictions(window_outputs, num_frames, core_starts, args):
    context_length = int(args.overlap_context_length)
    window_length = int(args.overlap_window_length)
    pred_sum = np.zeros(num_frames, dtype=np.float64)
    pred_count = np.zeros(num_frames, dtype=np.float64)
    for index, core_start in enumerate(np.asarray(core_starts, dtype=np.int64).reshape(-1)):
        dense_start = int(core_start) - context_length
        dense_end = dense_start + window_length
        valid_start = max(0, dense_start)
        valid_end = min(num_frames, dense_end)
        if valid_end <= valid_start:
            continue
        pred_start = valid_start - dense_start
        pred_end = pred_start + (valid_end - valid_start)
        pred_sum[valid_start:valid_end] += window_outputs[index, pred_start:pred_end]
        pred_count[valid_start:valid_end] += 1.0
    if np.any(pred_count == 0):
        missing = int(np.count_nonzero(pred_count == 0))
        raise ValueError(f"Full-window reconstruction left {missing}/{num_frames} frames uncovered.")
    return (pred_sum / pred_count).astype(np.float32, copy=False)


def main():
    cli = parse_arguments()
    validation_only = cli.output_dir is None
    if validation_only and not cli.evaluate_validation:
        raise ValueError("--output-dir is required when validation is disabled.")

    checkpoints = resolve_checkpoint_paths(cli.checkpoint, cli.checkpoint_prefix)
    print_ensemble_summary(checkpoints)
    args, preset = build_eval_args(cli)
    checkpoint_gemini_enabled = infer_checkpoint_gemini_enabled(checkpoints)
    if cli.gemini_enabled is None:
        args.gemini_enabled = checkpoint_gemini_enabled
    elif args.gemini_enabled != checkpoint_gemini_enabled:
        expected = "--gemini" if checkpoint_gemini_enabled else "--no-gemini"
        raise ValueError(f"Checkpoint structure does not match CLI Gemini mode. Use {expected}.")
    checkpoint_partner_mode = infer_checkpoint_partner_mode(checkpoints)
    if cli.partner_mode is None:
        args.partner_mode = checkpoint_partner_mode
    elif args.partner_mode != checkpoint_partner_mode:
        raise ValueError(
            f"Checkpoint structure uses partner_mode={checkpoint_partner_mode}; "
            f"pass --partner-mode {checkpoint_partner_mode}."
        )
    device = choose_device(cli.device)
    dataset_name = resolve_dataset_name(cli)
    dataset_spec = DATASETS[dataset_name]
    domain_id = DOMAIN_LABELS[dataset_spec["domain"]]
    modalities = list(preset["modalities"])
    dims = list(preset["dims"])

    validation_dir_for_dim = cli.validation_data_dir
    if validation_dir_for_dim is None and not validation_only:
        try:
            validation_dir_for_dim = resolve_validation_data_dir(cli.data_dir, None)
        except FileNotFoundError:
            validation_dir_for_dim = None
    gemini_dim = infer_gemini_dim([cli.data_dir, validation_dir_for_dim], args.gemini_suffix) if args.gemini_enabled else 0
    models = create_models(args, dims, gemini_dim, checkpoints)
    if args.gemini_enabled:
        print(
            f"[INFO] SEST evaluation: Gemini enabled, suffix={args.gemini_suffix}, "
            f"hidden_dim={args.gemini_hidden_dim}, stride={args.overlap_core_stride}"
        )
    else:
        print(f"[INFO] SEST evaluation: Gemini disabled, stride={args.overlap_core_stride}")
    print(f"[INFO] Partner mode: {args.partner_mode}")

    stats_by_checkpoint = None
    if getattr(args, "normalization_enabled", False):
        stats_paths = infer_normalization_stats_paths(checkpoints, cli.normalization_stats)
        stats_by_checkpoint = [load_normalization_stats(path) for path in stats_paths]
        for checkpoint, stats_path in zip(checkpoints, stats_paths):
            print(f"[INFO] Min-Max stats: {Path(checkpoint).name} -> {stats_path}")

    def predict_with_optional_normalization(target_windows, partner_windows, target_gemini, partner_gemini, role_name, partner_role_name):
        def forward_batch(model, batch):
            if args.gemini_enabled:
                target, partner, t_gemini, p_gemini = batch
            else:
                target, partner = batch
                t_gemini = None
                p_gemini = None
            domain = torch.full((target.size(0),), domain_id, dtype=torch.long, device=target.device)
            if args.partner_mode == "no_partner":
                partner = None
                p_gemini = None
            return model(target, partner, t_gemini, p_gemini, domain)

        arrays = (
            (target_windows, partner_windows, target_gemini, partner_gemini)
            if args.gemini_enabled
            else (target_windows, partner_windows)
        )
        if stats_by_checkpoint is None:
            return predict_ensemble(
                models,
                arrays,
                forward_batch,
                device,
                cli.batch_size,
                cli.num_workers,
            )

        summed = None
        for model, model_stats in zip(models, stats_by_checkpoint):
            normalized_target = normalize_windows(
                target_windows,
                model_stats["global_min"],
                model_stats["global_max"],
                f"NoXi {role_name}",
            )
            normalized_partner = normalize_windows(
                partner_windows,
                model_stats["global_min"],
                model_stats["global_max"],
                f"NoXi {partner_role_name}",
            )
            output = predict_ensemble(
                [model],
                (
                    (normalized_target, normalized_partner, target_gemini, partner_gemini)
                    if args.gemini_enabled
                    else (normalized_target, normalized_partner)
                ),
                forward_batch,
                device,
                cli.batch_size,
                cli.num_workers,
            )
            summed = output if summed is None else summed + output
        return summed / len(models)

    def run_split(sessions, validation):
        written = 0
        all_predictions = []
        all_labels = []
        for session_dir in sessions:
            role_features = {role: load_feature_stack(session_dir, role, modalities, dims) for role in ROLES}
            role_labels = None
            lengths = [features.shape[0] for features in role_features.values()]
            if validation:
                role_labels = {
                    role: read_regression_labels(session_dir / f"{role}.engagement.annotation.csv")
                    for role in ROLES
                }
                lengths.extend(labels.shape[0] for labels in role_labels.values())
            target_frames = min(lengths)
            role_features = {
                role: apply_feature_processing(
                    align_context_to_target(features, target_frames),
                    modalities,
                    dims,
                    args,
                )
                for role, features in role_features.items()
            }
            role_windows = {}
            for role in ROLES:
                windows, num_frames, core_starts = make_overlap_context_windows(
                    role_features[role],
                    sparse=args.sparse,
                    sparse_num=args.sparse_num,
                    pad_mode="edge" if args.sparse else "zero",
                    core_stride=args.overlap_core_stride,
                    dense_window_scale=args.dense_window_scale,
                )
                gemini = None
                if args.gemini_enabled:
                    gemini = load_gemini_for_starts(
                        session_dir,
                        role,
                        args.gemini_suffix,
                        core_starts,
                        args.gemini_missing,
                        gemini_dim,
                    )
                role_windows[role] = {
                    "windows": windows,
                    "num_frames": num_frames,
                    "core_starts": core_starts,
                    "gemini": gemini,
                }

            for role, partner_role in (("expert", "novice"), ("novice", "expert")):
                target_info = role_windows[role]
                partner_info = role_windows[partner_role]
                if target_info["num_frames"] != partner_info["num_frames"]:
                    raise ValueError(f"Frame length mismatch after alignment for {session_dir.name}.")
                if not np.array_equal(target_info["core_starts"], partner_info["core_starts"]):
                    raise ValueError(f"Window core starts differ for {session_dir.name}: {role} vs {partner_role}.")

                outputs = predict_with_optional_normalization(
                    target_info["windows"],
                    partner_info["windows"],
                    target_info["gemini"],
                    partner_info["gemini"],
                    role,
                    partner_role,
                )
                predictions = reconstruct_full_window_predictions(
                    outputs,
                    target_info["num_frames"],
                    target_info["core_starts"],
                    args,
                )
                if validation:
                    labels = role_labels[role][: len(predictions)]
                    role_ccc = concordance_correlation_coefficient(labels, predictions)
                    print(f"[VALIDATION] {session_dir.name}/{role}: CCC={role_ccc:.4f}, frames={len(predictions)}")
                    all_predictions.append(predictions)
                    all_labels.append(labels)
                else:
                    output_path = Path(cli.output_dir) / session_dir.name / f"{role}.engagement.prediction.csv"
                    write_prediction_csv(output_path, predictions, overwrite=cli.overwrite)
                    print(f"[INFO] Wrote {len(predictions)} frames: {output_path}")
                    written += 1
        return written, all_predictions, all_labels

    if cli.evaluate_validation:
        validation_dir = Path(cli.data_dir) if validation_only else resolve_validation_data_dir(cli.data_dir, cli.validation_data_dir)
        print(f"[INFO] Evaluating validation split: {validation_dir}")
        _, validation_predictions, validation_labels = run_split(numeric_session_dirs(validation_dir), validation=True)
        flat_predictions = np.concatenate(validation_predictions)
        flat_labels = np.concatenate(validation_labels)
        ccc = concordance_correlation_coefficient(flat_labels, flat_predictions)
        print(f"[SUMMARY] {dataset_name} validation CCC: {ccc:.4f} ({len(flat_labels)} frames)")
    if validation_only:
        return

    print(f"[INFO] Generating test predictions: {cli.data_dir}")
    written, _, _ = run_split(expected_session_dirs(cli.data_dir, dataset_spec["sessions"]), validation=False)
    print(f"[SUMMARY] {dataset_name} prediction files written: {written}")


if __name__ == "__main__":
    main()
