"""Validate MPIIGI checkpoints and write official test prediction files."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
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
from shared_data import (
    ccc_score,
    clean_state_dict,
    load_yaml,
    reconstruct_window_outputs,
    resolve_checkpoints,
    resolve_normalization_stats,
    write_prediction_csv,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "train_mpiigi_config.yml"))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--validation-data-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-prefix")
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--feature-preset")
    parser.add_argument(
        "--partner-mode",
        choices=["mean", "random", "no_partner", "role"],
        help="Partner strategy. 'role' is a backward-compatible alias for 'mean'.",
    )
    parser.add_argument(
        "--partner-seed",
        type=int,
        default=0,
        help="Deterministic subject selection seed for random partner evaluation.",
    )
    parser.add_argument("--gemini", dest="gemini_enabled", action="store_true", default=None)
    parser.add_argument("--no-gemini", dest="gemini_enabled", action="store_false")
    parser.add_argument("--window-stride", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--normalization-stats")
    parser.add_argument("--normalization", dest="normalization", action="store_true", default=None)
    parser.add_argument("--no-normalization", dest="normalization", action="store_false")
    parser.add_argument("--evaluate-validation", dest="evaluate_validation", action="store_true", default=True)
    parser.add_argument("--no-evaluate-validation", dest="evaluate_validation", action="store_false")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def checkpoint_structure(paths):
    partner_mode = None
    gemini_enabled = None
    num_datasets = None
    gemini_dim = None
    normalization = None
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        current_normalization = metadata.get("normalization")
        state = clean_state_dict(payload)
        architecture_mode = "role" if any(key.startswith("cross_attention.") for key in state) else "no_partner"
        current_partner = metadata.get("partner_mode")
        if current_partner == "role":
            current_partner = "mean"
        if current_partner is None:
            current_partner = "mean" if architecture_mode == "role" else "no_partner"
        if current_partner not in {"mean", "random", "no_partner"}:
            raise ValueError(f"Unsupported checkpoint partner_mode={current_partner}: {path}")
        expected_architecture = "no_partner" if current_partner == "no_partner" else "role"
        if architecture_mode != expected_architecture:
            raise ValueError(f"Checkpoint partner metadata and model structure disagree: {path}")
        current_gemini = any(key.startswith("gemini_pair_mlp.") for key in state)
        current_num = state.get("dataset_embedding")
        current_num = int(current_num.shape[0]) if current_num is not None else 0
        first_gemini = state.get("gemini_pair_mlp.1.weight")
        current_gemini_dim = 0
        if first_gemini is not None:
            divisor = 1 if current_partner == "no_partner" else 4
            current_gemini_dim = int(first_gemini.shape[1] // divisor)
        signature = (current_partner, current_gemini, current_num, current_gemini_dim)
        if partner_mode is None:
            partner_mode, gemini_enabled, num_datasets, gemini_dim = signature
        elif signature != (partner_mode, gemini_enabled, num_datasets, gemini_dim):
            raise ValueError("Ensemble checkpoints do not share the same SEST structure.")
        if current_normalization is not None:
            if normalization is None:
                normalization = bool(current_normalization)
            elif normalization != bool(current_normalization):
                raise ValueError("Ensemble checkpoints disagree about normalization.")
    return partner_mode, gemini_enabled, num_datasets, gemini_dim, normalization


def choose_device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def main():
    cli = parse_args()
    if not cli.output_dir and not cli.evaluate_validation:
        raise ValueError("--output-dir is required when validation is disabled.")
    config = load_yaml(cli.config)
    feature_config = config["features"]
    preset_name = cli.feature_preset or feature_config["preset"]
    preset = feature_config["presets"][preset_name]
    model_config = config["model"]
    training = config["training"]
    checkpoints = resolve_checkpoints(cli.checkpoint_prefix, cli.checkpoint)
    partner_mode, gemini_enabled, num_datasets, gemini_dim, checkpoint_normalization = checkpoint_structure(checkpoints)
    requested_partner_mode = "mean" if cli.partner_mode == "role" else cli.partner_mode
    if requested_partner_mode is not None and requested_partner_mode != partner_mode:
        raise ValueError(f"Checkpoint uses --partner-mode {partner_mode}.")
    if cli.gemini_enabled is not None and cli.gemini_enabled != gemini_enabled:
        expected = "--gemini" if gemini_enabled else "--no-gemini"
        raise ValueError(f"Checkpoint Gemini structure requires {expected}.")
    print(f"[INFO] Partner mode: {partner_mode}")
    if partner_mode == "random":
        print(f"[INFO] Random partner seed: {cli.partner_seed}")
    stride = cli.window_stride or int(training["window_stride"])
    sparse_num = int(training["sparse_num"])
    device = choose_device(cli.device)

    def create_model():
        return SEST(
            modalities_dim=preset["dims"],
            gemini_dim=gemini_dim,
            num_datasets=num_datasets,
            seq_len=288 // sparse_num,
            embedding_dim=int(model_config["embedding_dim"]),
            gemini_hidden_dim=int(model_config["gemini_hidden_dim"]),
            dense_output_len=288,
            sparse=sparse_num > 1,
            sparse_num=sparse_num,
            use_gemini=gemini_enabled,
            partner_mode="no_partner" if partner_mode == "no_partner" else "role",
            output_dim=1,
        )

    models = []
    for path in checkpoints:
        model = create_model()
        model.load_state_dict(clean_state_dict(torch.load(path, map_location="cpu")), strict=True)
        model.to(device).eval()
        models.append(model)
        print(f"[INFO] Loaded checkpoint: {path}")

    normalization = (
        cli.normalization
        if cli.normalization is not None
        else checkpoint_normalization
        if checkpoint_normalization is not None
        else bool(training["normalization"])
    )
    stats_path = resolve_normalization_stats(
        checkpoints, cli.normalization_stats, required=normalization
    )

    def make_dataset(root, labels):
        dataset = MPIIGIWindowDataset(
            root,
            preset["modalities"],
            preset["dims"],
            partner_mode,
            gemini_enabled,
            model_config["gemini_suffix"],
            model_config["gemini_missing"],
            stride,
            sparse_num,
            labels,
        )
        if gemini_enabled and dataset.gemini_dim != gemini_dim:
            raise ValueError(f"Gemini dim mismatch: checkpoint={gemini_dim}, data={dataset.gemini_dim}")
        dataset.set_random_state(cli.partner_seed, 0)
        if stats_path:
            with np.load(stats_path) as stats:
                dataset.apply_min_max(stats["global_min"], stats["global_max"])
            print(f"[INFO] Applied Min-Max statistics: {stats_path}")
        return dataset

    def predict(dataset):
        loader = DataLoader(dataset, batch_size=cli.batch_size, shuffle=False, num_workers=cli.num_workers)
        stores = {}
        with torch.no_grad():
            for batch in tqdm(loader, desc="MPIIGI prediction"):
                target = batch["target"].to(device)
                partner = batch["partner"].to(device) if partner_mode != "no_partner" else None
                target_gemini = batch["target_gemini"].to(device) if gemini_enabled else None
                partner_gemini = (
                    batch["partner_gemini"].to(device)
                    if gemini_enabled and partner_mode != "no_partner"
                    else None
                )
                domain = (
                    torch.full(
                        (target.size(0),), int(model_config["domain_id"]),
                        dtype=torch.long, device=device,
                    )
                    if num_datasets > 0
                    else None
                )
                output = None
                for model in models:
                    current = model(target, partner, target_gemini, partner_gemini, domain)
                    output = current if output is None else output + current
                output = (output / len(models)).cpu().numpy()
                dense_labels = batch["labels"].numpy()
                for index, (session, role) in enumerate(zip(batch["session"], batch["role"])):
                    key = (session, role)
                    item = stores.setdefault(
                        key,
                        {"outputs": [], "labels": [], "starts": [], "length": int(batch["length"][index])},
                    )
                    item["outputs"].append(output[index])
                    item["labels"].append(dense_labels[index])
                    item["starts"].append(int(batch["start"][index]))
        result = {}
        for key, item in stores.items():
            result[key] = {
                "prediction": reconstruct_window_outputs(
                    item["outputs"], item["starts"], item["length"]
                ),
                "labels": reconstruct_window_outputs(
                    item["labels"], item["starts"], item["length"]
                ),
            }
        return result

    if cli.evaluate_validation:
        validation_dir = cli.validation_data_dir or cli.data_dir
        validation = predict(make_dataset(validation_dir, True))
        all_predictions = []
        all_labels = []
        for (session, role), values in sorted(validation.items()):
            score = ccc_score(values["labels"], values["prediction"])
            print(f"[VALIDATION] {session}/{role}: CCC={score:.4f}, frames={len(values['labels'])}")
            all_predictions.append(values["prediction"])
            all_labels.append(values["labels"])
        score = ccc_score(np.concatenate(all_labels), np.concatenate(all_predictions))
        print(f"[SUMMARY] MPIIGI validation CCC: {score:.4f}")
    if not cli.output_dir:
        return
    test = predict(make_dataset(cli.data_dir, False))
    for (session, role), values in sorted(test.items()):
        path = Path(cli.output_dir) / session / f"{role}.engagement.prediction.csv"
        write_prediction_csv(path, values["prediction"], cli.overwrite)
        print(f"[INFO] Wrote {len(values['prediction'])} frames: {path}")


if __name__ == "__main__":
    main()
