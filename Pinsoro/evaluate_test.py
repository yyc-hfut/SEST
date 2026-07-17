"""Validate PinSoRo SEST checkpoints and write official prediction files."""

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
from dataset import PinSoRoWindowDataset
from shared_data import (
    classification_metrics,
    clean_state_dict,
    load_yaml,
    reconstruct_core_outputs,
    resolve_checkpoints,
    resolve_normalization_stats,
    write_prediction_csv,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "train_pinsoro_config.yml"))
    parser.add_argument("--dataset", choices=["pinsoro-cc", "pinsoro-cr"], required=True)
    parser.add_argument("--task", choices=["social", "task"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--validation-data-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-prefix")
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--feature-preset")
    parser.add_argument("--env-feature-preset")
    parser.add_argument("--partner-mode", choices=["role", "env", "no_partner"])
    parser.add_argument("--window-stride", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--normalization-stats")
    parser.add_argument("--normalization", dest="normalization", action="store_true", default=None)
    parser.add_argument("--no-normalization", dest="normalization", action="store_false")
    parser.add_argument("--clip-norm", dest="clip_norm", action="store_true", default=None)
    parser.add_argument("--no-clip-norm", dest="clip_norm", action="store_false")
    parser.add_argument("--evaluate-validation", dest="evaluate_validation", action="store_true", default=True)
    parser.add_argument("--no-evaluate-validation", dest="evaluate_validation", action="store_false")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def infer_structure(paths, target_dim, env_dim, embedding_dim):
    signature = None
    normalization = None
    clip_norm = None
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        state = clean_state_dict(payload)
        dataset_embedding = state.get("dataset_embedding")
        num_datasets = int(dataset_embedding.shape[0]) if dataset_embedding is not None else 0
        if not any(key.startswith("cross_attention.") for key in state):
            partner_mode = "no_partner"
        else:
            partner_norm = state["partner_norm.weight"].numel()
            role_dim = target_dim + (embedding_dim if num_datasets else 0)
            if partner_norm == role_dim:
                partner_mode = "role"
            elif partner_norm == env_dim:
                partner_mode = "env"
            else:
                raise ValueError(
                    f"Cannot infer partner mode from checkpoint {path}: partner_dim={partner_norm}"
                )
        output_dim = int(state["fc.3.weight"].shape[0])
        current = (partner_mode, num_datasets, output_dim)
        if signature is None:
            signature = current
        elif current != signature:
            raise ValueError("Ensemble checkpoints do not share the same PinSoRo SEST structure.")
        current_normalization = metadata.get("normalization")
        current_clip_norm = metadata.get("clip_norm")
        if current_normalization is not None:
            if normalization is not None and normalization != bool(current_normalization):
                raise ValueError("Ensemble checkpoints disagree about normalization.")
            normalization = bool(current_normalization)
        if current_clip_norm is not None:
            if clip_norm is not None and clip_norm != bool(current_clip_norm):
                raise ValueError("Ensemble checkpoints disagree about feature clipping.")
            clip_norm = bool(current_clip_norm)
    return (*signature, normalization, clip_norm)


def main():
    cli = parse_args()
    if not cli.output_dir and not cli.evaluate_validation:
        raise ValueError("--output-dir is required when validation is disabled.")
    config = load_yaml(cli.config)
    features = config["features"]
    preset_name = cli.feature_preset or features["preset"]
    env_name = cli.env_feature_preset or features["env_preset"]
    preset = features["presets"][preset_name]
    env_preset = features["env_presets"][env_name]
    classes = list(config["labels"][cli.task])
    training = config["training"]
    model_config = config["model"]
    checkpoints = resolve_checkpoints(cli.checkpoint_prefix, cli.checkpoint)
    partner_mode, num_datasets, output_dim, checkpoint_normalization, checkpoint_clip_norm = infer_structure(
        checkpoints, sum(preset["dims"]), sum(env_preset["dims"]), int(model_config["embedding_dim"])
    )
    if output_dim != len(classes):
        raise ValueError(
            f"Checkpoint has {output_dim} classes but task={cli.task} requires {len(classes)}."
        )
    if cli.partner_mode is not None and cli.partner_mode != partner_mode:
        raise ValueError(f"Checkpoint uses --partner-mode {partner_mode}.")
    split = "cc" if cli.dataset == "pinsoro-cc" else "cr"
    stride = cli.window_stride or int(training["window_stride"])
    if not 1 <= stride <= 96:
        raise ValueError("PinSoRo window_stride must be between 1 and 96 for core reconstruction.")
    sparse_num = int(training["sparse_num"])
    ignore_index = int(training["ignore_index"])
    clip_config = config.get("clip_norm", {})
    clip_enabled = (
        cli.clip_norm
        if cli.clip_norm is not None
        else checkpoint_clip_norm
        if checkpoint_clip_norm is not None
        else bool(clip_config.get("enabled", False))
    )
    clip_ranges = clip_config.get("ranges", {}) if clip_enabled else {}
    device = torch.device(
        "cuda" if cli.device == "auto" and torch.cuda.is_available()
        else "cpu" if cli.device == "auto"
        else cli.device
    )

    def create_model():
        return SEST(
            modalities_dim=preset["dims"],
            partner_modalities_dim=env_preset["dims"] if partner_mode == "env" else None,
            gemini_dim=0,
            num_datasets=num_datasets,
            seq_len=288 // sparse_num,
            embedding_dim=int(model_config["embedding_dim"]),
            dense_output_len=288,
            sparse=sparse_num > 1,
            sparse_num=sparse_num,
            use_gemini=False,
            partner_mode=partner_mode,
            output_dim=len(classes),
        )

    models = []
    for path in checkpoints:
        model = create_model()
        model.load_state_dict(clean_state_dict(torch.load(path, map_location="cpu")), strict=True)
        model.to(device).eval()
        models.append(model)
        print(f"[INFO] Loaded checkpoint: {path}")
    print(f"[INFO] Task: {cli.task}_engagement")
    print(f"[INFO] Partner mode: {partner_mode}")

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
        dataset = PinSoRoWindowDataset(
            [(split, root)], preset["modalities"], preset["dims"], classes,
            cli.task, partner_mode, env_preset["modalities"], env_preset["dims"],
            stride, sparse_num, labels, ignore_index, clip_ranges,
        )
        if stats_path:
            with np.load(stats_path) as stats:
                dataset.apply_min_max(
                    stats["global_min"], stats["global_max"],
                    stats["partner_min"] if "partner_min" in stats else None,
                    stats["partner_max"] if "partner_max" in stats else None,
                )
            print(f"[INFO] Applied Min-Max statistics: {stats_path}")
        return dataset

    def predict(dataset):
        loader = DataLoader(dataset, batch_size=cli.batch_size, shuffle=False, num_workers=cli.num_workers)
        stores = {}
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"PinSoRo-{split} prediction"):
                target = batch["target"].to(device)
                partner = batch["partner"].to(device) if partner_mode != "no_partner" else None
                domain = None
                if num_datasets:
                    domain_id = 0 if split == "cc" else 1
                    domain = torch.full(
                        (target.size(0),), domain_id, dtype=torch.long, device=device
                    )
                logits = None
                for model in models:
                    current = model(target, partner, dataset_ids=domain)
                    logits = current if logits is None else logits + current
                logits = (logits / len(models)).cpu().numpy()
                dense_labels = batch["labels"].numpy()
                for index, (session, role) in enumerate(zip(batch["session"], batch["role"])):
                    key = (session, role)
                    item = stores.setdefault(
                        key,
                        {"logits": [], "labels": [], "starts": [], "length": int(batch["length"][index])},
                    )
                    item["logits"].append(logits[index])
                    item["labels"].append(dense_labels[index])
                    item["starts"].append(int(batch["start"][index]))
        result = {}
        for key, item in stores.items():
            logits = reconstruct_core_outputs(item["logits"], item["starts"], item["length"])
            labels = reconstruct_core_outputs(item["labels"], item["starts"], item["length"])
            result[key] = {
                "prediction": logits.argmax(axis=-1),
                "labels": np.rint(labels).astype(np.int64),
            }
        return result

    if cli.evaluate_validation:
        validation_dir = cli.validation_data_dir or cli.data_dir
        validation = predict(make_dataset(validation_dir, True))
        predictions = np.concatenate([values["prediction"] for values in validation.values()])
        labels = np.concatenate([values["labels"] for values in validation.values()])
        metrics = classification_metrics(labels, predictions, len(classes), ignore_index)
        print(
            f"[SUMMARY] PinSoRo-{split.upper()} {cli.task}: "
            f"Accuracy={metrics['accuracy']:.4f}, Kappa={metrics['kappa']:.4f}"
        )
    if not cli.output_dir:
        return
    test = predict(make_dataset(cli.data_dir, False))
    for (session, role), values in sorted(test.items()):
        output_labels = [classes[int(value)] for value in values["prediction"]]
        path = Path(cli.output_dir) / session / f"{role}.{cli.task}_engagement.prediction.csv"
        write_prediction_csv(path, output_labels, cli.overwrite)
        print(f"[INFO] Wrote {len(output_labels)} frames: {path}")


if __name__ == "__main__":
    main()
