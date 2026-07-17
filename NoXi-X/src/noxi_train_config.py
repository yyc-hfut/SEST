# -*- coding: utf-8 -*-
"""Configuration loading and validation for SEST NoXi training."""

import argparse
import os

from src.noxi_feature_processing import normalize_clip_ranges
from src.noxi_train_data import dataset_checkpoint_dir_name, normalize_dataset_list, normalize_dataset_name


FEATURE_PRESET_ALIASES = {
    "noxi_base_j_openpose": "Noxi_base_j-openpose",
    "noxi_base_j-openpose": "Noxi_base_j-openpose",
}


def normalize_feature_preset(feature_preset, feature_presets):
    """Resolve a feature preset name, accepting a small set of aliases."""
    raw_name = str(feature_preset).strip()
    if raw_name in feature_presets:
        return raw_name

    normalized_key = raw_name.replace("-", "_").lower()
    preset_lookup = {}
    for preset_name in feature_presets:
        preset_lookup[preset_name.lower()] = preset_name
        preset_lookup[preset_name.replace("-", "_").lower()] = preset_name

    alias_target = FEATURE_PRESET_ALIASES.get(normalized_key)
    if alias_target in feature_presets:
        return alias_target
    if normalized_key in preset_lookup:
        return preset_lookup[normalized_key]

    choices = ", ".join(sorted(feature_presets))
    raise ValueError(f"Unknown feature_preset '{feature_preset}'. Available presets: {choices}")


def resolve_config_vars(value, variables):
    """Recursively replace ${VAR} placeholders in YAML values."""
    if isinstance(value, dict):
        return {key: resolve_config_vars(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_config_vars(item, variables) for item in value]
    if isinstance(value, str):
        for key, replacement in variables.items():
            value = value.replace("${" + key + "}", replacement)
        return value
    return value


def load_config(config_path, project_root):
    """Load the training YAML and resolve cluster path variables."""
    config_path = os.path.abspath(config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Training config file does not exist: {config_path}")

    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required to read train_noxi_config.yml. Please install pyyaml.") from exc

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Training config must be a YAML mapping: {config_path}")

    cluster_env = config.get("cluster_env", {})

    def config_variable(name):
        value = os.environ.get(name) or cluster_env.get(name)
        if not value:
            raise ValueError(
                f"Missing {name}. Please set cluster_env.{name} in {config_path} or environment variable {name}."
            )
        return value

    variables = {
        "PROJECT_ROOT": project_root,
        "DATA_ROOT": config_variable("DATA_ROOT"),
        "CHECKPOINT_ROOT": config_variable("CHECKPOINT_ROOT"),
    }
    config = resolve_config_vars(config, variables)
    config["_config_path"] = config_path
    return config


def load_feature_presets(config):
    """Read feature preset definitions from the training config."""
    configured_presets = config.get("feature_presets", config.get("feature_presents"))
    if not configured_presets:
        raise ValueError("Missing required config value 'feature_presets' in train_noxi_config.yml.")
    if not isinstance(configured_presets, dict):
        raise ValueError("feature_presets must be a YAML mapping.")

    feature_presets = {}
    for name, preset in configured_presets.items():
        modalities = preset.get("modalities")
        dims = preset.get("dims")
        if not modalities or not dims:
            raise ValueError(f"Feature preset '{name}' must define both modalities and dims.")
        if len(modalities) != len(dims):
            raise ValueError(f"Feature preset '{name}' has {len(modalities)} modalities but {len(dims)} dims.")
        feature_presets[name] = {"modalities": modalities, "dims": dims}
    return feature_presets


def require_section(config, section_name):
    """Return a required YAML mapping section."""
    section = config.get(section_name)
    if not isinstance(section, dict):
        config_path = config.get("_config_path", "train_noxi_config.yml")
        raise ValueError(f"Missing required config section '{section_name}' in {config_path}.")
    return section


def require_value(section, key, location):
    """Return a required scalar config value."""
    value = section.get(key)
    if value is None:
        raise ValueError(f"Missing required config value '{location}'.")
    return value


def get_checkpoint_file_prefix(paths):
    """Read the configured checkpoint run folder name."""
    prefix = paths.get("checkpoint_file_prefix", paths.get("checkpoint_prefix"))
    if not prefix:
        raise ValueError("Missing required config value 'paths.checkpoint_file_prefix'.")
    return prefix


def validate_training_args(args):
    """Validate the fully resolved training namespace."""
    positive_int_fields = [
        "epochs",
        "final_epochs",
        "batch_size",
        "val_batch_size",
        "core_length",
        "extended_length",
        "sparse_num",
    ]
    for field in positive_int_fields:
        if getattr(args, field) < 1:
            raise ValueError(f"{field} must be >= 1, got {getattr(args, field)}")
    if args.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {args.num_workers}")
    if args.warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {args.warmup_steps}")
    if args.early_stop_patience < 0:
        raise ValueError(f"early_stop_patience must be >= 0, got {args.early_stop_patience}")
    if args.prefetch_factor < 1:
        raise ValueError(f"prefetch_factor must be >= 1, got {args.prefetch_factor}")
    if args.learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {args.learning_rate}")
    if args.weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {args.weight_decay}")
    if not 0 <= args.ema_decay <= 1:
        raise ValueError(f"ema_decay must be between 0 and 1, got {args.ema_decay}")
    if args.embedding_dim < 1:
        raise ValueError(f"embedding_dim must be >= 1, got {args.embedding_dim}")
    if args.num_datasets < 1:
        raise ValueError(f"num_datasets must be >= 1, got {args.num_datasets}")
    if not isinstance(args.five_fold_enabled, bool):
        raise ValueError(f"training.cross_validation.enabled must be a boolean, got {args.five_fold_enabled}")
    if args.num_folds < 2:
        raise ValueError(f"num_folds must be >= 2, got {args.num_folds}")
    if not 1 <= args.fold_index <= args.num_folds:
        raise ValueError(
            f"fold_index must be between 1 and num_folds ({args.num_folds}), got {args.fold_index}"
        )
    if not isinstance(args.use_data_parallel, bool):
        raise ValueError(f"use_data_parallel must be a boolean, got {args.use_data_parallel}")
    if not isinstance(args.compile_model, bool):
        raise ValueError(f"model.compile.enabled must be a boolean, got {args.compile_model}")
    if not isinstance(args.compile_fullgraph, bool):
        raise ValueError(f"model.compile.fullgraph must be a boolean, got {args.compile_fullgraph}")
    if not isinstance(args.compile_dynamic, bool):
        raise ValueError(f"model.compile.dynamic must be a boolean, got {args.compile_dynamic}")
    if args.compile_model and args.use_data_parallel:
        raise ValueError("torch.compile is configured for single-GPU use here. Set model.use_data_parallel=false.")
    if not args.checkpoint_file_prefix:
        raise ValueError("checkpoint_file_prefix must not be empty.")
    if args.optimizer_name != "adam":
        raise ValueError("optimizer.name currently only supports 'adam'.")
    if args.scheduler_name not in {"cosine", "none"}:
        raise ValueError("scheduler.name must be either 'cosine' or 'none'.")
    if args.scheduler_name == "cosine":
        if args.scheduler_t_max is None:
            raise ValueError("scheduler.t_max is required when scheduler.name is 'cosine'.")
        if args.scheduler_eta_min is None:
            raise ValueError("scheduler.eta_min is required when scheduler.name is 'cosine'.")
        if args.scheduler_t_max < 1:
            raise ValueError(f"scheduler.t_max must be >= 1, got {args.scheduler_t_max}")
        if args.scheduler_eta_min < 0:
            raise ValueError(f"scheduler.eta_min must be >= 0, got {args.scheduler_eta_min}")
    if not isinstance(args.normalization_enabled, bool):
        raise ValueError(f"normalization.enabled must be a boolean, got {args.normalization_enabled}")
    if args.normalization_batch_size < 1:
        raise ValueError(f"normalization.batch_size must be >= 1, got {args.normalization_batch_size}")
    if not isinstance(args.gemini_enabled, bool):
        raise ValueError(f"gemini.enabled must be a boolean, got {args.gemini_enabled}")
    if args.partner_mode not in {"role", "no_partner"}:
        raise ValueError("model.partner_mode must be one of: role, no_partner.")
    if args.gemini_hidden_dim < 1:
        raise ValueError(f"gemini.hidden_dim must be >= 1, got {args.gemini_hidden_dim}")
    if args.gemini_cache_size < 0:
        raise ValueError(f"gemini.cache_size must be >= 0, got {args.gemini_cache_size}")
    if args.gemini_missing not in {"error", "nearest", "zero"}:
        raise ValueError("gemini.missing must be one of: error, nearest, zero.")
    if args.dense_window_scale < 1:
        raise ValueError(f"dense_window_scale must be >= 1, got {args.dense_window_scale}")
    if args.sparse and args.dense_window_scale % args.sparse_num != 0:
        raise ValueError(
            "dense_window_scale must be divisible by sparse_num when sparse=true: "
            f"dense_window_scale={args.dense_window_scale}, sparse_num={args.sparse_num}"
        )

    if args.core_length != 32 or args.extended_length != 32:
        raise ValueError(
            "CustomDataset currently uses a fixed 32-frame core and 32-frame context. "
            "Please keep core_length=32 and extended_length=32 unless dataset.py is updated too."
        )


def dense_window_lengths(args):
    """Return dense context/core/window lengths in original-frame units."""

    scale = int(getattr(args, "dense_window_scale", args.sparse_num if args.sparse else 1))
    context_length = int(args.extended_length) * scale
    core_length = int(args.core_length) * scale
    window_length = context_length * 2 + core_length
    return context_length, core_length, window_length


def model_sequence_length(args):
    """Return the temporal length seen by the model before any sparse upsampling."""

    _, _, window_length = dense_window_lengths(args)
    if args.sparse:
        sparse_num = int(args.sparse_num)
        return (window_length + sparse_num - 1) // sparse_num
    return window_length


def build_args_from_config(config, feature_presets):
    """Convert YAML sections into the runtime argument namespace."""
    paths = require_section(config, "paths")
    training = require_section(config, "training")
    test = require_section(training, "test")
    clip_norm = config.get("clip_norm", {})
    if not isinstance(clip_norm, dict):
        raise ValueError("clip_norm must be a YAML mapping.")
    model = require_section(config, "model")
    gemini = config.get("gemini", {})
    if gemini is None:
        gemini = {}
    if not isinstance(gemini, dict):
        raise ValueError("gemini must be a YAML mapping.")
    optimizer = require_section(config, "optimizer")
    scheduler = require_section(config, "scheduler")
    dataloader = require_section(config, "dataloader")
    normalization = config.get("normalization", {})
    if normalization is None:
        normalization = {}
    if not isinstance(normalization, dict):
        raise ValueError("normalization must be a YAML mapping.")
    cross_validation = training.get("cross_validation", {})
    if cross_validation is None:
        cross_validation = {}
    if not isinstance(cross_validation, dict):
        raise ValueError("training.cross_validation must be a mapping.")

    train_datasets = training.get("train_datasets", training.get("train_dataset"))
    args = argparse.Namespace(
        config=config["_config_path"],
        data_root=require_value(paths, "data_root", "paths.data_root"),
        checkpoint_root=require_value(paths, "checkpoint_root", "paths.checkpoint_root"),
        checkpoint_file_prefix=get_checkpoint_file_prefix(paths),
        feature_preset=require_value(training, "feature_preset", "training.feature_preset"),
        train_datasets=normalize_dataset_list(train_datasets),
        val_dataset=normalize_dataset_name(require_value(training, "val_dataset", "training.val_dataset")),
        epochs=require_value(training, "epochs", "training.epochs"),
        final_epochs=require_value(test, "final_epochs", "training.test.final_epochs"),
        merge_val=require_value(test, "merge_val", "training.test.merge_val"),
        ema_decay=require_value(training, "ema_decay", "training.ema_decay"),
        warmup_steps=require_value(training, "warmup_steps", "training.warmup_steps"),
        core_length=require_value(training, "core_length", "training.core_length"),
        extended_length=require_value(training, "extended_length", "training.extended_length"),
        sparse=require_value(training, "sparse", "training.sparse"),
        sparse_num=require_value(training, "sparse_num", "training.sparse_num"),
        dense_window_scale=int(
            training.get(
                "dense_window_scale",
                require_value(training, "sparse_num", "training.sparse_num")
                if require_value(training, "sparse", "training.sparse")
                else 1,
            )
        ),
        norm_data=require_value(training, "norm_data", "training.norm_data"),
        clip_norm=clip_norm.get("enabled", False),
        clip_ranges=normalize_clip_ranges(clip_norm.get("ranges", {})),
        seed_start=require_value(training, "seed_start", "training.seed_start"),
        seed_end=training.get("seed_end"),
        early_stop_patience=require_value(training, "early_stop_patience", "training.early_stop_patience"),
        overwrite_existing=require_value(training, "overwrite_existing", "training.overwrite_existing"),
        five_fold_enabled=cross_validation.get("enabled", False),
        num_folds=int(cross_validation.get("num_folds", 5)),
        fold_index=int(cross_validation.get("fold_index", 1)),
        embedding_dim=require_value(model, "embedding_dim", "model.embedding_dim"),
        num_datasets=require_value(model, "num_datasets", "model.num_datasets"),
        partner_mode=str(model.get("partner_mode", "role")),
        use_data_parallel=require_value(model, "use_data_parallel", "model.use_data_parallel"),
        compile_model=require_value(require_section(model, "compile"), "enabled", "model.compile.enabled"),
        compile_mode=require_value(require_section(model, "compile"), "mode", "model.compile.mode"),
        compile_fullgraph=require_value(require_section(model, "compile"), "fullgraph", "model.compile.fullgraph"),
        compile_dynamic=require_value(require_section(model, "compile"), "dynamic", "model.compile.dynamic"),
        optimizer_name=require_value(optimizer, "name", "optimizer.name").lower(),
        learning_rate=require_value(optimizer, "learning_rate", "optimizer.learning_rate"),
        weight_decay=require_value(optimizer, "weight_decay", "optimizer.weight_decay"),
        scheduler_name=require_value(scheduler, "name", "scheduler.name").lower(),
        scheduler_t_max=scheduler.get("t_max"),
        scheduler_eta_min=scheduler.get("eta_min"),
        batch_size=require_value(dataloader, "batch_size", "dataloader.batch_size"),
        val_batch_size=require_value(dataloader, "val_batch_size", "dataloader.val_batch_size"),
        num_workers=require_value(dataloader, "num_workers", "dataloader.num_workers"),
        prefetch_factor=require_value(dataloader, "prefetch_factor", "dataloader.prefetch_factor"),
        normalization_enabled=normalization.get("enabled", False),
        normalization_batch_size=int(normalization.get("batch_size", 256)),
        gemini_enabled=gemini.get("enabled", True),
        gemini_suffix=gemini.get("suffix", ".gemini_avt_288_stride288.npz"),
        gemini_hidden_dim=int(gemini.get("hidden_dim", 128)),
        gemini_missing=gemini.get("missing", "nearest"),
        gemini_cache_size=int(gemini.get("cache_size", 64)),
    )

    args.feature_preset = normalize_feature_preset(args.feature_preset, feature_presets)

    update_checkpoint_dir(args)
    validate_training_args(args)
    return args


def update_checkpoint_dir(args):
    """Update checkpoint directory paths after dataset/fold overrides."""
    args.checkpoint_dir = os.path.join(args.checkpoint_root, dataset_checkpoint_dir_name(args.val_dataset))
    args.checkpoint_run_dir = os.path.join(args.checkpoint_dir, args.checkpoint_file_prefix)
    if args.five_fold_enabled:
        args.checkpoint_run_dir = os.path.join(args.checkpoint_run_dir, f"fold{args.fold_index}")
    return args


def apply_cli_overrides(args, cli_args):
    """Apply supported command-line overrides to config values."""
    if cli_args is None:
        return args

    if getattr(cli_args, "feature_preset", None):
        args.feature_preset = cli_args.feature_preset
    if getattr(cli_args, "train_dataset", None):
        args.train_datasets = normalize_dataset_list(cli_args.train_dataset)
    if getattr(cli_args, "val_dataset", None):
        args.val_dataset = normalize_dataset_name(cli_args.val_dataset)
    if getattr(cli_args, "checkpoint_file_prefix", None):
        args.checkpoint_file_prefix = cli_args.checkpoint_file_prefix
    if getattr(cli_args, "learning_rate", None) is not None:
        old_learning_rate = args.learning_rate
        keep_eta_min_synced = args.scheduler_eta_min == old_learning_rate
        args.learning_rate = cli_args.learning_rate
        if keep_eta_min_synced:
            args.scheduler_eta_min = cli_args.learning_rate
    if getattr(cli_args, "five_fold_enabled", None) is not None:
        args.five_fold_enabled = cli_args.five_fold_enabled
    if getattr(cli_args, "num_folds", None) is not None:
        args.num_folds = cli_args.num_folds
    if getattr(cli_args, "fold_index", None) is not None:
        args.fold_index = cli_args.fold_index
    if getattr(cli_args, "clip_norm", None) is not None:
        args.clip_norm = cli_args.clip_norm
    if getattr(cli_args, "normalization_enabled", None) is not None:
        args.normalization_enabled = cli_args.normalization_enabled
    if getattr(cli_args, "gemini_enabled", None) is not None:
        args.gemini_enabled = cli_args.gemini_enabled
    if getattr(cli_args, "partner_mode", None) is not None:
        args.partner_mode = cli_args.partner_mode
    if getattr(cli_args, "gemini_suffix", None):
        args.gemini_suffix = cli_args.gemini_suffix
    if getattr(cli_args, "gemini_hidden_dim", None) is not None:
        args.gemini_hidden_dim = cli_args.gemini_hidden_dim
    if getattr(cli_args, "gemini_missing", None):
        args.gemini_missing = cli_args.gemini_missing
    if getattr(cli_args, "gemini_cache_size", None) is not None:
        args.gemini_cache_size = cli_args.gemini_cache_size

    update_checkpoint_dir(args)
    validate_training_args(args)
    return args


def parse_training_config(config_path, project_root, cli_args=None):
    """Load config, apply CLI overrides, and return runtime args plus presets."""
    config = load_config(config_path, project_root)
    feature_presets = load_feature_presets(config)
    args = build_args_from_config(config, feature_presets)
    args = apply_cli_overrides(args, cli_args)
    args.feature_preset = normalize_feature_preset(args.feature_preset, feature_presets)
    return args, feature_presets
