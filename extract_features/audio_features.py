"""Extract frame-aligned audio features for NoXi/Noxi-J/MPIIGI."""

import argparse
import os
import re
import subprocess

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import WhisperModel, WhisperProcessor


DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extraction_config.yml")


def load_config(config_path):
    """Load extraction_config.yml and resolve configured path variables."""
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required to read extraction_config.yml. Please install pyyaml.") from exc

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    cluster_env = raw_config.get("paths", {}).get("cluster_env", {})
    variables = {key: os.environ.get(key, value) for key, value in cluster_env.items()}
    return resolve_config_vars(raw_config, variables)


def resolve_config_vars(value, variables):
    """Recursively expand ${VAR} placeholders in config values."""
    if isinstance(value, dict):
        return {key: resolve_config_vars(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_config_vars(item, variables) for item in value]
    if isinstance(value, str):
        return re.sub(r"\$\{([^}]+)\}", lambda match: variables.get(match.group(1), match.group(0)), value)
    return value


def get_audio_config(config):
    """Return the audio feature extraction section."""
    return config["extractors"]["audio_features"]


def resolve_dataset_paths(config, dataset, split):
    """Resolve the input and optional output folders for one dataset split."""
    data_roots = config["paths"]["data_roots"]
    if dataset not in data_roots:
        choices = ", ".join(sorted(data_roots))
        raise ValueError(f"Unknown dataset '{dataset}'. Available datasets: {choices}")

    if split == "all":
        return data_roots[dataset], None

    data_splits = config["paths"].get("data_splits", {})
    valid_splits = data_splits.get(dataset)
    if valid_splits is not None and split not in valid_splits:
        choices = ", ".join(valid_splits + ["all"])
        raise ValueError(f"Unknown split '{split}' for dataset '{dataset}'. Available splits: {choices}")

    split_dir = os.path.join(data_roots[dataset], split)

    audio_subdir = config["paths"].get("audio_search_subdirs", {}).get(dataset)

    feature_output_subdir = config["paths"].get("feature_output_subdirs", {}).get(dataset)
    feature_output_dir = None
    if feature_output_subdir:
        feature_output_dir = os.path.join(split_dir, feature_output_subdir.format(split=split))

    if audio_subdir:
        return os.path.join(split_dir, audio_subdir.format(split=split)), feature_output_dir
    return split_dir, feature_output_dir


def ensure_resampled_audio(raw_audio_path, sample_rate, input_suffix):
    """Create a mono 16 kHz wav next to the raw audio when needed."""
    out_path = raw_audio_path[:-4] + input_suffix
    if os.path.exists(out_path):
        return out_path

    print(f"[INFO] ===== resample audio from {raw_audio_path} to {out_path} =====")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            raw_audio_path,
            "-f",
            "wav",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            out_path,
            "-y",
        ],
        check=True,
    )
    return out_path


def get_resampled_audio_paths(base_dir, raw_input_suffix, input_suffix, sample_rate):
    """Collect existing or newly resampled audio paths below a folder."""
    audio_paths = set()
    for path, _, files in os.walk(base_dir):
        for file_name in files:
            file_path = os.path.join(path, file_name)
            if file_name.endswith(input_suffix):
                audio_paths.add(file_path)
            elif file_name.endswith(raw_input_suffix):
                audio_paths.add(ensure_resampled_audio(file_path, sample_rate, input_suffix))

    return sorted(audio_paths)


def output_path(audio_path, input_suffix, output_suffix, input_root=None, output_root=None):
    """Resolve the feature output path for one audio file."""
    if not audio_path.endswith(input_suffix):
        raise ValueError(f"Expected a 16 kHz wav path, got: {audio_path}")

    if output_root:
        rel_path = os.path.relpath(audio_path, input_root)
        out_path = os.path.join(output_root, rel_path[: -len(input_suffix)] + output_suffix)
    else:
        out_path = audio_path[: -len(input_suffix)] + output_suffix

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return out_path


def merge_adjacent_frames(features):
    """Average adjacent model frames to match the 25 FPS feature grid."""
    even_frames = features[::2]
    odd_frames = features[1::2]
    frame_count = min(len(even_frames), len(odd_frames))
    if frame_count == 0:
        return features[:0]
    return (even_frames[:frame_count] + odd_frames[:frame_count]) / 2


def model_input_dtype(model):
    """Infer a floating-point dtype from model parameters."""
    for parameter in model.parameters():
        if parameter.is_floating_point():
            return parameter.dtype
    return torch.float32


@torch.no_grad()
def extract_whisper(audio_paths, model_config, input_suffix, sample_rate, device, input_root=None, output_root=None, overwrite=False):
    """Extract Whisper encoder features for all provided audio files."""
    model_name = model_config["model_name"]
    cache_dir = model_config["cache_dir"]
    output_suffix = model_config["output_suffix"]

    whisper_model = WhisperModel.from_pretrained(model_name, cache_dir=cache_dir).to(device)
    processor = WhisperProcessor.from_pretrained(model_name, cache_dir=cache_dir)
    whisper_model.eval()
    input_dtype = model_input_dtype(whisper_model)
    print(f"[INFO] Whisper model dtype: {input_dtype}")

    for in_path in tqdm(audio_paths, desc="Whisper"):
        out_path = output_path(in_path, input_suffix, output_suffix, input_root=input_root, output_root=output_root)
        if os.path.exists(out_path) and not overwrite:
            print(f"[INFO] Feature file exists, skipping: {out_path}")
            continue

        print(f"[INFO] ===== extract Whisper features from {in_path} =====")
        speech_16k, _ = librosa.load(in_path, sr=sample_rate)

        frame_shift = 640

        clip_length = frame_shift * 750
        num_iter = len(speech_16k) // clip_length
        expected_t = len(speech_16k) // frame_shift

        hidden_chunks = []
        for i in range(num_iter):
            if i == 0:
                start_idx = 0
                end_idx = clip_length - frame_shift
            else:
                start_idx = clip_length * i
                end_idx = start_idx + (clip_length - frame_shift)
            audio_clip = speech_16k[start_idx:end_idx]
            input_features = processor(audio_clip, sampling_rate=sample_rate, return_tensors="pt").input_features.to(
                device=device,
                dtype=input_dtype,
            )
            hidden_chunks.append(whisper_model.encoder(input_features).last_hidden_state[0])

        tail = speech_16k[clip_length * num_iter:] if num_iter > 0 else speech_16k
        if len(tail) >= frame_shift:
            input_features = processor(tail, sampling_rate=sample_rate, return_tensors="pt").input_features.to(
                device=device,
                dtype=input_dtype,
            )
            hidden_chunks.append(whisper_model.encoder(input_features).last_hidden_state[0])
        else:
            print(f"[INFO] skip the last {len(tail)} audio samples")

        if not hidden_chunks:
            print(f"[WARN] No Whisper feature produced for {in_path}")
            continue

        features = torch.cat(hidden_chunks, dim=0).cpu()

        if abs(features.shape[0] - expected_t * 2) > 1500:
            raise AssertionError(f"Expected about {expected_t} frames, got {features.shape[0]} frames")

        merged_features = merge_adjacent_frames(features)

        if merged_features.shape[0] < expected_t:
            merged_features = torch.nn.functional.pad(merged_features, (0, 0, 0, expected_t - merged_features.shape[0]))
        else:
            merged_features = merged_features[:expected_t]

        np.save(out_path, merged_features.float().detach().numpy())
        print(f"[INFO] Whisper feature shape: {merged_features.shape}, saved to {out_path}")


def normalize_extractors(extractors, available_models):
    """Validate requested extractor names."""
    if "all" in extractors:
        return list(available_models)
    unknown = sorted(set(extractors) - set(available_models))
    if unknown:
        choices = ", ".join(sorted(available_models))
        raise ValueError(f"Unknown extractor(s): {', '.join(unknown)}. Available extractors: {choices}, all")
    return extractors


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Extract Whisper audio features.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to extraction_config.yml.")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset key from paths.data_roots in the config.")
    parser.add_argument("--split", type=str, default=None, help="Dataset split key under the selected dataset, e.g. train, val, test, test-base, or test-additional.")
    parser.add_argument("--extractors", nargs="+", default=None, help="Extractor model(s) from config, e.g. whisper or all.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing feature .npy files.")
    return parser.parse_args()


def main():
    """Run the selected audio feature extractors."""
    args = parse_args()
    config = load_config(args.config)
    audio_config = get_audio_config(config)

    dataset = args.dataset or audio_config["default_dataset"]
    split = args.split or audio_config["default_split"]
    requested_extractors = args.extractors or audio_config.get("default_extractors", ["whisper"])
    model_configs = audio_config["models"]
    extractors = normalize_extractors(requested_extractors, model_configs.keys())

    sample_rate = int(audio_config["sample_rate"])
    input_suffix = audio_config["input_suffix"]
    raw_input_suffix = audio_config["raw_input_suffix"]

    skip_existing_outputs = config.get("runtime", {}).get("skip_existing_outputs", True)
    overwrite = args.overwrite or not skip_existing_outputs

    base_dir, output_dir = resolve_dataset_paths(config, dataset, split)
    audio_paths = get_resampled_audio_paths(base_dir, raw_input_suffix, input_suffix, sample_rate)
    print(f"[INFO] Found {len(audio_paths)} resampled audio files in {base_dir}")
    if output_dir:
        print(f"[INFO] Feature outputs will be saved under {output_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    if "whisper" in extractors:
        extract_whisper(
            audio_paths,
            model_configs["whisper"],
            input_suffix,
            sample_rate,
            device,
            input_root=base_dir,
            output_root=output_dir,
            overwrite=overwrite,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
