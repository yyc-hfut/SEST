"""Extract Gemini window-level embeddings for NoXi/Noxi-J/MPIIGI media.

This script is intentionally separate from ``feature_extract.py``.  The
reference script embeds one whole CSV sample; this one embeds temporal windows
that match the SEST-aligned samples used by the regression models:

    dense window: 288 frames
    center core:   96 frames
    core stride:   288 frames by default

For each role video/audio, the output is one ``.npz`` file containing the
window embeddings and their ``core_start`` positions.  A stored core_start maps
to the dense media span ``[core_start - 96, core_start + 192]`` with the default
96/96 context/core setup.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from tqdm import tqdm


DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("extraction_config.yml")
LABEL_SUFFIX = ".engagement.annotation.csv"
NOXI_ROLES = ("expert", "novice")
MPIIGI_ROLE_PATTERN = re.compile(r"^subjectPos\d+$")
DEFAULT_VIDEO_SUFFIXES = (
    ".video.mp4",
    ".video.avi",
    ".video.mov",
    ".video.mkv",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
)
DEFAULT_AUDIO_SUFFIXES = (
    ".audio_16khz.wav",
    ".audio.wav",
    "_16khz.wav",
    ".wav",
)
DEFAULT_TRANSCRIPT_SUFFIXES = (
    ".audio.transcript.annotation.csv",
    ".transcript.annotation.csv",
    ".audio.transcript.csv",
    ".transcript.csv",
)


@dataclass
class RoleMediaJob:
    dataset: str
    split: str
    session: str
    role: str
    media_path: Optional[Path]
    output_path: Path
    num_frames: int
    label_path: Optional[Path]
    video_path: Optional[Path] = None
    audio_path: Optional[Path] = None
    transcript_paths: Dict[str, Path] = field(default_factory=dict)


@dataclass
class JobStats:
    output_path: str
    source_media: str
    dataset: str
    split: str
    session: str
    role: str
    modality: str
    num_frames: int
    window_frames: int
    core_frames: int
    context_frames: int
    stride_frames: int
    planned_windows: int
    completed_windows: int
    complete: bool


@dataclass
class TranscriptEntry:
    start: float
    end: float
    speaker: str
    text: str


class RequestBudgetExhausted(RuntimeError):
    """Raised when the current run reaches the configured request cap."""


def load_config(config_path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required. Please install pyyaml.") from exc

    with config_path.open("r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    cluster_env = raw_config.get("paths", {}).get("cluster_env", {})
    variables = {key: os.environ.get(key, value) for key, value in cluster_env.items()}
    return resolve_config_vars(raw_config, variables)


def resolve_config_vars(value, variables: dict):
    if isinstance(value, dict):
        return {key: resolve_config_vars(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_config_vars(item, variables) for item in value]
    if isinstance(value, str):
        return re.sub(r"\$\{([^}]+)\}", lambda match: variables.get(match.group(1), match.group(0)), value)
    return value


def normalize_split_for_original_data(split: str) -> str:
    if split.endswith("_new"):
        return split[: -len("_new")]
    return split


def unique_existing_paths(paths: Iterable[Path]) -> List[Path]:
    seen = set()
    result = []
    for path in paths:
        if not path.is_dir():
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(path)
    return result


def dataset_root(config: dict, dataset: str) -> Path:
    dataset = normalize_dataset_name(dataset)
    roots = config.get("paths", {}).get("data_roots", {})
    if dataset not in roots:
        choices = ", ".join(sorted(roots))
        raise ValueError(f"Unknown dataset '{dataset}'. Available datasets: {choices}")
    return Path(roots[dataset]).expanduser()


def default_split_dir(config: dict, dataset: str, split: str) -> Path:
    dataset = normalize_dataset_name(dataset)
    return dataset_root(config, dataset) / split


def default_media_roots(config: dict, dataset: str, split: str, modality: str) -> List[Path]:
    dataset = normalize_dataset_name(dataset)
    root = dataset_root(config, dataset)
    split_dir = root / split

    if dataset == "mpiigi":
        base_split = normalize_split_for_original_data(split)
        original_split_dir = root / base_split
        original_subdir = f"originalAudioVideo-{base_split}"
        candidates = []
        if split.endswith("_new"):
            candidates.append(split_dir)
        for candidate_root in (split_dir, original_split_dir):
            candidates.append(candidate_root / original_subdir / original_subdir)
            candidates.append(candidate_root / original_subdir)
        candidates.append(split_dir)
        if original_split_dir != split_dir:
            candidates.append(original_split_dir)
        return unique_existing_paths(candidates)

    return unique_existing_paths([split_dir, root])


def default_output_root(config: dict, dataset: str, split: str, label_root: Optional[Path], input_root: Path) -> Path:
    dataset = normalize_dataset_name(dataset)
    if label_root is not None and label_root.is_dir():
        return label_root

    if dataset == "mpiigi":
        root = dataset_root(config, dataset)
        base_split = normalize_split_for_original_data(split)
        split_dir = root / split
        if split.endswith("_new"):
            return split_dir
        feature_subdir = config.get("paths", {}).get("feature_output_subdirs", {}).get("mpiigi")
        if feature_subdir:
            return split_dir / feature_subdir.format(split=base_split)

    return input_root


def role_from_media_name(file_name: str, suffixes: Sequence[str]) -> Optional[str]:
    for suffix in sorted(suffixes, key=len, reverse=True):
        if not file_name.endswith(suffix):
            continue
        role = file_name[: -len(suffix)]
        role = role.removesuffix(".video").removesuffix(".audio")
        if role:
            return role
    return None


def role_is_valid(dataset: str, role: str) -> bool:
    dataset = normalize_dataset_name(dataset)
    if dataset in {"noxi", "noxi_j"}:
        return role in NOXI_ROLES
    if dataset == "mpiigi":
        return MPIIGI_ROLE_PATTERN.match(role) is not None
    return False


def required_modalities(modality: str) -> set[str]:
    if modality == "avt":
        return {"audio", "video", "text"}
    if modality in {"audio", "video", "text"}:
        return {modality}
    raise ValueError(f"Unsupported modality: {modality}")


def partner_role(dataset: str, role: str) -> Optional[str]:
    dataset = normalize_dataset_name(dataset)
    if dataset in {"noxi", "noxi_j"}:
        return "novice" if role == "expert" else "expert"
    return None


def normalize_dataset_name(dataset: str) -> str:
    aliases = {
        "noxi": "noxi",
        "noxi-base": "noxi",
        "noxi_base": "noxi",
        "noxi_j": "noxi_j",
        "noxi-j": "noxi_j",
        "noxij": "noxi_j",
        "mpiigi": "mpiigi",
        "mpii": "mpiigi",
        "mpiigroupinteraction": "mpiigi",
    }
    key = dataset.strip().lower()
    if key not in aliases:
        choices = ", ".join(sorted(aliases))
        raise ValueError(f"Unknown dataset '{dataset}'. Available datasets: {choices}")
    return aliases[key]


def parse_time_seconds(value) -> Optional[float]:
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    parts = text.replace(",", ".").split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return float(hours) * 3600.0 + float(minutes) * 60.0 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return float(minutes) * 60.0 + float(seconds)
    except ValueError:
        return None
    return None


def sniff_csv_rows(path: Path) -> List[List[str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = []
    for row in csv.reader(raw.splitlines(), dialect):
        cleaned = [cell.strip() for cell in row]
        if any(cleaned):
            rows.append(cleaned)
    return rows


def find_header_index(header: Sequence[str], candidates: Sequence[str]) -> Optional[int]:
    normalized = [cell.strip().lower().replace(" ", "_") for cell in header]
    for candidate in candidates:
        candidate = candidate.lower()
        for index, name in enumerate(normalized):
            if name == candidate or candidate in name:
                return index
    return None


def read_transcript_entries(path: Path, speaker: str) -> List[TranscriptEntry]:
    if not path.is_file():
        return []
    rows = sniff_csv_rows(path)
    if not rows:
        return []

    first = rows[0]
    start_idx = find_header_index(first, ("start", "begin", "from", "start_time", "start_sec"))
    end_idx = find_header_index(first, ("end", "stop", "to", "end_time", "end_sec"))
    text_idx = find_header_index(first, ("text", "transcript", "utterance", "content", "annotation"))
    has_header = start_idx is not None and end_idx is not None and text_idx is not None

    entries = []
    data_rows = rows[1:] if has_header else rows
    for row in data_rows:
        if has_header:
            if max(start_idx, end_idx, text_idx) >= len(row):
                continue
            start = parse_time_seconds(row[start_idx])
            end = parse_time_seconds(row[end_idx])
            text = row[text_idx].strip()
        else:
            if len(row) < 3:
                continue
            start = parse_time_seconds(row[0])
            end = parse_time_seconds(row[1])
            text = " ".join(cell for cell in row[2:] if cell).strip()
        if start is None or end is None or not text:
            continue
        if end < start:
            end = start
        entries.append(TranscriptEntry(float(start), float(end), speaker, text))
    return sorted(entries, key=lambda item: (item.start, item.end, item.speaker))


def transcript_lines(entries: Sequence[TranscriptEntry]) -> List[str]:
    return [
        f"[{entry.speaker} {entry.start:.2f}-{entry.end:.2f}] {entry.text}"
        for entry in entries
    ]


def trim_prompt(prompt: str, max_chars: int) -> str:
    if max_chars <= 0 or len(prompt) <= max_chars:
        return prompt
    marker = "\nPrevious dialogue context:\n"
    if marker not in prompt:
        return prompt[-max_chars:]
    prefix, rest = prompt.split(marker, 1)
    keep = max_chars - len(prefix) - len(marker) - len("\n[...context truncated...]\n")
    if keep <= 0:
        return prompt[-max_chars:]
    return prefix + marker + "[...context truncated...]\n" + rest[-keep:]


def build_engagement_prompt(
    job: RoleMediaJob,
    entries: Sequence[TranscriptEntry],
    start_sec: float,
    end_sec: float,
    args: argparse.Namespace,
) -> tuple[str, int, int, str]:
    if args.include_partner_context:
        candidate_entries = list(entries)
    else:
        candidate_entries = [entry for entry in entries if entry.speaker == job.role]

    current = [
        entry
        for entry in candidate_entries
        if entry.end >= start_sec and entry.start <= end_sec
    ]
    history = [
        entry
        for entry in candidate_entries
        if entry.end < start_sec
    ][-args.context_turns :]

    partner = partner_role(job.dataset, job.role)
    header = (
        "Task: Assess the target participant's engagement during the current time window "
        "using the accompanying audio, video, and dialogue transcript. Focus on visual "
        "attention, body and face orientation, facial affect, speech activity, "
        "responsiveness to the partner, turn-taking, initiative, hesitation, silence, "
        "and whether the target's behavior is relevant to the ongoing interaction. "
        "Use previous dialogue only as context; emphasize evidence from the current window.\n"
        f"Dataset: {job.dataset}\n"
        f"Session: {job.session}\n"
        f"Target participant: {job.role}\n"
        f"Partner participant: {partner or 'unknown'}\n"
        f"Window time: {start_sec:.2f}s - {end_sec:.2f}s\n"
    )
    history_text = "\n".join(transcript_lines(history)) or "(no previous dialogue context available)"
    current_text = "\n".join(transcript_lines(current)) or "(no transcript overlaps the current window)"
    prompt = (
        header
        + "\nPrevious dialogue context:\n"
        + history_text
        + "\n\nCurrent window dialogue:\n"
        + current_text
    )
    prompt = trim_prompt(prompt, args.max_prompt_chars)
    text_hash = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
    return prompt, len(history), len(current), text_hash


def label_paths(label_root: Path, dataset: str, session_filter: Optional[set[str]]) -> List[Path]:
    paths = []
    if not label_root.is_dir():
        return paths
    for path in sorted(label_root.rglob(f"*{LABEL_SUFFIX}")):
        session = path.parent.name
        if session_filter is not None and session not in session_filter:
            continue
        role = path.name[: -len(LABEL_SUFFIX)]
        if role_is_valid(dataset, role):
            paths.append(path)
    return sorted(paths, key=lambda item: (item.parent.name, item.name))


def read_label_length(path: Path) -> int:
    values = np.atleast_1d(np.genfromtxt(path, delimiter="\n", dtype=str))
    return int(values.shape[0])


def ffprobe_duration_seconds(media_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def estimate_num_frames(media_path: Path, target_fps: float) -> int:
    duration = ffprobe_duration_seconds(media_path)
    return max(1, int(np.ceil(duration * target_fps)))


def find_role_media(
    role: str,
    session: str,
    label_session_dir: Optional[Path],
    media_roots: Sequence[Path],
    suffixes: Sequence[str],
) -> Optional[Path]:
    direct_candidates = []
    if label_session_dir is not None:
        direct_candidates.extend(label_session_dir / f"{role}{suffix}" for suffix in suffixes)
    for root in media_roots:
        direct_candidates.extend(root / session / f"{role}{suffix}" for suffix in suffixes)
        direct_candidates.extend(root / f"{role}{suffix}" for suffix in suffixes)

    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    matches = []
    for root in media_roots:
        if not root.is_dir():
            continue
        for path in root.rglob(f"{role}*"):
            if not path.is_file():
                continue
            if role_from_media_name(path.name, suffixes) != role:
                continue
            if session in path.parts:
                matches.append(path)
    return sorted(matches, key=lambda item: (len(item.parts), str(item)))[0] if matches else None


def find_role_transcript(
    role: str,
    session: str,
    label_session_dir: Optional[Path],
    transcript_roots: Sequence[Path],
    suffixes: Sequence[str],
) -> Optional[Path]:
    direct_candidates = []
    if label_session_dir is not None:
        direct_candidates.extend(label_session_dir / f"{role}{suffix}" for suffix in suffixes)
    for root in transcript_roots:
        direct_candidates.extend(root / session / f"{role}{suffix}" for suffix in suffixes)
        direct_candidates.extend(root / f"{role}{suffix}" for suffix in suffixes)
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    matches = []
    for root in transcript_roots:
        if not root.is_dir():
            continue
        for suffix in suffixes:
            for path in root.rglob(f"{role}{suffix}"):
                if path.is_file() and session in path.parts:
                    matches.append(path)
    return sorted(matches, key=lambda item: (len(item.parts), str(item)))[0] if matches else None


def output_path_for_label(output_root: Path, label_root: Path, label_path: Path, output_suffix: str) -> Path:
    rel_parent = label_path.parent.relative_to(label_root)
    role = label_path.name[: -len(LABEL_SUFFIX)]
    output_path = output_root / rel_parent / f"{role}{output_suffix}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def output_path_for_media(output_root: Path, input_root: Path, media_path: Path, suffixes: Sequence[str], output_suffix: str) -> Path:
    rel_path = media_path.relative_to(input_root)
    rel_text = str(rel_path)
    for suffix in sorted(suffixes, key=len, reverse=True):
        if rel_text.endswith(suffix):
            rel_text = rel_text[: -len(suffix)] + output_suffix
            break
    else:
        rel_text = str(rel_path.with_suffix("")) + output_suffix
    output_path = output_root / rel_text
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def collect_jobs(args: argparse.Namespace, config: dict) -> List[RoleMediaJob]:
    args.dataset = normalize_dataset_name(args.dataset)
    required = required_modalities(args.modality)
    split_dir = default_split_dir(config, args.dataset, args.split)
    label_root = args.label_root.expanduser() if args.label_root else split_dir
    session_filter = None if not args.sessions else {session.strip() for session in args.sessions.split(",") if session.strip()}

    video_roots = (
        unique_existing_paths([args.input_root.expanduser()])
        if args.input_root and "video" in required
        else default_media_roots(config, args.dataset, args.split, "video")
        if "video" in required
        else []
    )
    audio_roots = (
        unique_existing_paths([args.audio_root.expanduser()])
        if args.audio_root and "audio" in required
        else unique_existing_paths([args.input_root.expanduser()])
        if args.input_root and "audio" in required and "video" not in required
        else default_media_roots(config, args.dataset, args.split, "audio")
        if "audio" in required
        else []
    )
    transcript_roots = (
        unique_existing_paths([args.transcript_root.expanduser()])
        if args.transcript_root
        else unique_existing_paths([label_root, split_dir])
    )
    if "video" in required and not video_roots:
        raise FileNotFoundError(
            f"No video root found for dataset={args.dataset}, split={args.split}. "
            "Use --input-root to specify the raw video folder."
        )
    if "audio" in required and not audio_roots:
        raise FileNotFoundError(
            f"No audio root found for dataset={args.dataset}, split={args.split}. "
            "Use --audio-root to specify the raw audio folder."
        )

    input_root = (video_roots or audio_roots or transcript_roots)[0]
    output_root = (
        args.output_root.expanduser()
        if args.output_root
        else default_output_root(config, args.dataset, args.split, label_root if label_root.is_dir() else None, input_root)
    )

    jobs = []
    labels = label_paths(label_root, args.dataset, session_filter)
    if labels:
        for label_path in labels:
            session = label_path.parent.name
            role = label_path.name[: -len(LABEL_SUFFIX)]
            video_path = None
            audio_path = None
            if "video" in required:
                video_path = find_role_media(role, session, label_path.parent, video_roots, args.video_suffixes)
            if "audio" in required:
                audio_path = find_role_media(role, session, label_path.parent, audio_roots, args.audio_suffixes)
            if "video" in required and video_path is None:
                logging.warning("Missing video media for %s/%s", session, role)
                continue
            if "audio" in required and audio_path is None:
                logging.warning("Missing audio media for %s/%s", session, role)
                continue

            transcript_paths = {}
            if "text" in required:
                for transcript_role in [role, partner_role(args.dataset, role)]:
                    if not transcript_role:
                        continue
                    transcript_path = find_role_transcript(
                        transcript_role,
                        session,
                        label_path.parent,
                        transcript_roots,
                        args.transcript_suffixes,
                    )
                    if transcript_path is not None:
                        transcript_paths[transcript_role] = transcript_path
                if args.require_transcript and role not in transcript_paths:
                    logging.warning("Missing target transcript for %s/%s", session, role)
                    continue

            media_path = video_path or audio_path
            jobs.append(
                RoleMediaJob(
                    dataset=args.dataset,
                    split=args.split,
                    session=session,
                    role=role,
                    media_path=media_path,
                    output_path=output_path_for_label(output_root, label_root, label_path, args.output_suffix),
                    num_frames=read_label_length(label_path),
                    label_path=label_path,
                    video_path=video_path,
                    audio_path=audio_path,
                    transcript_paths=transcript_paths,
                )
            )
        return jobs

    # Test splits may not contain labels.  In that case, discover media directly
    # and estimate frame counts from media duration at target_fps.
    if "text" in required and "audio" not in required and "video" not in required:
        raise FileNotFoundError("Text-only extraction without labels cannot infer the number of frames.")
    seen = set()
    discovery_roots = video_roots if "video" in required else audio_roots
    discovery_suffixes = args.video_suffixes if "video" in required else args.audio_suffixes
    for root in discovery_roots:
        for media_path in sorted(root.rglob("*")):
            if not media_path.is_file():
                continue
            role = role_from_media_name(media_path.name, discovery_suffixes)
            if role is None or not role_is_valid(args.dataset, role):
                continue
            session = media_path.parent.name
            if session_filter is not None and session not in session_filter:
                continue
            resolved = media_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            video_path = media_path if "video" in required else None
            audio_path = media_path if "audio" in required and "video" not in required else None
            if "audio" in required and audio_path is None:
                audio_path = find_role_media(role, session, media_path.parent, audio_roots, args.audio_suffixes)
            if "video" in required and video_path is None:
                video_path = find_role_media(role, session, media_path.parent, video_roots, args.video_suffixes)
            if "audio" in required and audio_path is None:
                logging.warning("Missing audio media for %s/%s", session, role)
                continue
            if "video" in required and video_path is None:
                logging.warning("Missing video media for %s/%s", session, role)
                continue
            transcript_paths = {}
            if "text" in required:
                for transcript_role in [role, partner_role(args.dataset, role)]:
                    if not transcript_role:
                        continue
                    transcript_path = find_role_transcript(
                        transcript_role,
                        session,
                        media_path.parent,
                        transcript_roots,
                        args.transcript_suffixes,
                    )
                    if transcript_path is not None:
                        transcript_paths[transcript_role] = transcript_path
            jobs.append(
                RoleMediaJob(
                    dataset=args.dataset,
                    split=args.split,
                    session=session,
                    role=role,
                    media_path=video_path or audio_path,
                    output_path=output_path_for_media(output_root, root, media_path, discovery_suffixes, args.output_suffix),
                    num_frames=estimate_num_frames(video_path or audio_path, args.target_fps),
                    label_path=None,
                    video_path=video_path,
                    audio_path=audio_path,
                    transcript_paths=transcript_paths,
                )
            )
    return sorted(jobs, key=lambda item: (item.session, item.role, str(item.media_path)))


def core_start_indices(num_frames: int, core_frames: int, stride_frames: int) -> List[int]:
    if num_frames <= 0:
        return []
    if num_frames <= core_frames:
        return [0]
    starts = list(range(0, num_frames - core_frames + 1, stride_frames))
    tail_start = max(0, num_frames - core_frames)
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)
    return starts


def planned_windows(args: argparse.Namespace, num_frames: int):
    context_frames = int(args.context_frames)
    starts = core_start_indices(num_frames, int(args.core_frames), int(args.stride_frames))
    dense_starts = np.array([start - context_frames for start in starts], dtype=np.int64)
    dense_ends = dense_starts + int(args.window_frames)

    if args.boundary_mode == "skip":
        keep = (dense_starts >= 0) & (dense_ends <= num_frames)
        starts = [start for start, include in zip(starts, keep) if include]
        dense_starts = dense_starts[keep]
        dense_ends = dense_ends[keep]

    clip_starts = np.maximum(dense_starts, 0)
    clip_ends = np.minimum(dense_ends, num_frames)
    return (
        np.array(starts, dtype=np.int64),
        dense_starts.astype(np.int64),
        dense_ends.astype(np.int64),
        clip_starts.astype(np.int64),
        clip_ends.astype(np.int64),
    )


def make_media_clip(
    media_path: Path,
    modality: str,
    start_sec: float,
    duration_sec: float,
    target_fps: float,
    temp_dir: Path,
) -> tuple[Path, str]:
    if duration_sec <= 0:
        raise ValueError(f"Invalid clip duration: {duration_sec}")
    temp_dir.mkdir(parents=True, exist_ok=True)

    if modality == "video":
        out_path = temp_dir / "window.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.6f}",
            "-t",
            f"{duration_sec:.6f}",
            "-i",
            str(media_path),
            "-an",
            "-vf",
            f"fps={target_fps}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-y",
            str(out_path),
        ]
        mime_type = "video/mp4"
    elif modality == "audio":
        out_path = temp_dir / "window.wav"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.6f}",
            "-t",
            f"{duration_sec:.6f}",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "-y",
            str(out_path),
        ]
        mime_type = "audio/wav"
    else:
        raise ValueError(f"Unsupported modality: {modality}")

    subprocess.run(command, check=True)
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced an empty clip: {out_path}")
    return out_path, mime_type


@dataclass
class ApiKeyState:
    label: str
    api_key: str
    max_per_minute: float
    max_per_day: Optional[int]
    requests_today: int = 0
    next_allowed_time: float = 0.0
    cooldown_until: float = 0.0


class GeminiEmbedder:
    def __init__(
        self,
        key_specs: Sequence[dict],
        model_name: str,
        max_per_minute: float,
        max_requests: Optional[int],
        max_attempts: int,
        cooldown_seconds: float,
    ):
        from google import genai

        if not key_specs:
            raise ValueError("At least one Gemini API key is required.")
        self.model_name = model_name
        self.max_requests = max_requests
        self.max_attempts = max(1, int(max_attempts))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.requests = 0
        self.keys = []
        for index, spec in enumerate(key_specs):
            key_max_per_minute = float(spec.get("max_per_minute", max_per_minute))
            key_max_per_day = spec.get("max_per_day")
            self.keys.append(
                ApiKeyState(
                    label=spec.get("label", f"key{index + 1}"),
                    api_key=spec["api_key"],
                    max_per_minute=key_max_per_minute,
                    max_per_day=None if key_max_per_day is None else int(key_max_per_day),
                )
            )
        self.clients = {
            item.label: genai.Client(api_key=item.api_key)
            for item in self.keys
        }
        self.next_key_index = 0

    def usable_keys(self):
        now = time.time()
        return [
            key
            for key in self.keys
            if (key.max_per_day is None or key.requests_today < key.max_per_day)
            and key.cooldown_until <= now
        ]

    def wait_for_key(self) -> ApiKeyState:
        while True:
            if self.max_requests is not None and self.requests >= self.max_requests:
                raise RequestBudgetExhausted(f"Reached --max-requests={self.max_requests}")
            usable = self.usable_keys()
            if usable:
                key = usable[self.next_key_index % len(usable)]
                self.next_key_index += 1
                now = time.time()
                if key.next_allowed_time > now:
                    time.sleep(key.next_allowed_time - now)
                return key
            future_times = [
                key.cooldown_until
                for key in self.keys
                if key.max_per_day is None or key.requests_today < key.max_per_day
            ]
            if not future_times:
                raise RequestBudgetExhausted("All configured Gemini API keys reached their daily request limit.")
            sleep_for = max(1.0, min(future_times) - time.time())
            logging.warning("All Gemini keys are cooling down; sleeping %.1fs", sleep_for)
            time.sleep(sleep_for)

    def embed_contents(self, contents: list) -> np.ndarray:
        if self.max_requests is not None and self.requests >= self.max_requests:
            raise RequestBudgetExhausted(f"Reached --max-requests={self.max_requests}")

        last_error = None
        for _ in range(self.max_attempts):
            key = self.wait_for_key()
            try:
                result = self.clients[key.label].models.embed_content(
                    model=self.model_name,
                    contents=contents,
                )
                self.requests += 1
                key.requests_today += 1
                if key.max_per_minute > 0:
                    key.next_allowed_time = time.time() + 60.0 / key.max_per_minute
                return np.asarray(result.embeddings[0].values, dtype=np.float32)
            except Exception as exc:
                last_error = exc
                key.cooldown_until = time.time() + self.cooldown_seconds
                logging.warning(
                    "Gemini request failed with %s; cooling down %s for %.1fs",
                    type(exc).__name__,
                    key.label,
                    self.cooldown_seconds,
                )
        raise last_error

    def embed_file(self, media_path: Path, mime_type: str) -> np.ndarray:
        with media_path.open("rb") as f:
            media_bytes = f.read()
        return self.embed_contents([{"inline_data": {"data": media_bytes, "mime_type": mime_type}}])


def save_embeddings(
    path: Path,
    embeddings: List[np.ndarray],
    args: argparse.Namespace,
    job: RoleMediaJob,
    core_starts: np.ndarray,
    dense_starts: np.ndarray,
    dense_ends: np.ndarray,
    clip_starts: np.ndarray,
    clip_ends: np.ndarray,
    complete: bool,
    text_hashes: Optional[np.ndarray] = None,
    history_counts: Optional[np.ndarray] = None,
    current_counts: Optional[np.ndarray] = None,
) -> None:
    matrix = np.stack(embeddings).astype(np.float32, copy=False) if embeddings else np.empty((0, 0), dtype=np.float32)
    count = matrix.shape[0]
    metadata = {
        "dataset": job.dataset,
        "split": job.split,
        "session": job.session,
        "role": job.role,
        "source_media": None if job.media_path is None else str(job.media_path),
        "source_video": None if job.video_path is None else str(job.video_path),
        "source_audio": None if job.audio_path is None else str(job.audio_path),
        "transcript_paths": {role: str(path) for role, path in job.transcript_paths.items()},
        "label_path": None if job.label_path is None else str(job.label_path),
        "model": args.model_name,
        "modality": args.modality,
        "target_fps": args.target_fps,
        "window_frames": args.window_frames,
        "core_frames": args.core_frames,
        "context_frames": args.context_frames,
        "stride_frames": args.stride_frames,
        "boundary_mode": args.boundary_mode,
        "num_frames": job.num_frames,
        "context_turns": getattr(args, "context_turns", 0),
        "include_partner_context": getattr(args, "include_partner_context", False),
        "max_prompt_chars": getattr(args, "max_prompt_chars", 0),
        "complete": bool(complete),
    }
    if text_hashes is None:
        text_hashes = np.array([""] * len(core_starts), dtype="U40")
    if history_counts is None:
        history_counts = np.zeros(len(core_starts), dtype=np.int64)
    if current_counts is None:
        current_counts = np.zeros(len(core_starts), dtype=np.int64)
    np.savez_compressed(
        path,
        embedding=matrix,
        core_starts=core_starts[:count],
        dense_starts=dense_starts[:count],
        dense_ends=dense_ends[:count],
        clip_starts=clip_starts[:count],
        clip_ends=clip_ends[:count],
        planned_core_starts=core_starts,
        planned_dense_starts=dense_starts,
        planned_dense_ends=dense_ends,
        planned_clip_starts=clip_starts,
        planned_clip_ends=clip_ends,
        text_hashes=text_hashes[:count],
        history_turn_counts=history_counts[:count],
        current_turn_counts=current_counts[:count],
        planned_text_hashes=text_hashes,
        planned_history_turn_counts=history_counts,
        planned_current_turn_counts=current_counts,
        metadata=json.dumps(metadata, ensure_ascii=False),
        complete=np.array(bool(complete)),
    )


def load_partial_embeddings(path: Path, planned_core_starts: np.ndarray) -> List[np.ndarray]:
    if not path.is_file():
        return []
    data = np.load(path, allow_pickle=False)
    embeddings = data["embedding"]
    old_planned = data["planned_core_starts"] if "planned_core_starts" in data.files else None
    if old_planned is not None and not np.array_equal(old_planned, planned_core_starts):
        logging.warning("Existing output has different planned starts, recomputing: %s", path)
        return []
    return [row.astype(np.float32, copy=False) for row in embeddings]


def output_is_complete(path: Path, planned_core_starts: np.ndarray) -> bool:
    if not path.is_file():
        return False
    try:
        data = np.load(path, allow_pickle=False)
        complete = bool(np.asarray(data["complete"]).item()) if "complete" in data.files else False
        embeddings = data["embedding"]
        old_planned = data["planned_core_starts"] if "planned_core_starts" in data.files else None
        return complete and embeddings.shape[0] == planned_core_starts.shape[0] and np.array_equal(old_planned, planned_core_starts)
    except Exception:
        return False


def load_job_transcripts(job: RoleMediaJob) -> List[TranscriptEntry]:
    entries = []
    for speaker, path in sorted(job.transcript_paths.items()):
        entries.extend(read_transcript_entries(path, speaker))
    return sorted(entries, key=lambda item: (item.start, item.end, item.speaker))


def text_records_for_windows(
    job: RoleMediaJob,
    args: argparse.Namespace,
    clip_starts: np.ndarray,
    clip_ends: np.ndarray,
) -> tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    if "text" not in required_modalities(args.modality):
        empty_hashes = np.array([""] * len(clip_starts), dtype="U40")
        return [""] * len(clip_starts), np.zeros(len(clip_starts), dtype=np.int64), np.zeros(len(clip_starts), dtype=np.int64), empty_hashes

    transcript_entries = load_job_transcripts(job)
    prompts = []
    history_counts = []
    current_counts = []
    hashes = []
    for start_frame, end_frame in zip(clip_starts, clip_ends):
        start_sec = float(start_frame) / args.target_fps
        end_sec = float(end_frame) / args.target_fps
        prompt, history_count, current_count, text_hash = build_engagement_prompt(
            job,
            transcript_entries,
            start_sec,
            end_sec,
            args,
        )
        prompts.append(prompt)
        history_counts.append(history_count)
        current_counts.append(current_count)
        hashes.append(text_hash)
    return (
        prompts,
        np.asarray(history_counts, dtype=np.int64),
        np.asarray(current_counts, dtype=np.int64),
        np.asarray(hashes, dtype="U40"),
    )


def build_window_contents(
    job: RoleMediaJob,
    args: argparse.Namespace,
    prompt: str,
    start_sec: float,
    duration_sec: float,
    temp_dir: Path,
) -> list:
    contents = []
    required = required_modalities(args.modality)
    if "text" in required:
        contents.append({"text": prompt})
    if "audio" in required:
        if job.audio_path is None:
            raise FileNotFoundError(f"Missing audio path for {job.session}/{job.role}")
        audio_clip, audio_mime = make_media_clip(
            job.audio_path,
            "audio",
            start_sec,
            duration_sec,
            args.target_fps,
            temp_dir / "audio",
        )
        with audio_clip.open("rb") as f:
            contents.append({"inline_data": {"data": f.read(), "mime_type": audio_mime}})
    if "video" in required:
        if job.video_path is None:
            raise FileNotFoundError(f"Missing video path for {job.session}/{job.role}")
        video_clip, video_mime = make_media_clip(
            job.video_path,
            "video",
            start_sec,
            duration_sec,
            args.target_fps,
            temp_dir / "video",
        )
        with video_clip.open("rb") as f:
            contents.append({"inline_data": {"data": f.read(), "mime_type": video_mime}})
    return contents


def extract_job(job: RoleMediaJob, args: argparse.Namespace, embedder: GeminiEmbedder) -> JobStats:
    core_starts, dense_starts, dense_ends, clip_starts, clip_ends = planned_windows(args, job.num_frames)
    planned = int(core_starts.shape[0])
    if planned == 0:
        raise ValueError(f"No windows planned for {job.session}/{job.role}")
    prompts, history_counts, current_counts, text_hashes = text_records_for_windows(
        job,
        args,
        clip_starts,
        clip_ends,
    )

    if output_is_complete(job.output_path, core_starts) and not args.overwrite:
        logging.info("Skip complete output: %s", job.output_path)
        return JobStats(
            output_path=str(job.output_path),
            source_media=str(job.media_path),
            dataset=job.dataset,
            split=job.split,
            session=job.session,
            role=job.role,
            modality=args.modality,
            num_frames=job.num_frames,
            window_frames=args.window_frames,
            core_frames=args.core_frames,
            context_frames=args.context_frames,
            stride_frames=args.stride_frames,
            planned_windows=planned,
            completed_windows=planned,
            complete=True,
        )

    embeddings: List[np.ndarray] = []
    if job.output_path.is_file() and not args.overwrite:
        embeddings = load_partial_embeddings(job.output_path, core_starts)

    start_index = len(embeddings)
    iterator = range(start_index, planned)
    for index in tqdm(iterator, desc=f"{job.session}/{job.role}", leave=False):
        start_frame = int(clip_starts[index])
        end_frame = int(clip_ends[index])
        if end_frame <= start_frame:
            logging.warning("Skip empty clipped window %s/%s index=%d", job.session, job.role, index)
            continue
        start_sec = start_frame / args.target_fps
        duration_sec = (end_frame - start_frame) / args.target_fps
        with tempfile.TemporaryDirectory(prefix="gemini_window_") as tmp:
            contents = build_window_contents(
                job,
                args,
                prompts[index],
                start_sec,
                duration_sec,
                Path(tmp),
            )
            embeddings.append(embedder.embed_contents(contents))
        save_embeddings(
            job.output_path,
            embeddings,
            args,
            job,
            core_starts,
            dense_starts,
            dense_ends,
            clip_starts,
            clip_ends,
            complete=len(embeddings) == planned,
            text_hashes=text_hashes,
            history_counts=history_counts,
            current_counts=current_counts,
        )

    complete = len(embeddings) == planned
    save_embeddings(
        job.output_path,
        embeddings,
        args,
        job,
        core_starts,
        dense_starts,
        dense_ends,
        clip_starts,
        clip_ends,
        complete=complete,
        text_hashes=text_hashes,
        history_counts=history_counts,
        current_counts=current_counts,
    )
    return JobStats(
        output_path=str(job.output_path),
        source_media=str(job.media_path),
        dataset=job.dataset,
        split=job.split,
        session=job.session,
        role=job.role,
        modality=args.modality,
        num_frames=job.num_frames,
        window_frames=args.window_frames,
        core_frames=args.core_frames,
        context_frames=args.context_frames,
        stride_frames=args.stride_frames,
        planned_windows=planned,
        completed_windows=len(embeddings),
        complete=complete,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Gemini embeddings for 288-frame SEST windows.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--modality", type=str, default="video", choices=["video", "audio", "text", "avt"])
    parser.add_argument("--input-root", type=Path, default=None, help="Raw media root. Defaults are inferred from config.")
    parser.add_argument("--audio-root", type=Path, default=None, help="Raw audio root for --modality avt.")
    parser.add_argument("--transcript-root", type=Path, default=None, help="Transcript root. Defaults to the label/split folder.")
    parser.add_argument("--label-root", type=Path, default=None, help="Folder containing annotation CSVs. Defaults to dataset split dir.")
    parser.add_argument("--output-root", type=Path, default=None, help="Output root. Defaults to the label split dir when labels exist.")
    parser.add_argument("--sessions", type=str, default="", help="Optional comma-separated session ids, e.g. 001,002.")
    parser.add_argument("--model-name", type=str, default="gemini-embedding-2")
    parser.add_argument("--api-key", type=str, default=None, help="Single Gemini API key. Overrides config api_keys.")
    parser.add_argument("--target-fps", type=float, default=25.0)
    parser.add_argument("--window-frames", type=int, default=288)
    parser.add_argument("--core-frames", type=int, default=96)
    parser.add_argument("--context-frames", type=int, default=96)
    parser.add_argument("--stride-frames", type=int, default=288)
    parser.add_argument("--boundary-mode", choices=["clip", "skip"], default="clip")
    parser.add_argument("--max-per-minute", type=float, default=90.0)
    parser.add_argument("--max-per-day", type=int, default=None)
    parser.add_argument("--max-requests", type=int, default=None, help="Stop after this many API requests in the current run.")
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--cooldown-seconds", type=float, default=60.0)
    parser.add_argument("--max-jobs", type=int, default=None, help="Debug option: process only the first N role files.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-suffix", type=str, default=None)
    parser.add_argument("--video-suffixes", nargs="*", default=list(DEFAULT_VIDEO_SUFFIXES))
    parser.add_argument("--audio-suffixes", nargs="*", default=list(DEFAULT_AUDIO_SUFFIXES))
    parser.add_argument("--transcript-suffixes", nargs="*", default=list(DEFAULT_TRANSCRIPT_SUFFIXES))
    parser.add_argument("--context-turns", type=int, default=12)
    parser.add_argument("--include-partner-context", action="store_true", default=True)
    parser.add_argument("--target-only-context", dest="include_partner_context", action="store_false")
    parser.add_argument("--require-transcript", action="store_true")
    parser.add_argument("--max-prompt-chars", type=int, default=6000)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.window_frames <= 0 or args.core_frames <= 0 or args.stride_frames <= 0:
        raise ValueError("window/core/stride frames must be positive.")
    if args.context_frames < 0:
        raise ValueError("context_frames must be non-negative.")
    expected_window = args.context_frames * 2 + args.core_frames
    if args.window_frames != expected_window:
        raise ValueError(
            f"window_frames must equal context*2+core: got {args.window_frames}, expected {expected_window}."
        )
    if args.output_suffix is None:
        args.output_suffix = f".gemini_{args.modality}_{args.window_frames}_stride{args.stride_frames}.npz"
    if args.context_turns < 0:
        raise ValueError("context_turns must be >= 0.")
    if args.max_prompt_chars < 0:
        raise ValueError("max_prompt_chars must be >= 0.")


def gemini_config(config: dict) -> dict:
    return config.get("extractors", {}).get("gemini_window_features", {})


def apply_config_defaults(args: argparse.Namespace, config: dict) -> None:
    extractor_config = gemini_config(config)
    args.model_name = args.model_name or extractor_config.get("default_model", "gemini-embedding-2")
    text_context = extractor_config.get("text_context", {})
    if text_context:
        args.context_turns = int(text_context.get("context_turns", args.context_turns))
        args.include_partner_context = bool(text_context.get("include_partner", args.include_partner_context))
        args.max_prompt_chars = int(text_context.get("max_prompt_chars", args.max_prompt_chars))
    retry_config = extractor_config.get("retry", {})
    if retry_config:
        args.max_attempts = int(retry_config.get("max_attempts", args.max_attempts))
        args.cooldown_seconds = float(retry_config.get("cooldown_seconds", args.cooldown_seconds))


def resolve_api_key_specs(args: argparse.Namespace, config: dict) -> List[dict]:
    if args.api_key:
        return [
            {
                "label": "cli",
                "api_key": args.api_key,
                "max_per_minute": args.max_per_minute,
                "max_per_day": args.max_per_day,
            }
        ]

    specs = []
    for index, item in enumerate(gemini_config(config).get("api_keys", []), start=1):
        literal_key = ""
        if isinstance(item, str):
            env_name = item
            max_per_minute = args.max_per_minute
            max_per_day = args.max_per_day
            label = env_name
        elif isinstance(item, dict):
            env_name = item.get("env")
            literal_key = item.get("key") or item.get("api_key") or ""
            label = item.get("label") or env_name or f"config_key_{index}"
            max_per_minute = item.get("max_per_minute", args.max_per_minute)
            max_per_day = item.get("max_per_day", args.max_per_day)
        else:
            continue
        api_key = str(literal_key).strip() or (os.environ.get(env_name, "") if env_name else "")
        if not api_key:
            if env_name:
                logging.warning("Skipping Gemini API key %s because env %s is not set.", label, env_name)
            else:
                logging.warning("Skipping Gemini API key %s because no key/api_key value is configured.", label)
            continue
        specs.append(
            {
                "label": label,
                "api_key": api_key,
                "max_per_minute": max_per_minute,
                "max_per_day": max_per_day,
            }
        )

    if specs:
        return specs

    fallback = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if fallback:
        return [
            {
                "label": "GEMINI_API_KEY" if os.environ.get("GEMINI_API_KEY") else "GOOGLE_API_KEY",
                "api_key": fallback,
                "max_per_minute": args.max_per_minute,
                "max_per_day": args.max_per_day,
            }
        ]
    return []


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    args = parse_args()
    config = load_config(args.config)
    apply_config_defaults(args, config)
    validate_args(args)
    jobs = collect_jobs(args, config)
    if args.max_jobs is not None:
        jobs = jobs[: args.max_jobs]
    if not jobs:
        raise FileNotFoundError(
            f"No {args.modality} jobs found for dataset={args.dataset}, split={args.split}."
        )

    total_windows = sum(planned_windows(args, job.num_frames)[0].shape[0] for job in jobs)
    logging.info("Found %d role media files, planned windows=%d", len(jobs), total_windows)
    for root_job in jobs[:5]:
        logging.info(
            "Job sample: %s/%s media=%s output=%s frames=%d",
            root_job.session,
            root_job.role,
            root_job.media_path,
            root_job.output_path,
            root_job.num_frames,
        )
    if len(jobs) > 5:
        logging.info("... %d more jobs", len(jobs) - 5)
    if args.dry_run:
        return

    key_specs = resolve_api_key_specs(args, config)
    if not key_specs:
        raise ValueError(
            "Missing API key. Pass --api-key, set GEMINI_API_KEY / GOOGLE_API_KEY, "
            "or configure extractors.gemini_window_features.api_keys with env names."
        )
    embedder = GeminiEmbedder(
        key_specs=key_specs,
        model_name=args.model_name,
        max_per_minute=args.max_per_minute,
        max_requests=args.max_requests,
        max_attempts=args.max_attempts,
        cooldown_seconds=args.cooldown_seconds,
    )

    stats = []
    try:
        for job in jobs:
            logging.info("Processing %s/%s -> %s", job.session, job.role, job.output_path)
            stats.append(extract_job(job, args, embedder))
    except RequestBudgetExhausted as exc:
        logging.warning("%s. Partial outputs have been saved and can be resumed.", exc)

    completed = sum(item.completed_windows for item in stats)
    planned = sum(item.planned_windows for item in stats)
    complete_jobs = sum(1 for item in stats if item.complete)
    logging.info(
        "Done. jobs_complete=%d/%d, windows_complete=%d/%d, requests=%d",
        complete_jobs,
        len(jobs),
        completed,
        planned,
        embedder.requests,
    )
    if stats:
        summary_path = Path(stats[-1].output_path).parent / f"gemini_{args.modality}_window_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump([asdict(item) for item in stats], f, indent=2, ensure_ascii=False)
        logging.info("Wrote summary: %s", summary_path)


if __name__ == "__main__":
    main()
