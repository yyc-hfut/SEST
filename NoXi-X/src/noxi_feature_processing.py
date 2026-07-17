# -*- coding: utf-8 -*-
"""Feature-level clipping helpers for NoXi-family datasets."""

import numpy as np


def normalize_clip_ranges(ranges):
    if ranges is None:
        return {}
    if not isinstance(ranges, dict):
        raise ValueError("clip_norm.ranges must be a mapping.")

    normalized = {}
    for feature_name, bounds in ranges.items():
        key = str(feature_name).strip().lower().replace("-", "_")
        if not key:
            raise ValueError("clip_norm.ranges contains an empty feature name.")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(
                f"clip_norm.ranges.{feature_name} must contain [minimum, maximum]."
            )
        minimum = float(bounds[0])
        maximum = float(bounds[1])
        if minimum > maximum:
            raise ValueError(
                f"clip_norm.ranges.{feature_name} minimum ({minimum}) "
                f"must not exceed maximum ({maximum})."
            )
        normalized[key] = (minimum, maximum)
    return normalized


def clip_range_for_modality(modality, clip_ranges):
    modality_name = str(modality).strip().lower().replace("-", "_")
    matches = [
        (feature_name, bounds)
        for feature_name, bounds in clip_ranges.items()
        if feature_name in modality_name
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: len(item[0]))[1]


def clip_feature_blocks(features, modalities, dims, clip_ranges):
    if len(modalities) != len(dims):
        raise ValueError("Cannot clip features: modality/dimension count mismatch.")
    expected_dim = sum(dims)
    if features.shape[-1] != expected_dim:
        raise ValueError(
            f"Cannot clip features: expected last dimension {expected_dim}, "
            f"got {features.shape[-1]}."
        )

    clipped = features.copy()
    start = 0
    for modality, dim in zip(modalities, dims):
        end = start + dim
        bounds = clip_range_for_modality(modality, clip_ranges)
        if bounds is not None:
            clipped[..., start:end] = np.clip(
                clipped[..., start:end],
                bounds[0],
                bounds[1],
            )
        start = end
    return clipped.astype(np.float32, copy=False)


def format_clip_ranges(clip_ranges):
    return ", ".join(
        f"{name}=[{minimum:g}, {maximum:g}]"
        for name, (minimum, maximum) in clip_ranges.items()
    )
