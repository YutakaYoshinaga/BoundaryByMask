from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def color_part_masks(
    mask_bgr: np.ndarray,
    *,
    black_threshold: int = 5,
    color_quantization: int = 8,
    min_area: int = 50,
    open_kernel: int = 15,
    close_kernel: int = 9,
) -> list[np.ndarray]:
    """Split a color instance annotation into binary masks.

    This intentionally retains the experiment implementation: colors are
    quantized before splitting and each color is morphologically cleaned.
    """
    gray = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)
    foreground = gray > black_threshold
    rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
    quantized = (rgb // color_quantization) * color_quantization
    colors = np.unique(quantized[foreground], axis=0) if foreground.any() else []
    open_fp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    close_fp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
    masks: list[np.ndarray] = []
    for color in colors:
        selected = np.all(quantized == color, axis=2) & foreground
        binary = selected.astype(np.uint8) * 255
        binary = cv2.medianBlur(binary, 5)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_fp)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_fp)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        kept = np.zeros_like(binary)
        for label_id in range(1, count):
            if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
                kept[labels == label_id] = 255
        if kept.any():
            masks.append(kept)
    return masks


def signed_distance(mask_bgr: np.ndarray) -> np.ndarray:
    """Return the experiment SDF in pixels (inside positive)."""
    masks = color_part_masks(mask_bgr)
    height, width = mask_bgr.shape[:2]
    if not masks:
        return np.zeros((height, width), np.float32)
    distances = []
    union = np.zeros((height, width), np.uint8)
    for mask in masks:
        foreground = (mask > 0).astype(np.uint8)
        inside = cv2.distanceTransform(foreground, cv2.DIST_L2, 3)
        outside = cv2.distanceTransform(1 - foreground, cv2.DIST_L2, 3)
        distances.append(np.where(foreground == 1, inside, outside))
        union = cv2.bitwise_or(union, mask)
    unsigned = np.min(np.stack(distances), axis=0)
    sign = np.where(union > 0, 1.0, -1.0)
    return (unsigned * sign).astype(np.float32)


def normalized_sdf(mask_bgr: np.ndarray, clip_px: float) -> np.ndarray:
    return (np.clip(signed_distance(mask_bgr), -clip_px, clip_px) / float(clip_px)).astype(np.float32)


def estimate_clip_width(mask_paths: list[Path], alpha: float, minimum: float, maximum: float) -> float:
    radii: list[float] = []
    for path in mask_paths:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
        for label_id in range(1, count):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area > 0:
                radii.append(math.sqrt(area / math.pi))
    if not radii:
        return 50.0
    # The experiment calls this r_med but computes the arithmetic mean.
    reference_radius = float(np.mean(radii))
    return float(np.clip(alpha * reference_radius, minimum, maximum))
