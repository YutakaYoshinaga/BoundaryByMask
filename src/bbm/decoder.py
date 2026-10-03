from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np
from skimage import exposure, filters, measure, segmentation


def _odd_scaled_size(size: int, spatial_scale: float) -> int:
    scaled = max(1, int(round(size * spatial_scale)))
    return scaled if scaled % 2 else scaled + 1


def _object_mask(
    sdf: np.ndarray, threshold: float, spatial_scale: float = 1.0
) -> np.ndarray:
    binary = (sdf > threshold).astype(np.uint8)
    open_size = _odd_scaled_size(5, spatial_scale)
    close_size = _odd_scaled_size(7, spatial_scale)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8), iterations=1
    )
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8), iterations=1
    )
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    kept = np.zeros_like(binary, dtype=bool)
    minimum_area = max(1, int(round(1200 * spatial_scale * spatial_scale)))
    for label_id in range(1, count):
        if int((labels == label_id).sum()) >= minimum_area:
            kept |= labels == label_id
    return kept


def _seeds(
    sdf: np.ndarray, threshold: float, min_area: int, spatial_scale: float = 1.0
) -> np.ndarray:
    object_mask = _object_mask(sdf, threshold, spatial_scale).astype(np.uint8)
    return _seeds_from_object_mask(object_mask, min_area)


def _seeds_from_object_mask(object_mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels = cv2.connectedComponents(object_mask, connectivity=8)
    seeds = np.zeros_like(labels, np.int32)
    next_id = 1
    for label_id in range(1, count):
        if int((labels == label_id).sum()) >= min_area:
            seeds[labels == label_id] = next_id
            next_id += 1
    return seeds


def _adaptive_parameters(object_mask: np.ndarray, seeds: np.ndarray) -> tuple[float, int]:
    areas = [region.area for region in measure.regionprops(seeds) if region.label != 0]
    seed_area = float(sum(areas)) if areas else 0.0
    object_area = float(object_mask.sum())
    coverage = seed_area / max(object_area, 1.0)
    median_area = float(np.median(areas)) if areas else 0.0
    tau_grow = float(np.clip(0.08 + 0.12 * coverage, 0.08, 0.28))
    if coverage < 0.40 and median_area > 0:
        expand_px = int(np.clip(np.sqrt(median_area / np.pi) * 0.04, 3, 14))
    else:
        expand_px = 0
    return tau_grow, expand_px


def reconstruct_instances(
    sdf: np.ndarray,
    image_bgr: np.ndarray,
    *,
    tau_object: float,
    min_instance_area: int,
    tau_grow: float = -1.0,
    expand_px: int = -1,
    edge_weight: float = -1.0,
    spatial_scale: float = 1.0,
) -> np.ndarray:
    """Seed extraction followed by the experiment's SDF/edge watershed refine."""
    if spatial_scale <= 0:
        raise ValueError("spatial_scale must be positive")
    scaled_min_area = max(1, int(round(min_instance_area * spatial_scale * spatial_scale)))
    object_mask = _object_mask(sdf, tau_object, spatial_scale)
    seeds = _seeds_from_object_mask(object_mask.astype(np.uint8), scaled_min_area)
    if not seeds.any():
        return seeds
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    auto_tau, auto_expand = _adaptive_parameters(object_mask, seeds)
    tau_grow = auto_tau if tau_grow < 0 else tau_grow
    expand_px = auto_expand if expand_px < 0 else int(round(expand_px * spatial_scale))
    allowed = sdf > tau_grow
    allowed_or_seed = allowed | (seeds > 0)
    ys, xs = np.where(allowed_or_seed)
    if not len(ys):
        return seeds
    y0, y1 = max(0, int(ys.min()) - 2), min(sdf.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(sdf.shape[1], int(xs.max()) + 3)
    markers = seeds[y0:y1, x0:x1]
    if expand_px > 0:
        markers = segmentation.expand_labels(markers, distance=expand_px)
    energy = -sdf[y0:y1, x0:x1].astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1]
    gray = exposure.equalize_adapthist(gray, clip_limit=0.02)
    edge = filters.sobel(gray).astype(np.float32)
    edge = (edge - edge.min()) / (np.ptp(edge) + 1e-6)
    if edge_weight < 0:
        edge_weight = float(np.clip(1.0 - 0.30 * np.median(edge), 0.60, 0.95))
    energy += edge_weight * edge
    refined = segmentation.watershed(energy, markers=markers, mask=allowed[y0:y1, x0:x1], watershed_line=False)
    labels = np.zeros_like(seeds, np.int32)
    labels[y0:y1, x0:x1] = refined.astype(np.int32)
    for region in measure.regionprops(labels):
        if region.area < scaled_min_area:
            labels[labels == region.label] = 0
    return labels


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    output = np.zeros((*labels.shape, 3), np.uint8)
    for label_id in sorted(int(value) for value in np.unique(labels) if value != 0):
        hue = (label_id * 0.6180339887498949) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        output[labels == label_id] = (int(blue * 255), int(green * 255), int(red * 255))
    return output


def save_segmentation(output_dir: str | Path, stem: str, labels: np.ndarray, image_bgr: np.ndarray) -> None:
    root = Path(output_dir)
    labels_dir, color_dir, overlay_dir, masks_dir = (root / name for name in ("labels", "color", "overlay", "instances"))
    for directory in (labels_dir, color_dir, overlay_dir, masks_dir):
        directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(labels_dir / f"{stem}.png"), labels.astype(np.uint16))
    color = colorize_labels(labels)
    cv2.imwrite(str(color_dir / f"{stem}.png"), color)
    overlay = cv2.addWeighted(image_bgr, 0.55, color, 0.45, 0)
    cv2.imwrite(str(overlay_dir / f"{stem}.png"), overlay)
    image_masks = masks_dir / stem
    image_masks.mkdir(parents=True, exist_ok=True)
    for label_id in sorted(int(value) for value in np.unique(labels) if value != 0):
        cv2.imwrite(str(image_masks / f"mask_{label_id:02d}.png"), (labels == label_id).astype(np.uint8) * 255)
