from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data import ImageMaskPair, read_bgr
from .encoders import DINOv3Encoder, dino_preprocess


def collect_object_prototype(
    pairs: list[ImageMaskPair], encoder: DINOv3Encoder, long_side: int
) -> np.ndarray:
    """Average L2-normalized DINO patch features inside reference masks."""
    vector_sum: np.ndarray | None = None
    selected_patches = 0
    for pair in pairs:
        bgr = read_bgr(pair.image)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prepared, _ = dino_preprocess(rgb, long_side)
        feature = encoder.encode_grid(prepared)
        mask = cv2.imread(str(pair.mask), cv2.IMREAD_COLOR)
        if mask is None:
            raise FileNotFoundError(pair.mask)
        # Public input is the original color instance mask. Any non-black color
        # belongs to the object, matching createObjectMask_test.py.
        mask = np.any(mask > 0, axis=2).astype(np.uint8)
        mask = cv2.resize(mask, (prepared.shape[1], prepared.shape[0]), interpolation=cv2.INTER_NEAREST)
        grid_mask = cv2.resize(mask, (feature.shape[2], feature.shape[1]), interpolation=cv2.INTER_NEAREST) > 0
        selected = torch.from_numpy(grid_mask).to(feature.device)
        count = int(selected.sum())
        if count == 0:
            continue
        current = feature[:, selected].sum(dim=1).float().cpu().numpy().astype(np.float64)
        vector_sum = current if vector_sum is None else vector_sum + current
        selected_patches += count
    if vector_sum is None or selected_patches == 0:
        raise RuntimeError("No DINO patches were selected by the reference masks")
    prototype = (vector_sum / selected_patches).astype(np.float32)
    return prototype / (np.linalg.norm(prototype) + 1e-12)


@torch.inference_mode()
def localize_object(
    image_bgr: np.ndarray,
    prototype: np.ndarray,
    encoder: DINOv3Encoder,
    *,
    long_side: int,
    threshold: float | None,
    min_area: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cosine-match a query against the stored mean feature vector."""
    original_height, original_width = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    prepared, (resized_height, resized_width) = dino_preprocess(rgb, long_side)
    grid = encoder.encode_grid(prepared)
    features = grid.reshape(grid.shape[0], -1).T
    features = F.normalize(features, p=2, dim=1)
    reference = F.normalize(torch.as_tensor(prototype, device=features.device, dtype=features.dtype), dim=0)
    similarity = (features @ reference).reshape(grid.shape[1], grid.shape[2]).float().cpu().numpy()
    resized_similarity = cv2.resize(similarity, (prepared.shape[1], prepared.shape[0]), interpolation=cv2.INTER_CUBIC)
    resized_similarity = resized_similarity[:resized_height, :resized_width]
    full_similarity = cv2.resize(resized_similarity, (original_width, original_height), interpolation=cv2.INTER_CUBIC)
    used_threshold = float(np.quantile(full_similarity, 0.60) if threshold is None else threshold)
    binary = (full_similarity >= used_threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    kept = np.zeros_like(binary)
    for label_id in range(1, count):
        if int((labels == label_id).sum()) >= min_area:
            kept[labels == label_id] = 1
    return kept.astype(bool), full_similarity.astype(np.float32), used_threshold


def save_prototype(path: str | Path, prototype: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, prototype.astype(np.float32))
