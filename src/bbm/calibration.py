from __future__ import annotations

import random

import cv2
import numpy as np
import torch


def instances_from_color_mask(mask_bgr: np.ndarray) -> list[np.ndarray]:
    instances: list[np.ndarray] = []
    for color in np.unique(mask_bgr.reshape(-1, 3), axis=0):
        if np.all(color == 0):
            continue
        instance = np.all(mask_bgr == color, axis=2).astype(np.uint8)
        if instance.any():
            instances.append(instance)
    return instances


def _predicted_instances(binary: np.ndarray, min_area: int) -> tuple[list[np.ndarray], list[int]]:
    count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    instances, areas = [], []
    for label_id in range(1, count):
        instance = (labels == label_id).astype(np.uint8)
        area = int(instance.sum())
        if area >= min_area:
            instances.append(instance)
            areas.append(area)
    return instances, areas


def _union_iou(ground_truth: list[np.ndarray], predicted: list[np.ndarray]) -> float:
    if not ground_truth and not predicted:
        return 1.0
    if not ground_truth or not predicted:
        return 0.0
    gt = np.logical_or.reduce([mask > 0 for mask in ground_truth])
    pred = np.logical_or.reduce([mask > 0 for mask in predicted])
    union = np.logical_or(gt, pred).sum()
    return float(np.logical_and(gt, pred).sum() / max(union, 1))


def _boundary_f1(ground_truth: list[np.ndarray], predicted: list[np.ndarray], delta: int = 2) -> float:
    if not ground_truth and not predicted:
        return 1.0
    if not ground_truth or not predicted:
        return 0.0
    gt = np.logical_or.reduce([mask > 0 for mask in ground_truth]).astype(np.uint8)
    pred = np.logical_or.reduce([mask > 0 for mask in predicted]).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    gt_boundary = (cv2.morphologyEx(gt, cv2.MORPH_GRADIENT, kernel) > 0).astype(np.uint8)
    pred_boundary = (cv2.morphologyEx(pred, cv2.MORPH_GRADIENT, kernel) > 0).astype(np.uint8)
    if not gt_boundary.any() or not pred_boundary.any():
        return 0.0
    distance_to_gt = cv2.distanceTransform(1 - gt_boundary, cv2.DIST_L2, 3)
    distance_to_pred = cv2.distanceTransform(1 - pred_boundary, cv2.DIST_L2, 3)
    precision = float((distance_to_gt[pred_boundary > 0] <= delta).mean())
    recall = float((distance_to_pred[gt_boundary > 0] <= delta).mean())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _fragmentation_penalty(areas: list[int], min_area: int) -> float:
    if not areas:
        return 0.0
    threshold = max(float(min_area), float(np.median(areas)) * 0.2)
    small = sum(area < threshold for area in areas)
    return float(small / len(areas))


def calibrate_tau(
    predictions_and_masks: list[tuple[np.ndarray, np.ndarray]],
    *,
    reference_count: int = 2,
    min_area: int = 2000,
    seed: int = 0,
) -> float:
    """Greedy coarse-to-fine seed threshold search from reference pairs."""
    references = list(predictions_and_masks)
    random.Random(seed).shuffle(references)
    references = references[:reference_count]
    if not references:
        return 0.55

    cache = [(prediction, instances_from_color_mask(mask)) for prediction, mask in references]

    def score(tau: float) -> float:
        values = []
        for prediction, ground_truth in cache:
            predicted, areas = _predicted_instances(prediction > tau, min_area)
            count_error = abs(len(predicted) - len(ground_truth))
            boundary = _boundary_f1(ground_truth, predicted)
            union_iou = _union_iou(ground_truth, predicted)
            fragmentation = _fragmentation_penalty(areas, min_area)
            values.append(0.6 * boundary + 0.3 * union_iou - count_error - 0.8 * fragmentation)
        prior = np.exp(-0.5 * ((tau - 0.60) / 0.10) ** 2)
        return float(np.mean(values) + 0.2 * prior)

    def rightmost_best(candidates: np.ndarray) -> float:
        scores = [score(float(candidate)) for candidate in candidates]
        maximum = max(scores)
        indices = [index for index, value in enumerate(scores) if value >= maximum - 1e-8]
        return float(candidates[max(indices)])

    coarse = np.arange(0.30, 0.85 + 1e-9, 0.05, dtype=np.float32)
    coarse_best = rightmost_best(coarse)
    fine = np.arange(max(0.30, coarse_best - 0.06), min(1.0, coarse_best + 0.06) + 1e-12, 0.01, dtype=np.float32)
    return float(np.clip(rightmost_best(fine), -1.0, 1.0))
