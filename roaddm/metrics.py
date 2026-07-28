"""Binary segmentation metrics used by the RoadDM manuscript."""

from __future__ import annotations

import numpy as np


def _flatten(target: np.ndarray, probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = np.asarray(target).astype(np.uint8).reshape(-1)
    probability = np.asarray(probability, dtype=np.float64).reshape(-1)
    if target.shape != probability.shape:
        raise ValueError("target and probability must contain the same number of elements")
    if not np.isin(target, [0, 1]).all():
        raise ValueError("target must be binary")
    return target, probability


def average_precision(target: np.ndarray, probability: np.ndarray) -> float:
    target, probability = _flatten(target, probability)
    positives = int(target.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-probability, kind="mergesort")
    sorted_target = target[order]
    true_positive = np.cumsum(sorted_target)
    false_positive = np.cumsum(1 - sorted_target)
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    recall = true_positive / positives
    recall_step = np.diff(np.concatenate(([0.0], recall)))
    return float(np.sum(precision * recall_step))


def evaluate_binary(
    target: np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    target, probability = _flatten(target, probability)
    prediction = (probability >= threshold).astype(np.uint8)
    tp = int(((prediction == 1) & (target == 1)).sum())
    tn = int(((prediction == 0) & (target == 0)).sum())
    fp = int(((prediction == 1) & (target == 0)).sum())
    fn = int(((prediction == 0) & (target == 1)).sum())

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    ap = average_precision(target, probability)
    return {
        "pixel_accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(ap),
        "iou": float(iou),
    }
