"""Shared scoring for training, evaluation, export and lightweight inference."""

import numpy as np

from app.core.taxonomy import TOPIC_CLASSES

THRESHOLDS = tuple(value / 100 for value in range(30, 71, 5))


def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    return np.exp(-np.logaddexp(0, -logits))


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    if scores.ndim != 2 or scores.shape[1] != len(TOPIC_CLASSES) or not np.isfinite(scores).all():
        raise ValueError("模型分数不是有效的 17 类矩阵")
    mask = scores >= threshold
    empty = ~mask.any(axis=1)
    mask[empty, scores[empty].argmax(axis=1)] = True
    return mask


def names(mask) -> list[str]:
    return [label for label, hit in zip(TOPIC_CLASSES, mask, strict=True) if hit]


def label_matrix(samples: list[dict]) -> np.ndarray:
    return np.array([[label in row["labels"] for label in TOPIC_CLASSES] for row in samples])


def threshold_scan(scores: np.ndarray, gold: np.ndarray) -> list[dict]:
    scan = []
    for threshold in THRESHOLDS:
        predicted = apply_threshold(scores, threshold)
        tp = int((gold & predicted).sum())
        fp = int((~gold & predicted).sum())
        fn = int((gold & ~predicted).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        scan.append({"threshold": threshold, "micro_f1": f1, "tp": tp, "fp": fp, "fn": fn})
    return scan
