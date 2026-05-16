"""
models/metrics.py — Segmentation evaluation metrics
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Implements pixel-wise binary segmentation metrics:
  - IoU (Intersection over Union / Jaccard Index)
  - F1 / Dice score
  - Precision
  - Recall

All metrics support threshold-based binarisation of probability maps and
accumulation over batches via MetricAccumulator.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Per-batch metrics (torch tensors)
# ---------------------------------------------------------------------------

def binary_metrics(
    prob: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Compute binary segmentation metrics for one batch.

    Args:
        prob: (B, 1, H, W) predicted probabilities in [0, 1].
        target: (B, 1, H, W) binary ground-truth {0, 1}.
        threshold: Classification threshold.
        eps: Smoothing for numerical stability.

    Returns:
        Dict with keys: ``iou``, ``f1``, ``precision``, ``recall``.
    """
    pred = (prob >= threshold).float()
    target = target.float()

    TP = (pred * target).sum()
    FP = (pred * (1 - target)).sum()
    FN = ((1 - pred) * target).sum()
    TN = ((1 - pred) * (1 - target)).sum()

    precision = float((TP + eps) / (TP + FP + eps))
    recall = float((TP + eps) / (TP + FN + eps))
    f1 = float(2 * TP + eps) / float(2 * TP + FP + FN + eps)
    iou = float((TP + eps) / (TP + FP + FN + eps))

    return {"iou": iou, "f1": f1, "precision": precision, "recall": recall}


# ---------------------------------------------------------------------------
# Metric accumulator for epoch-level tracking
# ---------------------------------------------------------------------------

class MetricAccumulator:
    """Accumulate binary segmentation metrics over multiple batches.

    Usage::

        acc = MetricAccumulator()
        for batch in loader:
            metrics = binary_metrics(probs, targets)
            acc.update(metrics)
        epoch_metrics = acc.compute()
    """

    def __init__(self) -> None:
        self._sums: Dict[str, float] = {}
        self._count: int = 0

    def update(self, metrics: Dict[str, float], n: int = 1) -> None:
        """Add a batch of metrics.

        Args:
            metrics: Dict of metric name → value.
            n: Number of samples in this batch.
        """
        for k, v in metrics.items():
            self._sums[k] = self._sums.get(k, 0.0) + v * n
        self._count += n

    def compute(self) -> Dict[str, float]:
        """Return mean metrics over all accumulated batches.

        Returns:
            Averaged metric dict.
        """
        if self._count == 0:
            return {}
        return {k: v / self._count for k, v in self._sums.items()}

    def reset(self) -> None:
        """Reset accumulators."""
        self._sums.clear()
        self._count = 0


# ---------------------------------------------------------------------------
# Confusion matrix (numpy) — used in validation report
# ---------------------------------------------------------------------------

def confusion_matrix_binary(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[int, int, int, int]:
    """Compute TP, FP, FN, TN from flattened arrays.

    Args:
        pred: Predicted probability or binary array.
        target: Binary ground-truth array.
        threshold: Binarisation threshold.

    Returns:
        Tuple (TP, FP, FN, TN).
    """
    pred_bin = (pred >= threshold).astype(bool)
    target_bin = target.astype(bool)

    TP = int((pred_bin & target_bin).sum())
    FP = int((pred_bin & ~target_bin).sum())
    FN = int((~pred_bin & target_bin).sum())
    TN = int((~pred_bin & ~target_bin).sum())
    return TP, FP, FN, TN


def metrics_from_confusion(
    TP: int, FP: int, FN: int, TN: int, eps: float = 1e-6
) -> Dict[str, float]:
    """Compute metrics from confusion matrix counts.

    Args:
        TP, FP, FN, TN: Confusion matrix values.
        eps: Numerical stability.

    Returns:
        Dict with iou, f1, precision, recall, accuracy.
    """
    precision = (TP + eps) / (TP + FP + eps)
    recall = (TP + eps) / (TP + FN + eps)
    f1 = 2 * TP / (2 * TP + FP + FN + eps)
    iou = TP / (TP + FP + FN + eps)
    accuracy = (TP + TN) / (TP + FP + FN + TN + eps)

    return {
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
    }
