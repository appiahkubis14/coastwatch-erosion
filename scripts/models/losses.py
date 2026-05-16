"""
models/losses.py — Combined segmentation losses for shoreline detection
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Implements the combined loss function:
    L = α·Focal + β·Dice + γ·Boundary

- Focal Loss:    Addresses class imbalance (water 70% / land 30%)
- Dice Loss:     Optimises overlap quality (IoU proxy)
- Boundary Loss: Penalises misclassification near shoreline edges

Reference:
  Kervadec, H. et al. (2019). Boundary Loss for Highly Unbalanced
  Segmentation. MIDL.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Binary Focal Loss for class-imbalanced segmentation.

    Args:
        gamma: Focusing parameter (default 2.0).
        alpha: Positive-class weight (default 0.25).
        reduction: ``"mean"`` or ``"sum"``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: (B, 1, H, W) raw logits.
            targets: (B, 1, H, W) binary float labels {0, 1}.

        Returns:
            Scalar loss.
        """
        prob = torch.sigmoid(logits)
        targets = targets.float()

        # Standard BCE
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        # Focal weight
        p_t = prob * targets + (1 - prob) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        loss = alpha_t * focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ---------------------------------------------------------------------------
# Dice Loss
# ---------------------------------------------------------------------------

class DiceLoss(nn.Module):
    """Soft Dice Loss for segmentation.

    Args:
        smooth: Laplace smoothing to avoid division by zero.
        sigmoid: Apply sigmoid to logits before computation.
    """

    def __init__(self, smooth: float = 1.0, sigmoid: bool = True) -> None:
        super().__init__()
        self.smooth = smooth
        self.sigmoid = sigmoid

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss.

        Args:
            logits: (B, 1, H, W) raw logits (or probabilities if sigmoid=False).
            targets: (B, 1, H, W) binary float labels.

        Returns:
            Scalar Dice loss in [0, 1].
        """
        if self.sigmoid:
            prob = torch.sigmoid(logits)
        else:
            prob = logits

        targets = targets.float()
        prob_flat = prob.view(prob.shape[0], -1)
        tgt_flat = targets.view(targets.shape[0], -1)

        intersection = (prob_flat * tgt_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            prob_flat.sum(dim=1) + tgt_flat.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()


# ---------------------------------------------------------------------------
# Boundary Loss
# ---------------------------------------------------------------------------

def _compute_boundary(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Extract binary boundary from a segmentation mask.

    Uses morphological dilation via max-pooling.

    Args:
        mask: (B, 1, H, W) binary float mask.
        kernel_size: Dilation kernel size.

    Returns:
        Boundary map (same shape as mask).
    """
    padding = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=padding)
    return (dilated - eroded).clamp(0, 1)


class BoundaryLoss(nn.Module):
    """Boundary-weighted binary segmentation loss.

    Applies higher weight to pixels near the shoreline boundary to sharpen
    the shoreline delineation.

    Args:
        kernel_size: Morphological kernel size for boundary extraction.
        boundary_weight: Additional weight applied to boundary pixels.
    """

    def __init__(self, kernel_size: int = 3, boundary_weight: float = 5.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.boundary_weight = boundary_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute boundary-weighted BCE loss.

        Args:
            logits: (B, 1, H, W) raw logits.
            targets: (B, 1, H, W) binary float labels.

        Returns:
            Scalar loss.
        """
        targets = targets.float()
        boundary = _compute_boundary(targets, self.kernel_size)

        # Weight map: boundary pixels get extra weight
        weight = 1.0 + self.boundary_weight * boundary

        bce = F.binary_cross_entropy_with_logits(logits, targets, weight=weight, reduction="mean")
        return bce


# ---------------------------------------------------------------------------
# Combined Loss
# ---------------------------------------------------------------------------

class CombinedShorelineLoss(nn.Module):
    """Weighted combination of Focal + Dice + Boundary losses.

    Args:
        focal_weight: Weight for Focal Loss component.
        dice_weight: Weight for Dice Loss component.
        boundary_weight: Weight for Boundary Loss component.
        focal_gamma: Focal loss gamma parameter.
        focal_alpha: Focal loss alpha parameter.
        boundary_kernel: Morphological kernel size for boundary extraction.
        boundary_emphasis: Extra weight multiplier on boundary pixels.
    """

    def __init__(
        self,
        focal_weight: float = 0.4,
        dice_weight: float = 0.3,
        boundary_weight: float = 0.3,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
        boundary_kernel: int = 3,
        boundary_emphasis: float = 5.0,
    ) -> None:
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight

        self.focal = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.dice = DiceLoss()
        self.boundary = BoundaryLoss(
            kernel_size=boundary_kernel, boundary_weight=boundary_emphasis
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute combined loss.

        Args:
            logits: (B, 1, H, W) raw model outputs.
            targets: (B, 1, H, W) binary ground-truth masks {0, 1}.

        Returns:
            Scalar combined loss.
        """
        # Ensure channel dim
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        if logits.dim() == 3:
            logits = logits.unsqueeze(1)

        l_focal = self.focal(logits, targets)
        l_dice = self.dice(logits, targets)
        l_boundary = self.boundary(logits, targets)

        total = (
            self.focal_weight * l_focal
            + self.dice_weight * l_dice
            + self.boundary_weight * l_boundary
        )
        return total

    def component_losses(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> dict:
        """Return individual loss components for logging.

        Args:
            logits: Model outputs.
            targets: Ground truth.

        Returns:
            Dict with keys ``focal``, ``dice``, ``boundary``, ``total``.
        """
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        if logits.dim() == 3:
            logits = logits.unsqueeze(1)

        l_f = self.focal(logits, targets).item()
        l_d = self.dice(logits, targets).item()
        l_b = self.boundary(logits, targets).item()
        total = self.focal_weight * l_f + self.dice_weight * l_d + self.boundary_weight * l_b

        return {
            "focal": l_f,
            "dice": l_d,
            "boundary": l_b,
            "total": total,
        }


def build_loss(cfg) -> CombinedShorelineLoss:
    """Build the combined loss from configuration.

    Args:
        cfg: Project configuration.

    Returns:
        :class:`CombinedShorelineLoss`.
    """
    return CombinedShorelineLoss(
        focal_weight=cfg.loss.focal_weight,
        dice_weight=cfg.loss.dice_weight,
        boundary_weight=cfg.loss.boundary_weight,
        focal_gamma=cfg.loss.focal_gamma,
        focal_alpha=cfg.loss.focal_alpha,
    )
