"""
Tile Blending Utilities for Coastal Erosion Digital Twin.

Overlap-add blending strategies for merging overlapping tile predictions
into seamless full-scene probability maps. Supports Hanning, Gaussian,
and cosine-ramp blending kernels.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Literal, Tuple

import numpy as np

from scripts.utils import get_logger

logger = get_logger(__name__)

BlendMethod = Literal["hanning", "gaussian", "cosine", "uniform"]


# ---------------------------------------------------------------------------
# 1-D kernel builders
# ---------------------------------------------------------------------------

def hann_1d(n: int) -> np.ndarray:
    """Standard Hann window (periodic)."""
    return np.hanning(n).astype(np.float32)


def gaussian_1d(n: int, sigma_frac: float = 0.3) -> np.ndarray:
    """Gaussian window truncated to [0, n-1]."""
    x = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    sigma = sigma_frac
    g = np.exp(-0.5 * (x / sigma) ** 2)
    return (g / g.max()).astype(np.float32)


def cosine_ramp_1d(n: int, ramp_frac: float = 0.25) -> np.ndarray:
    """Uniform centre with raised-cosine ramps at each edge."""
    ramp = int(n * ramp_frac)
    kernel = np.ones(n, dtype=np.float32)
    if ramp > 0:
        cos_up = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp)).astype(np.float32)
        kernel[:ramp] = cos_up
        kernel[-ramp:] = cos_up[::-1]
    return kernel


def uniform_1d(n: int) -> np.ndarray:
    return np.ones(n, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2-D kernel factory
# ---------------------------------------------------------------------------

_KERNEL_FNS: Dict[str, Callable[[int], np.ndarray]] = {
    "hanning": hann_1d,
    "gaussian": gaussian_1d,
    "cosine": cosine_ramp_1d,
    "uniform": uniform_1d,
}


def make_blend_kernel(tile_size: int, method: BlendMethod = "hanning") -> np.ndarray:
    """Construct a 2-D blending kernel via outer product of 1-D kernels.

    Parameters
    ----------
    tile_size : int
        Square tile edge length in pixels.
    method : BlendMethod
        One of 'hanning', 'gaussian', 'cosine', 'uniform'.

    Returns
    -------
    np.ndarray
        Float32 array of shape (tile_size, tile_size) with values in [0, 1].
    """
    if method not in _KERNEL_FNS:
        raise ValueError(f"Unknown blend method '{method}'. Choose from {list(_KERNEL_FNS)}")
    k1d = _KERNEL_FNS[method](tile_size)
    kernel = np.outer(k1d, k1d).astype(np.float32)
    # Normalise so maximum weight = 1
    kernel /= kernel.max()
    return kernel


# ---------------------------------------------------------------------------
# Blending accumulator
# ---------------------------------------------------------------------------

class BlendAccumulator:
    """Online overlap-add accumulator for tiled predictions.

    Usage::

        acc = BlendAccumulator(H=10000, W=50000, method="hanning", tile_size=512)
        for row, col, tile_prob in tile_predictions:
            acc.add(row, col, tile_prob)
        prob_map = acc.result()

    Parameters
    ----------
    H, W : int
        Full scene dimensions in pixels.
    tile_size : int
        Square tile edge length in pixels.
    method : BlendMethod
        Blending window type.
    """

    def __init__(
        self,
        H: int,
        W: int,
        tile_size: int,
        method: BlendMethod = "hanning",
    ) -> None:
        self.H = H
        self.W = W
        self.tile_size = tile_size
        self._prob_acc = np.zeros((H, W), dtype=np.float64)
        self._weight_acc = np.zeros((H, W), dtype=np.float64)
        self._kernel = make_blend_kernel(tile_size, method).astype(np.float64)
        logger.debug("BlendAccumulator initialised — (%d, %d), tile=%d, method=%s", H, W, tile_size, method)

    def add(self, row: int, col: int, tile_prob: np.ndarray) -> None:
        """Accumulate a (tile_size, tile_size) prediction tile.

        Parameters
        ----------
        row, col : int
            Top-left pixel coordinates of the tile in the full scene.
        tile_prob : np.ndarray
            Float32/64 probability array of shape (tile_size, tile_size).
        """
        h = tile_prob.shape[0]
        w = tile_prob.shape[1]
        r_end = min(row + h, self.H)
        c_end = min(col + w, self.W)
        ah = r_end - row
        aw = c_end - col

        self._prob_acc[row:r_end, col:c_end] += tile_prob[:ah, :aw] * self._kernel[:ah, :aw]
        self._weight_acc[row:r_end, col:c_end] += self._kernel[:ah, :aw]

    def result(self) -> np.ndarray:
        """Return the normalised probability map (H, W) as float32."""
        safe_weights = np.where(self._weight_acc > 0, self._weight_acc, 1.0)
        prob = (self._prob_acc / safe_weights).astype(np.float32)
        # Pixels with no coverage stay 0.0
        prob[self._weight_acc == 0] = 0.0
        return prob

    def reset(self) -> None:
        """Reset accumulators (reuse object for a new scene)."""
        self._prob_acc[:] = 0.0
        self._weight_acc[:] = 0.0

    @property
    def coverage_fraction(self) -> float:
        """Fraction of pixels with at least one tile contribution."""
        return float((self._weight_acc > 0).mean())


# ---------------------------------------------------------------------------
# Multi-model ensemble blending
# ---------------------------------------------------------------------------

def ensemble_blend(
    prob_maps: list,
    weights: list = None,
    method: Literal["mean", "max", "vote"] = "mean",
) -> np.ndarray:
    """Blend multiple model probability maps into a single consensus map.

    Parameters
    ----------
    prob_maps : list of np.ndarray, each (H, W)
        Probability maps from different models or test-time augmentations.
    weights : list of float, optional
        Per-model weights (must sum to 1). Uniform if None.
    method : 'mean', 'max', or 'vote'

    Returns
    -------
    np.ndarray
        Blended float32 probability map (H, W).
    """
    if not prob_maps:
        raise ValueError("prob_maps is empty")

    stack = np.stack(prob_maps, axis=0)  # (M, H, W)

    if method == "mean":
        if weights is not None:
            w = np.array(weights, dtype=np.float32)[:, None, None]
            blended = (stack * w).sum(axis=0)
        else:
            blended = stack.mean(axis=0)
    elif method == "max":
        blended = stack.max(axis=0)
    elif method == "vote":
        # Hard vote: majority of models predict water
        threshold = 0.5
        votes = (stack >= threshold).sum(axis=0)
        blended = (votes >= (len(prob_maps) / 2)).astype(np.float32)
    else:
        raise ValueError(f"Unknown ensemble method '{method}'")

    return blended.astype(np.float32)


# ---------------------------------------------------------------------------
# Test-time augmentation (TTA) blending
# ---------------------------------------------------------------------------

def tta_blend(
    model,
    tile: np.ndarray,
    device,
    threshold: float = 0.5,
) -> np.ndarray:
    """Apply 8 augmentations (flips + rotations) and average predictions.

    Parameters
    ----------
    model : nn.Module
        Trained model in eval mode.
    tile : np.ndarray
        (C, H, W) normalised float32 tile.
    device : torch.device
    threshold : float
        Not applied here — returns blended probability.

    Returns
    -------
    np.ndarray
        Averaged probability map (H, W).
    """
    import torch

    augmented = _tta_augment(tile)  # list of (C, H, W)
    probs = []

    model.eval()
    with torch.no_grad():
        for aug_tile in augmented:
            x = torch.from_numpy(aug_tile[np.newaxis]).to(device)
            logits = model(x)
            if logits.dim() == 4:
                logits = logits[:, 0]
            prob = torch.sigmoid(logits[0]).cpu().numpy()  # (H, W)
            probs.append(prob)

    # Reverse augmentation before averaging
    reversed_probs = _tta_reverse(probs)
    return np.stack(reversed_probs, axis=0).mean(axis=0).astype(np.float32)


def _tta_augment(tile: np.ndarray) -> list:
    """8 deterministic augmentations (identity + flips + rotations)."""
    augs = []
    for k in range(4):
        rotated = np.rot90(tile, k, axes=(-2, -1))
        augs.append(rotated.copy())
        augs.append(np.flip(rotated, axis=-1).copy())
    return augs


def _tta_reverse(probs: list) -> list:
    """Reverse the 8 augmentations applied in _tta_augment."""
    reversed_ = []
    for i, k in enumerate(range(4)):
        # Forward: rot90 k times, then optionally flip
        p_rot = probs[2 * i]
        p_flip = probs[2 * i + 1]
        # Reverse rotation
        reversed_.append(np.rot90(p_rot, -k, axes=(-2, -1)).copy())
        reversed_.append(np.rot90(np.flip(p_flip, axis=-1), -k, axes=(-2, -1)).copy())
    return reversed_
