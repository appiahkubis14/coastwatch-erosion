"""
Spatial Block Sampler for Coastal Erosion Digital Twin.

Oversamples chips that contain shoreline pixels (class 1) to counteract
the strong class imbalance (water 70 %, land 30 %, shoreline boundary <<1 %).
Supports pure-random, weighted-random, and block-stratified sampling.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
import rasterio
import torch
from torch.utils.data import Sampler, WeightedRandomSampler

from scripts.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Shoreline Presence Analyser
# ---------------------------------------------------------------------------

class ChipShorlineAnalyser:
    """Pre-compute per-chip statistics to enable weighted sampling.

    Parameters
    ----------
    dataset : CoastalDataset
        Must expose ``_chips``, ``_pairs``, ``tile_size``.
    shoreline_dilation_px : int
        Dilate the water/land boundary by this many pixels when scoring
        how 'shoreline-rich' a chip is.
    """

    def __init__(self, dataset, shoreline_dilation_px: int = 3) -> None:
        self.dataset = dataset
        self.dilation_px = shoreline_dilation_px
        self._weights: Optional[np.ndarray] = None

    def compute_weights(self, power: float = 2.0) -> np.ndarray:
        """Return per-chip sampling weight proportional to shoreline fraction^power.

        Chips with no shoreline get weight 0.1 (still sampled occasionally).
        """
        logger.info("Computing per-chip shoreline weights (%d chips)…", len(self.dataset))
        weights = np.zeros(len(self.dataset), dtype=np.float32)

        for idx in range(len(self.dataset)):
            chip = self.dataset._chips[idx]
            pair = self.dataset._pairs[chip["pair_idx"]]
            r, c = chip["row"], chip["col"]
            ts = self.dataset.tile_size
            window = rasterio.windows.Window(c, r, ts, ts)

            with rasterio.open(pair["label"]) as src:
                mask = src.read(1, window=window).astype(np.uint8)

            shore_frac = self._shoreline_fraction(mask)
            weights[idx] = max(shore_frac ** power, 0.1)

            if (idx + 1) % 500 == 0:
                logger.info("  %d / %d chips analysed", idx + 1, len(self.dataset))

        # Normalise
        weights = weights / weights.sum()
        self._weights = weights
        logger.info("Chip weights computed — min=%.4f, max=%.4f", weights.min(), weights.max())
        return weights

    def _shoreline_fraction(self, mask: np.ndarray) -> float:
        """Fraction of pixels within `dilation_px` of the water/land boundary."""
        if mask.max() == 0 or mask.min() == 1:
            return 0.0
        # Edge detection: XOR of mask with shifted versions
        edge = np.zeros_like(mask, dtype=bool)
        for shift in range(1, self.dilation_px + 1):
            edge |= mask[shift:, :] != mask[:-shift, :]
            edge |= mask[:, shift:] != mask[:, :-shift]
        return float(edge.sum()) / edge.size


# ---------------------------------------------------------------------------
# Weighted Sampler Factory
# ---------------------------------------------------------------------------

def build_weighted_sampler(
    dataset,
    shoreline_power: float = 2.0,
    replacement: bool = True,
) -> WeightedRandomSampler:
    """Build a ``WeightedRandomSampler`` biased toward shoreline-rich chips.

    Parameters
    ----------
    dataset : CoastalDataset
    shoreline_power : float
        Exponent applied to the shoreline fraction (higher = stronger bias).
    replacement : bool
        Whether to sample with replacement (recommended for weighted sampling).
    """
    analyser = ChipShorlineAnalyser(dataset)
    weights = analyser.compute_weights(power=shoreline_power)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(),
        num_samples=len(dataset),
        replacement=replacement,
    )
    logger.info("WeightedRandomSampler built — %d samples, replacement=%s", len(dataset), replacement)
    return sampler


# ---------------------------------------------------------------------------
# Block-Stratified Sampler
# ---------------------------------------------------------------------------

class BlockStratifiedSampler(Sampler):
    """Sample equal numbers of chips from each spatial block per epoch.

    This prevents the model from overfitting to spatially dense regions
    (e.g., many overlapping chips in urban coastal areas).

    Parameters
    ----------
    dataset : CoastalDataset
        Must expose ``pixel_indices``.
    block_size_px : int
        Spatial block edge in pixels (default ~1000 m at 10 m resolution = 100 px).
    chips_per_block : int
        Target number of chips to sample from each block per epoch.
    image_height : int
        Raster height in pixels.
    image_width : int
        Raster width in pixels.
    """

    def __init__(
        self,
        dataset,
        block_size_px: int = 100,
        chips_per_block: int = 10,
        image_height: int = 5000,
        image_width: int = 50000,
    ) -> None:
        self.dataset = dataset
        self.block_size_px = block_size_px
        self.chips_per_block = chips_per_block

        pixel_indices = np.asarray(dataset.pixel_indices)
        block_row = pixel_indices[:, 0] // block_size_px
        block_col = pixel_indices[:, 1] // block_size_px
        block_ids = block_row * (image_width // block_size_px + 1) + block_col

        # Group sample indices by block
        self._block_to_indices: dict = {}
        for i, bid in enumerate(block_ids):
            self._block_to_indices.setdefault(int(bid), []).append(i)

        self._n_blocks = len(self._block_to_indices)
        self._epoch_size = self._n_blocks * chips_per_block
        logger.info(
            "BlockStratifiedSampler — %d blocks × %d chips = %d samples/epoch",
            self._n_blocks,
            chips_per_block,
            self._epoch_size,
        )

    def __iter__(self) -> Iterator[int]:
        indices = []
        for block_indices in self._block_to_indices.values():
            chosen = np.random.choice(
                block_indices,
                size=self.chips_per_block,
                replace=len(block_indices) < self.chips_per_block,
            )
            indices.extend(chosen.tolist())
        np.random.shuffle(indices)
        return iter(indices)

    def __len__(self) -> int:
        return self._epoch_size


# ---------------------------------------------------------------------------
# Balanced Patch Sampler (shoreline / non-shoreline 50:50)
# ---------------------------------------------------------------------------

class BalancedShorelineSampler(Sampler):
    """Sample 50 % shoreline-present and 50 % background chips each epoch.

    Parameters
    ----------
    dataset : CoastalDataset
    shore_threshold : float
        Minimum shoreline fraction for a chip to be classified as 'shoreline'.
    n_samples : int, optional
        Total samples per epoch (default = len(dataset)).
    """

    def __init__(
        self,
        dataset,
        shore_threshold: float = 0.01,
        n_samples: Optional[int] = None,
    ) -> None:
        self.dataset = dataset
        self.n_samples = n_samples or len(dataset)

        analyser = ChipShorlineAnalyser(dataset)
        weights = analyser.compute_weights(power=1.0)  # raw fractions
        self._shore_idx = np.where(weights > shore_threshold)[0]
        self._bg_idx = np.where(weights <= shore_threshold)[0]

        logger.info(
            "BalancedShorelineSampler — shore: %d chips, background: %d chips",
            len(self._shore_idx),
            len(self._bg_idx),
        )
        if len(self._shore_idx) == 0:
            logger.warning("No shoreline chips found — falling back to random sampling")

    def __iter__(self) -> Iterator[int]:
        half = self.n_samples // 2
        if len(self._shore_idx) == 0:
            return iter(np.random.randint(0, len(self.dataset), self.n_samples).tolist())

        shore_sample = np.random.choice(self._shore_idx, size=half, replace=True)
        bg_sample = np.random.choice(self._bg_idx, size=self.n_samples - half, replace=True)
        combined = np.concatenate([shore_sample, bg_sample])
        np.random.shuffle(combined)
        return iter(combined.tolist())

    def __len__(self) -> int:
        return self.n_samples
