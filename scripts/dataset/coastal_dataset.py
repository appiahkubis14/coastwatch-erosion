"""
PyTorch Dataset for Coastal Erosion Digital Twin.

Loads 12-channel feature stacks (spectral + SAR + hydrodynamic + morphometric)
and corresponding binary shoreline masks. Supports on-the-fly augmentation,
chip extraction, and exposes pixel_indices and timestamps for CV splitting.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from scripts.utils import Config, get_logger

logger = get_logger(__name__)

# Feature channel order (12 channels)
CHANNEL_NAMES = [
    "NDWI",         # 0
    "MNDWI",        # 1
    "NDVI",         # 2
    "SAVI",         # 3
    "SAR_VV",       # 4
    "SAR_VH",       # 5
    "SAR_entropy",  # 6
    "SAR_contrast", # 7
    "SAR_homogeneity",  # 8
    "wave_height",  # 9
    "tide_level",   # 10
    "wind_speed",   # 11
]


# ---------------------------------------------------------------------------
# Normalisation statistics (pre-computed on training data; update as needed)
# ---------------------------------------------------------------------------

DEFAULT_MEANS = np.array([
    0.05,   # NDWI
    0.10,   # MNDWI
    0.30,   # NDVI
    0.25,   # SAVI
    -12.0,  # SAR_VV (dB)
    -18.0,  # SAR_VH (dB)
    0.50,   # SAR_entropy
    0.30,   # SAR_contrast
    0.70,   # SAR_homogeneity
    1.20,   # wave_height (m)
    0.80,   # tide_level (m)
    4.50,   # wind_speed (m/s)
], dtype=np.float32)

DEFAULT_STDS = np.array([
    0.20,   # NDWI
    0.25,   # MNDWI
    0.20,   # NDVI
    0.15,   # SAVI
    3.50,   # SAR_VV (dB)
    3.00,   # SAR_VH (dB)
    0.20,   # SAR_entropy
    0.15,   # SAR_contrast
    0.15,   # SAR_homogeneity
    0.80,   # wave_height (m)
    0.50,   # tide_level (m)
    2.00,   # wind_speed (m/s)
], dtype=np.float32)


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------

def random_flip(image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if np.random.rand() > 0.5:
        image = np.flip(image, axis=-1).copy()
        mask = np.flip(mask, axis=-1).copy()
    if np.random.rand() > 0.5:
        image = np.flip(image, axis=-2).copy()
        mask = np.flip(mask, axis=-2).copy()
    return image, mask


def random_rotate90(image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = np.random.randint(0, 4)
    image = np.rot90(image, k, axes=(-2, -1)).copy()
    mask = np.rot90(mask, k, axes=(-2, -1)).copy()
    return image, mask


def gaussian_noise(image: np.ndarray, sigma: float = 0.02) -> np.ndarray:
    noise = np.random.randn(*image.shape).astype(np.float32) * sigma
    return image + noise


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CoastalDataset(Dataset):
    """Dataset loading (image, mask) pairs from feature stack GeoTIFFs.

    Expected directory layout::

        features_dir/
            YYYYMM_features.tif   ← 12-band float32 GeoTIFF
        labels_dir/
            YYYYMM_label.tif      ← 1-band uint8 (0=land, 1=water/shoreline)

    Parameters
    ----------
    features_dir : Path
        Directory of monthly 12-channel feature GeoTIFFs.
    labels_dir : Path
        Directory of matching binary mask GeoTIFFs.
    cfg : Config
        Pipeline configuration.
    tile_size : int
        Chip size in pixels (default from config: 512).
    stride : int
        Stride for chip extraction (default: tile_size // 2).
    augment : bool
        Apply random augmentations (flip, rotate, noise).
    means : np.ndarray, optional
        Per-channel means for z-score normalisation.
    stds : np.ndarray, optional
        Per-channel stds for z-score normalisation.
    split : str, optional
        'train', 'val', 'test', or None (all).
    """

    def __init__(
        self,
        features_dir: Path,
        labels_dir: Path,
        cfg: Config,
        tile_size: int = 512,
        stride: Optional[int] = None,
        augment: bool = False,
        means: Optional[np.ndarray] = None,
        stds: Optional[np.ndarray] = None,
        split: Optional[str] = None,
    ) -> None:
        self.features_dir = Path(features_dir)
        self.labels_dir = Path(labels_dir)
        self.cfg = cfg
        self.tile_size = tile_size
        self.stride = stride or tile_size // 2
        self.augment = augment
        self.means = means if means is not None else DEFAULT_MEANS
        self.stds = stds if stds is not None else DEFAULT_STDS
        self.split = split

        # Discover matched pairs
        self._pairs = self._find_pairs()
        if not self._pairs:
            raise FileNotFoundError(
                f"No matched feature/label pairs found in {features_dir} / {labels_dir}"
            )

        # Build chips from all pairs
        self._chips: List[Dict] = []  # {pair_idx, row, col, timestamp}
        self.pixel_indices: List[Tuple[int, int]] = []
        self.timestamps: List[date] = []

        self._build_chips()
        logger.info(
            "CoastalDataset — %d pairs, %d chips (tile=%d, stride=%d, augment=%s)",
            len(self._pairs),
            len(self._chips),
            tile_size,
            self.stride,
            augment,
        )

    # ------------------------------------------------------------------
    # Pair discovery
    # ------------------------------------------------------------------

    def _find_pairs(self) -> List[Dict]:
        """Find matching YYYYMM_features.tif ↔ YYYYMM_label.tif."""
        feat_files = sorted(self.features_dir.glob("*_features.tif"))
        pairs = []
        for feat_path in feat_files:
            stem = feat_path.stem.replace("_features", "")
            label_path = self.labels_dir / f"{stem}_label.tif"
            if label_path.exists():
                try:
                    ts = datetime.strptime(stem[:6], "%Y%m").date()
                except ValueError:
                    ts = date(2015, 1, 1)
                pairs.append({"feature": feat_path, "label": label_path, "stem": stem, "date": ts})
        return pairs

    # ------------------------------------------------------------------
    # Chip extraction
    # ------------------------------------------------------------------

    def _build_chips(self) -> None:
        """Enumerate all valid (pair, row_offset, col_offset) chips."""
        # Get raster dimensions from first pair
        with rasterio.open(self._pairs[0]["feature"]) as src:
            H, W = src.height, src.width

        for pi, pair in enumerate(self._pairs):
            ts = pair["date"]
            r = 0
            while r + self.tile_size <= H:
                c = 0
                while c + self.tile_size <= W:
                    self._chips.append({"pair_idx": pi, "row": r, "col": c})
                    self.pixel_indices.append((r + self.tile_size // 2, c + self.tile_size // 2))
                    self.timestamps.append(ts)
                    c += self.stride
                r += self.stride

    # ------------------------------------------------------------------
    # Normalisation statistics
    # ------------------------------------------------------------------

    def compute_statistics(self, n_samples: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate per-channel mean/std from random chips."""
        indices = np.random.choice(len(self), min(n_samples, len(self)), replace=False)
        stack = []
        for i in indices:
            img, _ = self._load_chip(i)
            stack.append(img)
        stack = np.stack(stack, axis=0)  # (N, C, H, W)
        means = stack.mean(axis=(0, 2, 3))
        stds = stack.std(axis=(0, 2, 3)) + 1e-8
        logger.info("Computed statistics — means: %s, stds: %s", means.round(3), stds.round(3))
        return means.astype(np.float32), stds.astype(np.float32)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_chip(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        chip = self._chips[idx]
        pair = self._pairs[chip["pair_idx"]]
        r, c = chip["row"], chip["col"]
        ts = self.tile_size

        window = rasterio.windows.Window(c, r, ts, ts)

        with rasterio.open(pair["feature"]) as src:
            image = src.read(window=window).astype(np.float32)  # (C, H, W)

        with rasterio.open(pair["label"]) as src:
            mask = src.read(1, window=window).astype(np.float32)   # (H, W)

        return image, mask

    def _normalise(self, image: np.ndarray) -> np.ndarray:
        means = self.means[:, None, None]
        stds = self.stds[:, None, None]
        return (image - means) / stds

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._chips)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, mask = self._load_chip(idx)

        # Replace NaN with 0
        np.nan_to_num(image, copy=False, nan=0.0)
        np.nan_to_num(mask, copy=False, nan=0.0)

        # Normalise
        image = self._normalise(image)

        # Augment
        if self.augment:
            image, mask = random_flip(image, mask)
            image, mask = random_rotate90(image, mask)
            image = gaussian_noise(image)

        # Clamp mask to binary
        mask = np.clip(mask, 0.0, 1.0)

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask).unsqueeze(0),  # (1, H, W)
        )

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def get_transform_crs(self, pair_idx: int = 0) -> Tuple:
        """Return (transform, crs) of a given pair for export."""
        with rasterio.open(self._pairs[pair_idx]["feature"]) as src:
            return src.transform, src.crs

    def save_statistics(self, output_path: Path) -> None:
        stats = {
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "channel_names": CHANNEL_NAMES,
        }
        with open(output_path, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info("Dataset statistics saved to %s", output_path)

    @classmethod
    def load_statistics(cls, stats_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        with open(stats_path) as f:
            stats = json.load(f)
        return np.array(stats["means"], dtype=np.float32), np.array(stats["stds"], dtype=np.float32)
