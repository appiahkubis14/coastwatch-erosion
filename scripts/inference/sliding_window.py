"""
Sliding-Window Inference for Coastal Erosion Digital Twin.

Divides a large multi-channel GeoTIFF into overlapping tiles, runs the
Swin-UNETR model on each tile, and aggregates predictions using Hanning
window blending to eliminate tile boundary artefacts.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import rasterio
import torch
import torch.nn as nn
from rasterio.windows import Window

from scripts.utils import Config, get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Blending windows
# ---------------------------------------------------------------------------

def hanning_window_2d(size: int) -> np.ndarray:
    """2-D Hanning (Hann) window for overlap-add blending."""
    h1d = np.hanning(size).astype(np.float32)
    return np.outer(h1d, h1d)


def gaussian_window_2d(size: int, sigma: float = 0.25) -> np.ndarray:
    """2-D Gaussian window."""
    ax = np.linspace(-1, 1, size, dtype=np.float32)
    g = np.exp(-0.5 * (ax / sigma) ** 2)
    g /= g.max()
    return np.outer(g, g)


def uniform_window_2d(size: int) -> np.ndarray:
    return np.ones((size, size), dtype=np.float32)


# ---------------------------------------------------------------------------
# Sliding-window predictor
# ---------------------------------------------------------------------------

class SlidingWindowPredictor:
    """Run pixel-wise inference over a full-scene feature GeoTIFF.

    Parameters
    ----------
    model : nn.Module
        Trained Swin-UNETR (or any model with forward(x) → logits).
    cfg : Config
        Pipeline configuration (reads inference.tile_size, inference.stride,
        inference.threshold, inference.blend_method).
    device : torch.device
    means : np.ndarray, shape (C,)
        Per-channel normalisation means.
    stds : np.ndarray, shape (C,)
        Per-channel normalisation stds.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: Config,
        device: torch.device,
        means: np.ndarray,
        stds: np.ndarray,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.cfg = cfg
        self.device = device
        self.means = means
        self.stds = stds

        self.tile_size: int = int(getattr(cfg.inference, "tile_size", 512))
        self.stride: int = int(getattr(cfg.inference, "stride", 256))
        self.threshold: float = float(getattr(cfg.inference, "threshold", 0.5))
        blend_method: str = str(getattr(cfg.inference, "blend_method", "hanning"))

        blend_fns = {
            "hanning": hanning_window_2d,
            "gaussian": gaussian_window_2d,
            "uniform": uniform_window_2d,
        }
        self._blend_fn = blend_fns.get(blend_method, hanning_window_2d)
        self._blend_window = self._blend_fn(self.tile_size)  # (T, T)

        logger.info(
            "SlidingWindowPredictor — tile=%d, stride=%d, blend=%s, threshold=%.2f",
            self.tile_size,
            self.stride,
            blend_method,
            self.threshold,
        )

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def _normalise(self, tile: np.ndarray) -> np.ndarray:
        """Z-score normalise (C, H, W)."""
        means = self.means[:, None, None]
        stds = self.stds[:, None, None]
        return (tile - means) / stds

    # ------------------------------------------------------------------
    # Padding helpers
    # ------------------------------------------------------------------

    def _pad_image(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Pad image so dimensions are divisible by stride."""
        C, H, W = image.shape
        pad_h = (self.stride - H % self.stride) % self.stride
        pad_w = (self.stride - W % self.stride) % self.stride
        padded = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        return padded, (0, pad_h, 0, pad_w)

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_array(self, image: np.ndarray) -> np.ndarray:
        """Predict shoreline probability for a (C, H, W) NumPy array.

        Parameters
        ----------
        image : np.ndarray
            Float32 feature stack (C, H, W). Raw values (not normalised).

        Returns
        -------
        np.ndarray
            Float32 probability map (H, W) in [0, 1].
        """
        C, H, W = image.shape
        padded, (_, pad_h, _, pad_w) = self._pad_image(image)
        _, pH, pW = padded.shape

        prob_map = np.zeros((pH, pW), dtype=np.float32)
        weight_map = np.zeros((pH, pW), dtype=np.float32)
        blend_w = self._blend_window

        # Iterate over tiles
        for r in range(0, pH - self.tile_size + 1, self.stride):
            for c in range(0, pW - self.tile_size + 1, self.stride):
                tile = padded[:, r: r + self.tile_size, c: c + self.tile_size]

                # Normalise
                tile_norm = self._normalise(tile.copy())
                np.nan_to_num(tile_norm, copy=False, nan=0.0)

                # Inference
                x = torch.from_numpy(tile_norm[np.newaxis]).to(self.device)
                logits = self.model(x)           # (1, 1, T, T) or (1, T, T)
                if logits.dim() == 4:
                    logits = logits[:, 0]
                prob = torch.sigmoid(logits[0]).cpu().numpy()  # (T, T)

                prob_map[r: r + self.tile_size, c: c + self.tile_size] += prob * blend_w
                weight_map[r: r + self.tile_size, c: c + self.tile_size] += blend_w

        # Normalise by accumulated weights
        weight_map = np.where(weight_map > 0, weight_map, 1.0)
        prob_map /= weight_map

        # Crop padding
        prob_map = prob_map[:H, :W]
        return prob_map

    def predict_file(
        self,
        feature_path: Path,
        output_path: Path,
        write_binary: bool = True,
    ) -> Tuple[Path, Optional[Path]]:
        """Run inference on a full-scene feature GeoTIFF.

        Parameters
        ----------
        feature_path : Path
            12-band float32 feature stack GeoTIFF.
        output_path : Path
            Output path for the float32 probability map GeoTIFF.
        write_binary : bool
            Also write a uint8 binary map (0/1) beside the probability map.

        Returns
        -------
        (prob_path, binary_path) : Tuple[Path, Optional[Path]]
        """
        with rasterio.open(feature_path) as src:
            image = src.read().astype(np.float32)  # (C, H, W)
            profile = src.profile.copy()

        logger.info("Predicting %s (%d×%d, %d bands)", feature_path.name, image.shape[1], image.shape[2], image.shape[0])
        prob = self.predict_array(image)

        # Write probability map
        prob_profile = profile.copy()
        prob_profile.update(count=1, dtype="float32", compress="deflate", nodata=None)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **prob_profile) as dst:
            dst.write(prob[np.newaxis, :, :])
        logger.info("Probability map → %s", output_path)

        binary_path = None
        if write_binary:
            binary = (prob >= self.threshold).astype(np.uint8)
            binary_path = output_path.with_name(output_path.stem + "_binary.tif")
            bin_profile = profile.copy()
            bin_profile.update(count=1, dtype="uint8", compress="lzw", nodata=255)
            with rasterio.open(binary_path, "w", **bin_profile) as dst:
                dst.write(binary[np.newaxis, :, :])
            logger.info("Binary mask → %s", binary_path)

        return output_path, binary_path

    def predict_directory(
        self,
        features_dir: Path,
        output_dir: Path,
        resume: bool = True,
    ) -> list:
        """Predict all feature stacks in a directory.

        Parameters
        ----------
        features_dir : Path
        output_dir : Path
        resume : bool
            Skip scenes with existing probability maps.

        Returns
        -------
        List[Tuple[Path, Optional[Path]]]
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        feat_files = sorted(features_dir.glob("*_features.tif"))
        results = []

        for i, fp in enumerate(feat_files):
            stem = fp.stem.replace("_features", "")
            out_path = output_dir / f"{stem}_prob.tif"

            if resume and out_path.exists():
                logger.info("[%d/%d] Skipping (exists): %s", i + 1, len(feat_files), stem)
                results.append((out_path, out_path.with_name(f"{stem}_prob_binary.tif")))
                continue

            logger.info("[%d/%d] %s", i + 1, len(feat_files), stem)
            result = self.predict_file(fp, out_path)
            results.append(result)

        logger.info("Inference complete — %d scenes processed", len(results))
        return results
