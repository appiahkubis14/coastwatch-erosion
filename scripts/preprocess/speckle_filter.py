"""
preprocess/speckle_filter.py — SAR speckle filtering for Sentinel-1
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Implements the Refined Lee speckle filter, which suppresses multiplicative
speckle noise in SAR intensity images while preserving edge features (critical
for accurate shoreline detection).

References:
  Lee, J.S. et al. (1999). Improved sigma filter for speckle filtering of SAR
  imagery. IEEE TGRS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import rasterio
from scipy.ndimage import uniform_filter, variance as ndimage_variance

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Refined Lee filter (pure NumPy implementation)
# ---------------------------------------------------------------------------

def refined_lee_filter(
    img: np.ndarray,
    window_size: int = 5,
    cu: float = 0.523,
) -> np.ndarray:
    """Apply the Refined Lee speckle filter to a SAR intensity image.

    The filter suppresses speckle while preserving edges by adaptively
    computing local statistics and applying a Wiener-type filter.

    Args:
        img: 2-D float array of SAR intensity (linear scale, not dB).
        window_size: Sliding window size (must be odd). Typical: 5 or 7.
        cu: Coefficient of variation for fully developed speckle.
            Theoretical value for 1-look: 0.523.

    Returns:
        Filtered 2-D float array.
    """
    if img.ndim != 2:
        raise ValueError(f"Expected 2-D input, got shape {img.shape}")
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")

    # Replace zeros / negatives to avoid log instability
    img = np.where(img <= 0, 1e-10, img.astype(np.float64))

    # Local mean and variance
    mean_local = uniform_filter(img, window_size)
    sq_local = uniform_filter(img ** 2, window_size)
    var_local = sq_local - mean_local ** 2

    # Avoid division by zero
    mean_sq = mean_local ** 2
    mean_sq = np.where(mean_sq < 1e-10, 1e-10, mean_sq)

    # Local coefficient of variation
    ci = np.sqrt(np.maximum(var_local, 0)) / mean_local

    # Weighting factor W
    cu2 = cu ** 2
    ci2 = ci ** 2
    cmax2 = (np.sqrt(2) * cu) ** 2  # Edge threshold

    W = np.where(
        ci <= cu,
        1.0,  # Homogeneous region → replace with mean
        np.where(
            ci >= np.sqrt(cmax2),
            img,  # Edge → preserve original
            1 - (cu2 / ci2),  # Textured region → filter
        ),
    )
    # Clamp W
    W = np.clip(W, 0.0, 1.0)

    filtered = mean_local + W * (img - mean_local)
    return filtered.astype(np.float32)


# ---------------------------------------------------------------------------
# Box-car (mean) filter — fast fallback
# ---------------------------------------------------------------------------

def boxcar_filter(img: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Simple mean filter for SAR speckle suppression (fast fallback).

    Args:
        img: 2-D float SAR intensity array.
        window_size: Window size.

    Returns:
        Filtered array.
    """
    return uniform_filter(img.astype(np.float64), window_size).astype(np.float32)


# ---------------------------------------------------------------------------
# Batch speckle filter
# ---------------------------------------------------------------------------

class SpeckleFilter:
    """Apply speckle filtering to Sentinel-1 GRD rasters.

    Args:
        method: One of ``"refined_lee"`` or ``"boxcar"``.
        window_size: Filter window size (odd integer).
        output_dir: Directory for filtered outputs.
    """

    METHODS = {"refined_lee": refined_lee_filter, "boxcar": boxcar_filter}

    def __init__(
        self,
        method: str = "refined_lee",
        window_size: int = 5,
        output_dir: Optional[Path] = None,
    ) -> None:
        if method not in self.METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose from {list(self.METHODS)}")
        self.method = method
        self.window_size = window_size
        self.output_dir = Path(output_dir or "data/processed/sentinel1_filtered")
        ensure_dir(self.output_dir)
        self._filter_fn = self.METHODS[method]

    # ------------------------------------------------------------------
    def filter_raster(self, src_path: Path, dst_path: Optional[Path] = None) -> Path:
        """Apply speckle filter to a single-band SAR GeoTIFF.

        The filter is applied in linear scale (not dB). If the input is in
        dB, it is converted to linear, filtered, then converted back to dB.

        Args:
            src_path: Input SAR GeoTIFF.
            dst_path: Output path. Defaults to output_dir / src filename.

        Returns:
            Path to filtered GeoTIFF.
        """
        if dst_path is None:
            dst_path = self.output_dir / src_path.name

        if dst_path.exists():
            logger.debug("Speckle-filtered already exists: %s", dst_path.name)
            return dst_path

        with rasterio.open(src_path) as src:
            profile = src.profile.copy()
            data = src.read(1).astype(np.float32)
            nodata = src.nodata

        # Detect dB vs linear scale (dB typically in range -30 to 0)
        in_db = data.min() < -5.0
        if in_db:
            linear = 10 ** (data / 10.0)  # dB → linear
        else:
            linear = data.copy()

        # Mask nodata
        if nodata is not None:
            valid = data != nodata
            linear = np.where(valid, linear, 0.0)

        # Apply filter
        filtered_linear = self._filter_fn(linear, self.window_size)

        if in_db:
            filtered = 10.0 * np.log10(np.maximum(filtered_linear, 1e-10))
        else:
            filtered = filtered_linear

        # Restore nodata
        if nodata is not None:
            filtered = np.where(valid, filtered, nodata)

        profile.update(dtype="float32", compress="lzw")
        dst_path = Path(dst_path)
        ensure_dir(dst_path.parent)
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(filtered, 1)

        logger.debug("Speckle filtered (%s) → %s", self.method, dst_path.name)
        return dst_path

    # ------------------------------------------------------------------
    def filter_batch(self, src_paths: List[Path]) -> List[Path]:
        """Filter a list of SAR rasters.

        Args:
            src_paths: Input GeoTIFF paths.

        Returns:
            List of filtered output paths.
        """
        outputs: List[Path] = []
        for path in src_paths:
            try:
                out = self.filter_raster(path)
                outputs.append(out)
            except Exception as exc:
                logger.error("Speckle filter failed for %s: %s", path.name, exc)
        logger.info("Speckle filtering complete: %d files processed", len(outputs))
        return outputs


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def apply_refined_lee(src_path: Union[str, Path], window: int = 5) -> np.ndarray:
    """Read a SAR GeoTIFF, apply Refined Lee filter, return filtered array.

    Args:
        src_path: Input SAR raster.
        window: Filter window size.

    Returns:
        Filtered 2-D float32 array.
    """
    with rasterio.open(src_path) as src:
        data = src.read(1).astype(np.float32)
    return refined_lee_filter(data, window_size=window)
