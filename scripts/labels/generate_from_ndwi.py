"""
Label Generation from NDWI Thresholding.

Generates binary water/land training masks from NDWI/MNDWI spectral indices
using Otsu's method for automatic threshold selection, with optional morphological
post-processing to clean the shoreline boundary.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.features import sieve
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes
from skimage.filters import threshold_otsu, threshold_multiotsu

from scripts.utils import Config, get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Threshold Selection
# ---------------------------------------------------------------------------

def otsu_threshold(ndwi: np.ndarray, nodata_mask: Optional[np.ndarray] = None) -> float:
    """Compute Otsu threshold on valid NDWI pixels.

    Parameters
    ----------
    ndwi : np.ndarray
        2-D array of NDWI values (float32).
    nodata_mask : np.ndarray, optional
        Boolean mask of invalid pixels to exclude.

    Returns
    -------
    float
        Optimal binary threshold.
    """
    valid = ndwi[~np.isnan(ndwi)]
    if nodata_mask is not None:
        valid = ndwi[~nodata_mask & ~np.isnan(ndwi)]
    if valid.size < 100:
        logger.warning("Too few valid pixels for Otsu — using threshold 0.0")
        return 0.0
    thresh = float(threshold_otsu(valid))
    logger.debug("Otsu threshold: %.4f", thresh)
    return thresh


def multi_otsu_threshold(
    ndwi: np.ndarray,
    nodata_mask: Optional[np.ndarray] = None,
    n_classes: int = 3,
) -> Tuple[float, float]:
    """Multi-Otsu for 3-class (land / transition / water) segmentation.

    Returns (lower_threshold, upper_threshold) — pixels above upper_threshold
    are confidently water; below lower_threshold are confidently land.
    """
    valid = ndwi[~np.isnan(ndwi)]
    if nodata_mask is not None:
        valid = ndwi[~nodata_mask & ~np.isnan(ndwi)]
    if valid.size < 100:
        return -0.1, 0.1
    thresholds = threshold_multiotsu(valid, classes=n_classes)
    return float(thresholds[0]), float(thresholds[-1])


# ---------------------------------------------------------------------------
# Mask Refinement
# ---------------------------------------------------------------------------

def refine_water_mask(
    water_mask: np.ndarray,
    min_area_px: int = 50,
    dilation_px: int = 2,
    fill_holes: bool = True,
) -> np.ndarray:
    """Remove small islands, dilate slightly, and fill holes.

    Parameters
    ----------
    water_mask : np.ndarray
        Binary mask (1 = water, 0 = land), dtype uint8 or bool.
    min_area_px : int
        Minimum contiguous water region to keep (sieve filter).
    dilation_px : int
        Morphological dilation radius in pixels.
    fill_holes : bool
        Fill enclosed land areas within water bodies.

    Returns
    -------
    np.ndarray
        Refined binary mask (uint8).
    """
    mask = water_mask.astype(np.uint8)

    # Sieve small isolated regions
    if min_area_px > 0:
        sieved = sieve(mask, size=min_area_px, connectivity=8)
        mask = np.asarray(sieved, dtype=np.uint8)

    # Fill enclosed holes
    if fill_holes:
        mask = binary_fill_holes(mask).astype(np.uint8)

    # Morphological dilation to include transition zone
    if dilation_px > 0:
        struct = np.ones((2 * dilation_px + 1, 2 * dilation_px + 1), dtype=bool)
        mask = binary_dilation(mask.astype(bool), structure=struct).astype(np.uint8)

    return mask


# ---------------------------------------------------------------------------
# Label Generator
# ---------------------------------------------------------------------------

class NDWILabelGenerator:
    """Generate binary water/land labels from NDWI/MNDWI composites.

    The generator reads monthly feature stacks, extracts the NDWI and MNDWI
    bands (channels 0 and 1 respectively), computes an automatic threshold,
    and writes a binary uint8 label GeoTIFF.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration.
    features_dir : Path
        Directory of monthly *_features.tif files (12-channel).
    labels_dir : Path
        Output directory for *_label.tif files.
    use_mndwi : bool
        If True, use MNDWI (channel 1) instead of NDWI (channel 0).
    use_multi_otsu : bool
        Use multi-Otsu for 3-class classification (confident water only).
    fixed_threshold : float, optional
        Override Otsu with a fixed threshold.
    """

    # Channel positions in the 12-band feature stack
    NDWI_BAND = 1   # 1-based (rasterio convention)
    MNDWI_BAND = 2

    def __init__(
        self,
        cfg: Config,
        features_dir: Path,
        labels_dir: Path,
        use_mndwi: bool = True,
        use_multi_otsu: bool = False,
        fixed_threshold: Optional[float] = None,
    ) -> None:
        self.cfg = cfg
        self.features_dir = Path(features_dir)
        self.labels_dir = Path(labels_dir)
        ensure_dir(self.labels_dir)

        self.use_mndwi = use_mndwi
        self.use_multi_otsu = use_multi_otsu
        self.fixed_threshold = fixed_threshold

        self.index_band = self.MNDWI_BAND if use_mndwi else self.NDWI_BAND
        self.index_name = "MNDWI" if use_mndwi else "NDWI"

        logger.info(
            "NDWILabelGenerator — index=%s, multi_otsu=%s, fixed_thresh=%s",
            self.index_name,
            use_multi_otsu,
            fixed_threshold,
        )

    def _load_index(self, feature_path: Path) -> Tuple[np.ndarray, rasterio.profiles.Profile, np.ndarray]:
        """Load the water index band and nodata mask."""
        with rasterio.open(feature_path) as src:
            index = src.read(self.index_band).astype(np.float32)
            profile = src.profile.copy()
            if src.nodata is not None:
                nodata_mask = index == src.nodata
            else:
                nodata_mask = np.isnan(index)
        index[nodata_mask] = np.nan
        return index, profile, nodata_mask

    def _threshold(self, index: np.ndarray, nodata_mask: np.ndarray) -> np.ndarray:
        """Apply threshold and return binary water mask."""
        if self.fixed_threshold is not None:
            thresh = self.fixed_threshold
            water = (index >= thresh).astype(np.uint8)
            logger.debug("Fixed threshold %.4f → water pixels: %d", thresh, water.sum())
        elif self.use_multi_otsu:
            lo, hi = multi_otsu_threshold(index, nodata_mask)
            water = (index >= hi).astype(np.uint8)
            logger.debug("Multi-Otsu [%.4f, %.4f] → confident water: %d px", lo, hi, water.sum())
        else:
            thresh = otsu_threshold(index, nodata_mask)
            water = (index >= thresh).astype(np.uint8)
            logger.debug("Otsu %.4f → water pixels: %d", thresh, water.sum())

        # Clear nodata pixels
        water[nodata_mask] = 255  # nodata label
        return water

    def generate_one(
        self,
        feature_path: Path,
        min_area_px: int = 50,
        dilation_px: int = 2,
    ) -> Path:
        """Generate label for a single feature stack.

        Returns
        -------
        Path
            Path to the written label GeoTIFF.
        """
        stem = feature_path.stem.replace("_features", "")
        label_path = self.labels_dir / f"{stem}_label.tif"

        if label_path.exists():
            logger.debug("Label already exists, skipping: %s", label_path)
            return label_path

        index, profile, nodata_mask = self._load_index(feature_path)
        water = self._threshold(index, nodata_mask)

        # Refine (skip nodata pixels)
        valid_water = (water == 1).astype(np.uint8)
        valid_water = refine_water_mask(valid_water, min_area_px=min_area_px, dilation_px=dilation_px)
        water[nodata_mask] = 255
        water[~nodata_mask] = valid_water[~nodata_mask]

        # Write label
        profile.update(
            count=1,
            dtype="uint8",
            nodata=255,
            compress="lzw",
        )
        with rasterio.open(label_path, "w", **profile) as dst:
            dst.write(water[np.newaxis, :, :])

        logger.info("Label written → %s", label_path)
        return label_path

    def generate_all(
        self,
        min_area_px: int = 50,
        dilation_px: int = 2,
    ) -> List[Path]:
        """Generate labels for all feature stacks in features_dir.

        Returns
        -------
        List[Path]
            Paths to all generated label GeoTIFFs.
        """
        feature_files = sorted(self.features_dir.glob("*_features.tif"))
        if not feature_files:
            raise FileNotFoundError(f"No *_features.tif found in {self.features_dir}")

        logger.info("Generating labels for %d feature stacks", len(feature_files))
        label_paths = []
        for i, fp in enumerate(feature_files):
            logger.info("[%d/%d] %s", i + 1, len(feature_files), fp.name)
            lp = self.generate_one(fp, min_area_px=min_area_px, dilation_px=dilation_px)
            label_paths.append(lp)

        logger.info("Label generation complete — %d labels written to %s", len(label_paths), self.labels_dir)
        return label_paths

    def compute_class_weights(self) -> Tuple[float, float]:
        """Estimate inverse-frequency class weights from all labels.

        Returns
        -------
        (weight_land, weight_water) : Tuple[float, float]
        """
        total_land = 0
        total_water = 0
        for lp in self.labels_dir.glob("*_label.tif"):
            with rasterio.open(lp) as src:
                mask = src.read(1)
                valid = mask < 255
                total_water += int((mask[valid] == 1).sum())
                total_land += int((mask[valid] == 0).sum())

        if total_water == 0 or total_land == 0:
            return 1.0, 1.0

        total = total_water + total_land
        w_land = total / (2 * total_land)
        w_water = total / (2 * total_water)
        logger.info(
            "Class weights — land: %.3f, water: %.3f (land px=%d, water px=%d)",
            w_land, w_water, total_land, total_water,
        )
        return float(w_land), float(w_water)
