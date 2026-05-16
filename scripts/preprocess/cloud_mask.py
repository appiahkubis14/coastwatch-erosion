"""
preprocess/cloud_mask.py — Cloud masking for Sentinel-2 and Landsat
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Implements:
  - Sentinel-2: s2cloudless probabilistic cloud detector
  - Landsat Collection 2: QA_PIXEL bit-flag parsing (BQA)
  - Both: dilation of cloud masks to remove cloud edges/shadows
  - Output: binary mask GeoTIFFs (1 = valid, 0 = cloud/shadow)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio
from scipy.ndimage import binary_dilation

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Sentinel-2 cloud masking
# ---------------------------------------------------------------------------

class Sentinel2CloudMasker:
    """Generate cloud masks for Sentinel-2 L2A scenes using s2cloudless.

    Args:
        threshold: Cloud probability threshold (0–1). Pixels above this are
                   masked as cloud. Default 0.4.
        dilation_radius: Number of pixels to dilate the cloud mask.
    """

    def __init__(self, threshold: float = 0.4, dilation_radius: int = 5) -> None:
        self.threshold = threshold
        self.dilation_radius = dilation_radius
        self._detector = None

    # ------------------------------------------------------------------
    def _get_detector(self):
        """Lazy-load the s2cloudless detector."""
        if self._detector is None:
            try:
                from s2cloudless import S2PixelCloudDetector
                self._detector = S2PixelCloudDetector(
                    threshold=self.threshold,
                    average_over=4,
                    dilation_size=self.dilation_radius,
                    all_bands=False,
                )
                logger.info("s2cloudless detector initialised (threshold=%.2f)", self.threshold)
            except ImportError:
                logger.warning("s2cloudless not installed — using NDWI fallback masking")
                self._detector = "ndwi_fallback"
        return self._detector

    # ------------------------------------------------------------------
    def compute_mask(self, band_paths: Dict[str, Path]) -> np.ndarray:
        """Compute a cloud mask from Sentinel-2 band paths.

        Args:
            band_paths: Dict mapping band name → raster path. Required bands:
                        B1, B2, B4, B5, B8, B8A, B9, B10, B11, B12.
                        (Subset is accepted; missing bands are filled with zeros.)

        Returns:
            2-D boolean array (True = valid, False = cloud/shadow) with the
            same spatial dimensions as the input bands.
        """
        # s2cloudless requires bands in specific order
        S2CL_BANDS = ["B1", "B2", "B4", "B5", "B8", "B8A", "B9", "B10", "B11", "B12"]

        detector = self._get_detector()

        # Read common grid dimensions from first available band
        first_path = next(iter(band_paths.values()))
        with rasterio.open(first_path) as src:
            h, w = src.height, src.width

        # Build band stack (h, w, 10)
        stack = np.zeros((h, w, len(S2CL_BANDS)), dtype=np.float32)
        for i, band in enumerate(S2CL_BANDS):
            if band in band_paths:
                with rasterio.open(band_paths[band]) as src:
                    data = src.read(1).astype(np.float32)
                    if data.shape != (h, w):
                        from skimage.transform import resize
                        data = resize(data, (h, w), order=1, preserve_range=True)
                    stack[:, :, i] = data / 10000.0  # Scale to [0, 1]

        if detector == "ndwi_fallback":
            return self._ndwi_cloud_fallback(band_paths, h, w)

        # s2cloudless expects (n_samples, h, w, 10)
        cloud_prob = detector.get_cloud_probability_maps(stack[np.newaxis])[0]  # (h, w)
        cloud_mask = cloud_prob > self.threshold

        # Dilate
        if self.dilation_radius > 0:
            struct = np.ones((self.dilation_radius * 2 + 1,) * 2, dtype=bool)
            cloud_mask = binary_dilation(cloud_mask, structure=struct)

        valid_mask = ~cloud_mask
        cloud_fraction = float(cloud_mask.mean())
        logger.debug(
            "S2 cloud fraction: %.1f%% (threshold=%.2f)", cloud_fraction * 100, self.threshold
        )
        return valid_mask

    # ------------------------------------------------------------------
    def _ndwi_cloud_fallback(
        self, band_paths: Dict[str, Path], h: int, w: int
    ) -> np.ndarray:
        """Fallback cloud detection using simple brightness threshold.

        Args:
            band_paths: Band path dictionary.
            h: Raster height.
            w: Raster width.

        Returns:
            Boolean valid mask.
        """
        # Use B4 (Red) high reflectance as proxy for cloud
        if "B4" not in band_paths:
            logger.warning("B4 not available for fallback cloud masking; returning all valid")
            return np.ones((h, w), dtype=bool)

        with rasterio.open(band_paths["B4"]) as src:
            red = src.read(1).astype(np.float32) / 10000.0

        cloud_mask = red > 0.35  # Reflectance > 35% → likely cloud
        if self.dilation_radius > 0:
            struct = np.ones((self.dilation_radius * 2 + 1,) * 2, dtype=bool)
            cloud_mask = binary_dilation(cloud_mask, structure=struct)
        return ~cloud_mask

    # ------------------------------------------------------------------
    def save_mask(
        self, mask: np.ndarray, reference_path: Path, output_path: Path
    ) -> Path:
        """Save a cloud mask as a GeoTIFF.

        Args:
            mask: 2-D boolean array (True = valid).
            reference_path: GeoTIFF to copy spatial metadata from.
            output_path: Destination path.

        Returns:
            Output path.
        """
        ensure_dir(output_path.parent)
        with rasterio.open(reference_path) as ref:
            profile = ref.profile.copy()
        profile.update(count=1, dtype="uint8", compress="lzw", nodata=255)

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(mask.astype(np.uint8), 1)

        logger.debug("Cloud mask saved → %s", output_path.name)
        return output_path


# ---------------------------------------------------------------------------
# Landsat cloud masking
# ---------------------------------------------------------------------------

# QA_PIXEL band bit flags (Collection 2)
LANDSAT_QA_BITS = {
    "fill":          0,
    "dilated_cloud": 1,
    "cirrus":        2,
    "cloud":         3,
    "cloud_shadow":  4,
    "snow":          5,
    "clear":         6,
    "water":         7,
}


class LandsatCloudMasker:
    """Parse Landsat Collection 2 QA_PIXEL bit flags to create cloud masks.

    Args:
        dilation_radius: Pixels to dilate cloud/shadow mask.
    """

    def __init__(self, dilation_radius: int = 3) -> None:
        self.dilation_radius = dilation_radius

    # ------------------------------------------------------------------
    def compute_mask(self, scene_dir: Path) -> Optional[np.ndarray]:
        """Compute cloud mask from Landsat QA_PIXEL file.

        Args:
            scene_dir: Path to the extracted Landsat scene directory.

        Returns:
            Boolean valid mask (True = valid) or ``None`` if QA not found.
        """
        qa_files = list(scene_dir.glob("*QA_PIXEL.TIF")) + list(scene_dir.glob("*QA_PIXEL.tif"))
        if not qa_files:
            logger.warning("QA_PIXEL not found in %s", scene_dir.name)
            return None

        with rasterio.open(qa_files[0]) as src:
            qa = src.read(1).astype(np.uint16)

        # Extract bit flags
        is_cloud = self._get_bit(qa, LANDSAT_QA_BITS["cloud"])
        is_cloud_shadow = self._get_bit(qa, LANDSAT_QA_BITS["cloud_shadow"])
        is_cirrus = self._get_bit(qa, LANDSAT_QA_BITS["cirrus"])
        is_fill = self._get_bit(qa, LANDSAT_QA_BITS["fill"])

        invalid = is_cloud | is_cloud_shadow | is_cirrus | is_fill

        # Dilate
        if self.dilation_radius > 0:
            struct = np.ones((self.dilation_radius * 2 + 1,) * 2, dtype=bool)
            invalid = binary_dilation(invalid, structure=struct)

        valid = ~invalid
        cloud_pct = float((~valid).mean()) * 100
        logger.debug("Landsat cloud fraction: %.1f%%", cloud_pct)
        return valid

    # ------------------------------------------------------------------
    @staticmethod
    def _get_bit(arr: np.ndarray, bit: int) -> np.ndarray:
        """Extract a specific bit from a QA array.

        Args:
            arr: Uint16 QA pixel array.
            bit: Bit position.

        Returns:
            Boolean array (True = bit set).
        """
        return (arr >> bit & 1).astype(bool)

    # ------------------------------------------------------------------
    def save_mask(
        self, mask: np.ndarray, qa_path: Path, output_path: Path
    ) -> Path:
        """Save a Landsat cloud mask as GeoTIFF.

        Args:
            mask: Boolean valid mask.
            qa_path: QA_PIXEL GeoTIFF (used for spatial reference).
            output_path: Output path.

        Returns:
            Output path.
        """
        ensure_dir(output_path.parent)
        with rasterio.open(qa_path) as ref:
            profile = ref.profile.copy()
        profile.update(count=1, dtype="uint8", compress="lzw", nodata=255)

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(mask.astype(np.uint8), 1)

        logger.debug("Landsat cloud mask → %s", output_path.name)
        return output_path
