"""
features/morphometric.py — Morphometric features from NASADEM
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Derives slope and aspect from the coregistered NASADEM elevation model.
These are static features (no temporal dimension) included in the 12-channel
feature stack as structural prior information.

Slope (degrees): High values indicate cliffs / steep beach faces.
Aspect (degrees): Orientation of the coastal slope — affects wave exposure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rasterio

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


def _gradient_magnitude_direction(
    arr: np.ndarray, cell_size: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute slope (degrees) and aspect (degrees) from a DEM array.

    Uses the Horn (1981) 3×3 gradient estimator for compatibility with
    standard GIS tools.

    Args:
        arr: 2-D elevation array (metres).
        cell_size: Pixel size in metres.

    Returns:
        Tuple of (slope_degrees, aspect_degrees).
    """
    # Horn's method: weighted central differences
    dz_dx = (
        (arr[:-2, 2:] + 2 * arr[1:-1, 2:] + arr[2:, 2:]) -
        (arr[:-2, :-2] + 2 * arr[1:-1, :-2] + arr[2:, :-2])
    ) / (8 * cell_size)

    dz_dy = (
        (arr[2:, :-2] + 2 * arr[2:, 1:-1] + arr[2:, 2:]) -
        (arr[:-2, :-2] + 2 * arr[:-2, 1:-1] + arr[:-2, 2:])
    ) / (8 * cell_size)

    slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    slope_deg = np.degrees(slope_rad)

    aspect_rad = np.arctan2(-dz_dx, dz_dy)
    aspect_deg = np.degrees(aspect_rad)
    aspect_deg = np.where(aspect_deg < 0, aspect_deg + 360, aspect_deg)

    return slope_deg.astype(np.float32), aspect_deg.astype(np.float32)


class MorphometricFeatureBuilder:
    """Derive slope and aspect from NASADEM.

    Args:
        output_dir: Directory for output rasters.
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = Path(output_dir or "data/features/morphometric")
        ensure_dir(self.output_dir)

    # ------------------------------------------------------------------
    def build(self, dem_path: Path) -> Dict[str, Path]:
        """Compute slope and aspect from a DEM GeoTIFF.

        Args:
            dem_path: Path to coregistered NASADEM GeoTIFF.

        Returns:
            Mapping from feature name → output path.
        """
        slope_path = self.output_dir / "slope.tif"
        aspect_path = self.output_dir / "aspect.tif"

        if slope_path.exists() and aspect_path.exists():
            logger.debug("Morphometric features already exist")
            return {"slope": slope_path, "aspect": aspect_path}

        with rasterio.open(dem_path) as src:
            elevation = src.read(1).astype(np.float32)
            nodata = src.nodata
            cell_size = abs(src.transform.a)  # pixel width in map units (metres for UTM)
            profile = src.profile.copy()

        # Replace nodata with interpolated values
        if nodata is not None:
            invalid = elevation == nodata
            if invalid.any():
                from scipy.ndimage import distance_transform_edt
                indices = distance_transform_edt(invalid, return_indices=True)[1]
                elevation = elevation[tuple(indices)]

        slope, aspect = _gradient_magnitude_direction(elevation, cell_size)

        # Pad back to original size (Horn method loses 1 pixel on each edge)
        h, w = elevation.shape
        slope_full = np.pad(slope, ((1, 1), (1, 1)), mode="edge")
        aspect_full = np.pad(aspect, ((1, 1), (1, 1)), mode="edge")

        out_profile = profile.copy()
        out_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")

        for arr, path in [(slope_full, slope_path), (aspect_full, aspect_path)]:
            with rasterio.open(path, "w", **out_profile) as dst:
                dst.write(arr, 1)
            logger.info("Morphometric feature saved → %s", path.name)

        return {"slope": slope_path, "aspect": aspect_path}
