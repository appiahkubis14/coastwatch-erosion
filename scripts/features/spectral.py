"""
features/spectral.py — Spectral index computation
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Computes water and vegetation indices from Sentinel-2 / Landsat composite
rasters:

  NDWI   = (Green - NIR) / (Green + NIR)           [McFeeters 1996]
  MNDWI  = (Green - SWIR1) / (Green + SWIR1)       [Xu 2006]
  NDVI   = (NIR - Red) / (NIR + Red)
  SAVI   = ((NIR - Red) / (NIR + Red + L)) × (1 + L)  L=0.5

High NDWI/MNDWI values indicate water → used as primary shoreline signal.
Negative NDWI → land.

Output: GeoTIFF float32 at 10 m resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)

SAVI_L = 0.5  # Soil adjustment factor


# ---------------------------------------------------------------------------
# Low-level index functions
# ---------------------------------------------------------------------------

def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalised Difference Water Index (McFeeters 1996).

    Args:
        green: Green band reflectance (scaled 0–1 or 0–10000).
        nir: NIR band reflectance.

    Returns:
        NDWI array in range [-1, 1].
    """
    denom = green + nir
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = np.where(denom != 0, (green - nir) / denom, 0.0)
    return idx.astype(np.float32)


def mndwi(green: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    """Modified NDWI — better discriminates built-up vs water (Xu 2006).

    Args:
        green: Green band reflectance.
        swir1: SWIR-1 band reflectance.

    Returns:
        MNDWI array in range [-1, 1].
    """
    denom = green + swir1
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = np.where(denom != 0, (green - swir1) / denom, 0.0)
    return idx.astype(np.float32)


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalised Difference Vegetation Index.

    Args:
        red: Red band reflectance.
        nir: NIR band reflectance.

    Returns:
        NDVI array in range [-1, 1].
    """
    denom = nir + red
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = np.where(denom != 0, (nir - red) / denom, 0.0)
    return idx.astype(np.float32)


def savi(red: np.ndarray, nir: np.ndarray, L: float = SAVI_L) -> np.ndarray:
    """Soil-Adjusted Vegetation Index (Huete 1988).

    Args:
        red: Red band reflectance.
        nir: NIR band reflectance.
        L: Soil brightness correction factor (default 0.5).

    Returns:
        SAVI array.
    """
    denom = nir + red + L
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = np.where(denom != 0, ((nir - red) / denom) * (1 + L), 0.0)
    return idx.astype(np.float32)


# ---------------------------------------------------------------------------
# Band reader helper
# ---------------------------------------------------------------------------

def _read_band(path: Path, scale: float = 1.0) -> Tuple[np.ndarray, Any, Dict]:
    """Read a single-band GeoTIFF.

    Args:
        path: GeoTIFF path.
        scale: Divide pixel values by this (e.g. 10000 for Sentinel-2 DN).

    Returns:
        Tuple of (array float32, profile dict, nodata value).
    """
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32) / scale
        profile = src.profile.copy()
        nodata = src.nodata
    if nodata is not None:
        data = np.where(data == nodata / scale, np.nan, data)
    return data, profile, nodata


# ---------------------------------------------------------------------------
# SpectralIndexBuilder
# ---------------------------------------------------------------------------

class SpectralIndexBuilder:
    """Compute and save spectral indices from monthly composite band GeoTIFFs.

    Args:
        output_dir: Directory for output index GeoTIFFs.
        scale: DN scaling factor (10000 for Sentinel-2, 1 for pre-scaled data).
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        scale: float = 10000.0,
    ) -> None:
        self.output_dir = Path(output_dir or "data/features/spectral")
        self.scale = scale
        ensure_dir(self.output_dir)

    # ------------------------------------------------------------------
    def compute_from_paths(
        self,
        band_paths: Dict[str, Path],
        date_tag: str,
        sensor: str = "s2",
    ) -> Dict[str, Path]:
        """Compute all spectral indices for one composite date.

        Args:
            band_paths: Mapping from band name → GeoTIFF path.
                        Required: ``"B3"`` (green), ``"B4"`` (red),
                        ``"B8"`` (NIR), ``"B11"`` (SWIR-1).
            date_tag: Date string appended to filenames (e.g. ``"202004"``).
            sensor: Sensor prefix for filenames.

        Returns:
            Mapping from index name → output path.
        """
        outputs: Dict[str, Path] = {}

        # Map Sentinel-2 band names (works for Landsat with remapping)
        band_map = {
            "green": band_paths.get("B3"),
            "red":   band_paths.get("B4"),
            "nir":   band_paths.get("B8") or band_paths.get("B8A"),
            "swir1": band_paths.get("B11") or band_paths.get("B6"),  # Landsat SWIR-1 is B6
        }

        # Read bands
        arrays: Dict[str, np.ndarray] = {}
        reference_profile = None
        for name, path in band_map.items():
            if path is None or not Path(path).exists():
                logger.warning("Band %s not found for %s/%s", name, sensor, date_tag)
                continue
            arr, profile, _ = _read_band(Path(path), scale=self.scale)
            arrays[name] = arr
            if reference_profile is None:
                reference_profile = profile

        if reference_profile is None:
            logger.error("No valid bands for %s %s", sensor, date_tag)
            return {}

        reference_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")

        # Compute indices
        index_fns = {
            "NDWI":  lambda: ndwi(arrays["green"], arrays["nir"])
                     if "green" in arrays and "nir" in arrays else None,
            "MNDWI": lambda: mndwi(arrays["green"], arrays["swir1"])
                     if "green" in arrays and "swir1" in arrays else None,
            "NDVI":  lambda: ndvi(arrays["red"], arrays["nir"])
                     if "red" in arrays and "nir" in arrays else None,
            "SAVI":  lambda: savi(arrays["red"], arrays["nir"])
                     if "red" in arrays and "nir" in arrays else None,
        }

        for idx_name, fn in index_fns.items():
            out_path = self.output_dir / f"{sensor}_{idx_name}_{date_tag}.tif"
            if out_path.exists():
                outputs[idx_name] = out_path
                continue

            idx_arr = fn()
            if idx_arr is None:
                logger.warning("Cannot compute %s for %s/%s — missing bands", idx_name, sensor, date_tag)
                continue

            # Replace NaN with nodata
            idx_arr = np.where(np.isnan(idx_arr), -9999.0, idx_arr)

            with rasterio.open(out_path, "w", **reference_profile) as dst:
                dst.write(idx_arr, 1)

            logger.debug("Spectral index %s/%s → %s", sensor, idx_name, out_path.name)
            outputs[idx_name] = out_path

        return outputs

    # ------------------------------------------------------------------
    def process_time_series(
        self,
        monthly_composites: Dict[str, Dict[str, Path]],
        sensor: str = "s2",
    ) -> Dict[str, Dict[str, Path]]:
        """Process a full time series of monthly composites.

        Args:
            monthly_composites: ``{date_tag: {band_name: path}}``.
            sensor: Sensor name.

        Returns:
            ``{date_tag: {index_name: path}}``.
        """
        results: Dict[str, Dict[str, Path]] = {}
        for date_tag, band_paths in sorted(monthly_composites.items()):
            results[date_tag] = self.compute_from_paths(band_paths, date_tag, sensor)
        logger.info(
            "Spectral indices computed for %d monthly composites [%s]",
            len(results), sensor,
        )
        return results
