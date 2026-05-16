"""
preprocess/temporal_composite.py — Monthly median compositing
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Groups coregistered, cloud-masked rasters by calendar month and computes
pixel-wise median composites. Monthly compositing:
  - Reduces cloud contamination residuals
  - Suppresses SAR speckle (through temporal averaging)
  - Provides consistent time-step for the feature stack and LSTM forecaster

Supports Sentinel-1, Sentinel-2, Landsat, and CHIRPS.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helper: extract YYYYMM from a filename
# ---------------------------------------------------------------------------

def _extract_yearmonth(path: Path) -> Optional[str]:
    """Try to parse a YYYYMM string from a filename.

    Looks for patterns like ``20200401`` or ``202004``.

    Args:
        path: Raster file path.

    Returns:
        ``"YYYYMM"`` string or ``None`` if not parseable.
    """
    stem = path.stem
    # Look for 8-digit date first (YYYYMMDD)
    m = re.search(r"(20\d{2})(0[1-9]|1[0-2])\d{2}", stem)
    if m:
        return m.group(1) + m.group(2)
    # 6-digit (YYYYMM)
    m = re.search(r"(20\d{2})(0[1-9]|1[0-2])", stem)
    if m:
        return m.group(1) + m.group(2)
    return None


# ---------------------------------------------------------------------------
# Core compositor
# ---------------------------------------------------------------------------

class TemporalCompositor:
    """Compute monthly median composites from multi-temporal rasters.

    Args:
        output_dir: Root output directory for composites.
        method: Aggregation method — ``"median"`` or ``"mean"``.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        method: str = "median",
    ) -> None:
        self.output_dir = Path(output_dir or "data/processed/composites")
        self.method = method
        ensure_dir(self.output_dir)

    # ------------------------------------------------------------------
    def _group_by_month(
        self, paths: List[Path], sensor: str
    ) -> Dict[str, List[Path]]:
        """Group raster paths by YYYYMM.

        Args:
            paths: Input raster paths.
            sensor: Sensor name for logging.

        Returns:
            Mapping from ``"YYYYMM"`` to list of paths.
        """
        groups: Dict[str, List[Path]] = defaultdict(list)
        n_skipped = 0
        for p in paths:
            ym = _extract_yearmonth(p)
            if ym:
                groups[ym].append(p)
            else:
                n_skipped += 1
                logger.debug("Cannot parse date from: %s", p.name)
        logger.info(
            "[%s] Grouped %d files into %d months (%d skipped)",
            sensor, len(paths), len(groups), n_skipped,
        )
        return groups

    # ------------------------------------------------------------------
    @timer
    def composite_band(
        self,
        paths: List[Path],
        sensor: str,
        band: str,
        valid_mask_paths: Optional[List[Path]] = None,
    ) -> List[Path]:
        """Compute monthly composites for a single spectral band.

        Args:
            paths: Input raster paths (all same band, different dates).
            sensor: Sensor identifier (used in output filename).
            band: Band name (e.g. ``"B2"`` or ``"VV"``).
            valid_mask_paths: Optional cloud/quality mask paths (same order
                              as ``paths``). ``1`` = valid, ``0`` = masked.

        Returns:
            List of monthly composite GeoTIFF paths.
        """
        groups = self._group_by_month(paths, sensor)
        composites: List[Path] = []

        for ym, month_paths in sorted(groups.items()):
            out_dir = self.output_dir / sensor / band
            ensure_dir(out_dir)
            out_path = out_dir / f"{sensor}_{band}_{ym}.tif"

            if out_path.exists():
                composites.append(out_path)
                logger.debug("Composite exists: %s", out_path.name)
                continue

            # Read all scenes for this month
            arrays: List[np.ndarray] = []
            reference_profile = None

            for i, p in enumerate(month_paths):
                try:
                    with rasterio.open(p) as src:
                        arr = src.read(1).astype(np.float32)
                        nodata = src.nodata
                        if reference_profile is None:
                            reference_profile = src.profile.copy()
                except Exception as exc:
                    logger.warning("Cannot read %s: %s", p.name, exc)
                    continue

                # Apply nodata mask
                if nodata is not None:
                    arr = np.where(arr == nodata, np.nan, arr)

                # Apply cloud mask if provided
                if valid_mask_paths and i < len(valid_mask_paths):
                    try:
                        with rasterio.open(valid_mask_paths[i]) as msrc:
                            mask = msrc.read(1).astype(bool)
                        arr = np.where(mask, arr, np.nan)
                    except Exception:
                        pass

                arrays.append(arr)

            if not arrays:
                logger.warning("No valid data for %s %s %s", sensor, band, ym)
                continue

            stack = np.stack(arrays, axis=0)  # (N, H, W)

            with np.errstate(all="ignore"):
                if self.method == "median":
                    composite = np.nanmedian(stack, axis=0)
                elif self.method == "mean":
                    composite = np.nanmean(stack, axis=0)
                else:
                    raise ValueError(f"Unknown method: {self.method}")

            # Fill NaN with nodata
            composite = np.where(np.isnan(composite), -9999.0, composite)

            if reference_profile is None:
                logger.error("No valid profile for %s %s %s", sensor, band, ym)
                continue

            reference_profile.update(
                count=1,
                dtype="float32",
                nodata=-9999.0,
                compress="lzw",
            )
            with rasterio.open(out_path, "w", **reference_profile) as dst:
                dst.write(composite, 1)

            logger.debug(
                "Composite %s/%s/%s: %d scenes → %s",
                sensor, band, ym, len(arrays), out_path.name,
            )
            composites.append(out_path)

        return composites

    # ------------------------------------------------------------------
    def composite_all_bands(
        self,
        band_paths_by_band: Dict[str, List[Path]],
        sensor: str,
    ) -> Dict[str, List[Path]]:
        """Run compositing for all bands of a sensor.

        Args:
            band_paths_by_band: Mapping from band name → list of raster paths.
            sensor: Sensor name (e.g. ``"sentinel2"``).

        Returns:
            Mapping from band name → list of monthly composite paths.
        """
        result: Dict[str, List[Path]] = {}
        for band, paths in band_paths_by_band.items():
            logger.info("Compositing %s band %s (%d files)…", sensor, band, len(paths))
            result[band] = self.composite_band(paths, sensor, band)
        return result


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def build_monthly_composites(
    cfg: Any,
    s2_band_paths: Dict[str, List[Path]],
    s1_vv_paths: List[Path],
    s1_vh_paths: List[Path],
) -> Dict[str, Any]:
    """Build all monthly composites needed for the feature stack.

    Args:
        cfg: Project configuration.
        s2_band_paths: ``{band: [path, ...]}`` for Sentinel-2.
        s1_vv_paths: List of Sentinel-1 VV paths.
        s1_vh_paths: List of Sentinel-1 VH paths.

    Returns:
        Dict with keys ``"s2"``, ``"s1_vv"``, ``"s1_vh"`` containing
        composite path lists.
    """
    compositor = TemporalCompositor(method=cfg.preprocessing.composite_method)

    composites: Dict[str, Any] = {}

    logger.info("Building Sentinel-2 monthly composites…")
    composites["s2"] = compositor.composite_all_bands(s2_band_paths, "sentinel2")

    logger.info("Building Sentinel-1 monthly composites…")
    composites["s1_vv"] = compositor.composite_band(s1_vv_paths, "sentinel1", "VV")
    composites["s1_vh"] = compositor.composite_band(s1_vh_paths, "sentinel1", "VH")

    return composites
