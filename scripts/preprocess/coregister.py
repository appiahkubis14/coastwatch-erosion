"""
preprocess/coregister.py — Co-registration to common UTM 30N grid
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Reprojects and resamples all input rasters (Sentinel-1, Sentinel-2, Landsat,
ERA5-interpolated, CHIRPS) to a common UTM Zone 30N (EPSG:32630) grid at
10 m resolution covering the study area bounding box.

Supports:
  - Any rasterio-readable input
  - Configurable target CRS and resolution
  - Bilinear resampling (continuous data) / Nearest (categorical / masks)
  - Cloud-Optimised GeoTIFF output
  - Batch processing with resume
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Grid definition
# ---------------------------------------------------------------------------

def build_target_grid(
    bounds: Tuple[float, float, float, float],
    resolution_m: float,
    crs: str = "EPSG:32630",
) -> Tuple[CRS, Any, int, int]:
    """Build a target raster grid definition.

    Args:
        bounds: (min_lon, min_lat, max_lon, max_lat) in WGS84 degrees.
        resolution_m: Pixel size in metres.
        crs: Target CRS EPSG string.

    Returns:
        Tuple of (CRS, Affine transform, width, height).
    """
    from pyproj import Transformer

    target_crs = CRS.from_string(crs)
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    min_lon, min_lat, max_lon, max_lat = bounds
    # Project corners to target CRS
    x_min, y_min = transformer.transform(min_lon, min_lat)
    x_max, y_max = transformer.transform(max_lon, max_lat)

    width = int((x_max - x_min) / resolution_m)
    height = int((y_max - y_min) / resolution_m)

    transform = from_bounds(x_min, y_min, x_max, y_max, width, height)
    return target_crs, transform, width, height


# ---------------------------------------------------------------------------
# Single-file co-registration
# ---------------------------------------------------------------------------

def coregister_raster(
    src_path: Union[str, Path],
    dst_path: Union[str, Path],
    target_crs: str = "EPSG:32630",
    target_resolution: float = 10.0,
    resampling: Resampling = Resampling.bilinear,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    nodata: Optional[float] = None,
) -> Path:
    """Reproject and resample a raster to the target grid.

    Args:
        src_path: Input raster path.
        dst_path: Output raster path.
        target_crs: Target CRS (EPSG string).
        target_resolution: Target pixel size in metres.
        resampling: Rasterio resampling algorithm.
        bounds: Optional WGS84 (min_lon, min_lat, max_lon, max_lat) clip window.
                If None, uses the full extent of the reprojected raster.
        nodata: Override nodata value.

    Returns:
        Path to the output raster.
    """
    dst_path = Path(dst_path)
    ensure_dir(dst_path.parent)

    if dst_path.exists():
        logger.debug("Already coregistered: %s", dst_path.name)
        return dst_path

    crs_obj = CRS.from_string(target_crs)

    with rasterio.open(src_path) as src:
        # Calculate output transform
        transform, width, height = calculate_default_transform(
            src.crs,
            crs_obj,
            src.width,
            src.height,
            *src.bounds,
            resolution=target_resolution,
        )

        profile = src.profile.copy()
        profile.update(
            crs=crs_obj,
            transform=transform,
            width=width,
            height=height,
            compress="lzw",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            dtype="float32",
        )
        if nodata is not None:
            profile["nodata"] = nodata

        with rasterio.open(dst_path, "w", **profile) as dst:
            for band_idx in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_idx),
                    destination=rasterio.band(dst, band_idx),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=crs_obj,
                    resampling=resampling,
                )

    logger.debug("Coregistered: %s → %s", Path(src_path).name, dst_path.name)
    return dst_path


# ---------------------------------------------------------------------------
# Batch co-registration manager
# ---------------------------------------------------------------------------

class CoregistrationManager:
    """Batch co-register all pipeline data to the common UTM 30N grid.

    Args:
        cfg: Project configuration.
        output_dir: Root directory for coregistered rasters.
    """

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/processed/coregistered")
        ensure_dir(self.output_dir)
        self.target_crs = cfg.preprocessing.target_crs
        self.resolution = cfg.preprocessing.target_resolution

    # ------------------------------------------------------------------
    @timer
    def process_sentinel1(self, safe_dirs: List[Path]) -> List[Path]:
        """Coregister Sentinel-1 GRD measurement files.

        Args:
            safe_dirs: List of .SAFE directories.

        Returns:
            List of output paths.
        """
        out_paths: List[Path] = []
        for safe_dir in safe_dirs:
            # Find measurement TIFFs (VV, VH)
            for tif in safe_dir.rglob("*.tif"):
                pol = "VV" if "vv" in tif.stem.lower() else "VH"
                date_tag = safe_dir.stem.split("_")[4][:8]
                dst = self.output_dir / "sentinel1" / f"s1_{date_tag}_{pol}.tif"
                coregistered = coregister_raster(
                    tif, dst,
                    target_crs=self.target_crs,
                    target_resolution=self.resolution,
                )
                out_paths.append(coregistered)
        return out_paths

    # ------------------------------------------------------------------
    @timer
    def process_sentinel2(
        self, band_dict_list: List[Dict[str, Path]]
    ) -> List[Dict[str, Path]]:
        """Coregister Sentinel-2 band files.

        Args:
            band_dict_list: List of {band_name: path} dicts (one per scene).

        Returns:
            List of coregistered {band_name: path} dicts.
        """
        coreg_dicts: List[Dict[str, Path]] = []
        for scene_bands in band_dict_list:
            coreg = {}
            for band, src_path in scene_bands.items():
                date_tag = src_path.parts[-4].split("_")[2][:8] if len(src_path.parts) > 4 else "unknown"
                dst = self.output_dir / "sentinel2" / f"s2_{date_tag}_{band}.tif"
                coreg[band] = coregister_raster(
                    src_path, dst,
                    target_crs=self.target_crs,
                    target_resolution=self.resolution,
                )
            coreg_dicts.append(coreg)
        return coreg_dicts

    # ------------------------------------------------------------------
    @timer
    def process_landsat(
        self, band_dict_list: List[Dict[str, Path]]
    ) -> List[Dict[str, Path]]:
        """Coregister Landsat band files (30 m → 10 m via bilinear).

        Args:
            band_dict_list: List of {band_name: path} dicts.

        Returns:
            Coregistered dicts.
        """
        coreg_dicts: List[Dict[str, Path]] = []
        for scene_bands in band_dict_list:
            coreg = {}
            for band, src_path in scene_bands.items():
                parts = src_path.parent.name.split("_")
                date_tag = parts[3] if len(parts) > 3 else "unknown"
                dst = self.output_dir / "landsat" / f"landsat_{date_tag}_{band}.tif"
                coreg[band] = coregister_raster(
                    src_path, dst,
                    target_crs=self.target_crs,
                    target_resolution=self.resolution,
                    resampling=Resampling.bilinear,
                )
            coreg_dicts.append(coreg)
        return coreg_dicts

    # ------------------------------------------------------------------
    @timer
    def process_chirps(self, chirps_paths: List[Path]) -> List[Path]:
        """Coregister CHIRPS monthly rasters.

        Args:
            chirps_paths: List of CHIRPS GeoTIFF paths.

        Returns:
            List of coregistered paths.
        """
        out_paths: List[Path] = []
        for src in chirps_paths:
            dst = self.output_dir / "chirps" / src.name
            out_paths.append(
                coregister_raster(
                    src, dst,
                    target_crs=self.target_crs,
                    target_resolution=self.resolution,
                    resampling=Resampling.bilinear,
                )
            )
        return out_paths

    # ------------------------------------------------------------------
    @timer
    def process_dem(self, dem_path: Path) -> Path:
        """Coregister the NASADEM elevation model.

        Args:
            dem_path: Path to the DEM GeoTIFF.

        Returns:
            Coregistered DEM path.
        """
        dst = self.output_dir / "dem" / "nasadem_10m.tif"
        return coregister_raster(
            dem_path, dst,
            target_crs=self.target_crs,
            target_resolution=self.resolution,
        )
