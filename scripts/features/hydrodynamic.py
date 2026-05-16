"""
features/hydrodynamic.py — Hydrodynamic feature extraction from ERA5 + GESLA
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Extracts and rasterises wave height, wave direction, wind speed, and tide
level onto the 10 m UTM 30N grid for each monthly composite timestep.

ERA5 is at 0.25° (~28 km); values are spatially interpolated (bilinear) to
the target grid.  Tide gauge records are assigned uniformly (scalar field)
across the study area — a simplification appropriate at the 10–50 km scale.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from scipy.interpolate import RegularGridInterpolator

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


class HydrodynamicFeatureBuilder:
    """Build hydrodynamic feature rasters from ERA5 and GESLA data.

    Args:
        cfg: Project configuration.
        output_dir: Output directory.
        reference_raster: Path to a reference raster defining the target grid.
    """

    def __init__(
        self,
        cfg: Any,
        output_dir: Optional[Path] = None,
        reference_raster: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/features/hydrodynamic")
        ensure_dir(self.output_dir)
        self.reference_raster = reference_raster
        self._ref_profile: Optional[Dict] = None

    # ------------------------------------------------------------------
    def _get_ref_profile(self) -> Dict:
        if self._ref_profile is None:
            if self.reference_raster and Path(self.reference_raster).exists():
                with rasterio.open(self.reference_raster) as src:
                    self._ref_profile = src.profile.copy()
            else:
                raise RuntimeError("Reference raster not set. Run coregistration first.")
        return self._ref_profile

    # ------------------------------------------------------------------
    def _empty_raster(self, value: float = -9999.0) -> np.ndarray:
        profile = self._get_ref_profile()
        return np.full((profile["height"], profile["width"]), value, dtype=np.float32)

    # ------------------------------------------------------------------
    def build_era5_features(
        self,
        era5_dir: Path,
        year: int,
        month: int,
    ) -> Dict[str, Path]:
        """Extract mean monthly ERA5 features and rasterise to target grid.

        Args:
            era5_dir: Directory containing ERA5 NetCDF files.
            year: Year.
            month: Month.

        Returns:
            Dict mapping feature name → output GeoTIFF path.
        """
        import xarray as xr

        nc_path = era5_dir / f"era5_{year:04d}_{month:02d}.nc"
        date_tag = f"{year:04d}{month:02d}"
        outputs: Dict[str, Path] = {}

        if not nc_path.exists():
            logger.warning("ERA5 file not found: %s", nc_path.name)
            return self._write_empty_features(date_tag)

        ds = xr.open_dataset(nc_path)

        profile = self._get_ref_profile()
        ref_h, ref_w = profile["height"], profile["width"]
        transform = profile["transform"]

        # Build output lon/lat grids from reference raster
        xs = np.array([transform.c + transform.a * (i + 0.5) for i in range(ref_w)])
        ys = np.array([transform.f + transform.e * (j + 0.5) for j in range(ref_h)])
        # Convert UTM to lon/lat
        from pyproj import Transformer
        tr = Transformer.from_crs(profile["crs"].to_epsg(), 4326, always_xy=True)
        lon_grid, lat_grid = np.meshgrid(xs, ys)
        lon_flat, lat_flat = tr.transform(lon_grid.ravel(), lat_grid.ravel())

        feature_vars = {
            "significant_wave_height": "swh",
            "mean_wave_direction": "mwd",
            "wind_speed": None,  # computed from u10 + v10
        }

        for feat_name, var in feature_vars.items():
            out_path = self.output_dir / f"era5_{feat_name}_{date_tag}.tif"
            if out_path.exists():
                outputs[feat_name] = out_path
                continue

            arr = self._empty_raster()

            try:
                if feat_name == "wind_speed":
                    u = ds["u10"].mean(dim="time").values
                    v = ds["v10"].mean(dim="time").values
                    data_2d = np.sqrt(u ** 2 + v ** 2)
                elif var and var in ds:
                    data_2d = ds[var].mean(dim="time").values
                else:
                    logger.debug("ERA5 variable %s not in dataset", var)
                    self._save_raster(arr, out_path, profile)
                    outputs[feat_name] = out_path
                    continue

                # ERA5 lat/lon grid
                era5_lats = ds["latitude"].values
                era5_lons = ds["longitude"].values

                # Interpolate to target grid
                interp = RegularGridInterpolator(
                    (era5_lats[::-1], era5_lons),  # ascending lat
                    data_2d[::-1, :],
                    method="linear",
                    bounds_error=False,
                    fill_value=np.nan,
                )
                pts = np.column_stack([lat_flat, lon_flat])
                interp_vals = interp(pts).reshape(ref_h, ref_w).astype(np.float32)
                arr = np.where(np.isnan(interp_vals), -9999.0, interp_vals)

            except Exception as exc:
                logger.error("ERA5 feature %s failed: %s", feat_name, exc)

            self._save_raster(arr, out_path, profile)
            outputs[feat_name] = out_path

        ds.close()
        return outputs

    # ------------------------------------------------------------------
    def build_tide_features(
        self, gesla_dir: Path, year: int, month: int
    ) -> Dict[str, Path]:
        """Build a uniform tide-level raster from GESLA station data.

        Uses the mean of available tide gauge stations for the month.

        Args:
            gesla_dir: Directory with GESLA parquet files.
            year: Year.
            month: Month.

        Returns:
            Dict with key ``"tide_level"`` → path.
        """
        date_tag = f"{year:04d}{month:02d}"
        out_path = self.output_dir / f"gesla_tide_{date_tag}.tif"
        outputs: Dict[str, Path] = {}

        if out_path.exists():
            return {"tide_level": out_path}

        tide_values: List[float] = []
        for station in self.cfg.data_sources.gesla.stations:
            parquet = gesla_dir / f"{station}.parquet"
            if not parquet.exists():
                continue
            df = pd.read_parquet(parquet)
            if "datetime" in df.columns:
                df = df.set_index("datetime")
            df.index = pd.to_datetime(df.index)
            mask = (df.index.year == year) & (df.index.month == month)
            monthly = df.loc[mask]
            if not monthly.empty and "sea_level_m" in monthly.columns:
                tide_values.append(float(monthly["sea_level_m"].mean()))

        tide_mean = float(np.mean(tide_values)) if tide_values else 0.0

        profile = self._get_ref_profile()
        arr = np.full(
            (profile["height"], profile["width"]), tide_mean, dtype=np.float32
        )
        self._save_raster(arr, out_path, profile)
        outputs["tide_level"] = out_path
        return outputs

    # ------------------------------------------------------------------
    def _write_empty_features(self, date_tag: str) -> Dict[str, Path]:
        profile = self._get_ref_profile()
        names = ["significant_wave_height", "mean_wave_direction", "wind_speed"]
        outputs: Dict[str, Path] = {}
        for name in names:
            out = self.output_dir / f"era5_{name}_{date_tag}.tif"
            if not out.exists():
                arr = self._empty_raster()
                self._save_raster(arr, out, profile)
            outputs[name] = out
        return outputs

    # ------------------------------------------------------------------
    def _save_raster(self, arr: np.ndarray, path: Path, profile: Dict) -> None:
        p = profile.copy()
        p.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")
        with rasterio.open(path, "w", **p) as dst:
            dst.write(arr, 1)
