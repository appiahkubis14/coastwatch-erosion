"""
downloaders/era5.py — ERA5 reanalysis downloader via Copernicus Climate Data Store
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Downloads hourly ERA5 ocean wave + surface wind fields covering the West
African coastal study area.  Uses the CDS API (cdsapi).

Variables downloaded:
  - swh   → significant_height_of_combined_wind_waves_and_swell
  - mwss  → mean_wave_direction (sea + swell combined)
  - u10   → 10m_u_component_of_wind
  - v10   → 10m_v_component_of_wind
  - sp    → surface_pressure

Output: one NetCDF4 file per calendar month saved to
    data/raw/era5/era5_<YYYY>_<MM>.nc

Supports resume: if the file already exists it is skipped.
"""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Any, Dict, List, Optional

import cdsapi
import pandas as pd

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)

# CDS variable names
VARIABLE_MAP: Dict[str, str] = {
    "swh":  "significant_height_of_combined_wind_waves_and_swell",
    "mwss": "mean_wave_direction",
    "u10":  "10m_u_component_of_wind",
    "v10":  "10m_v_component_of_wind",
    "sp":   "surface_pressure",
}

# ERA5 dataset names on CDS
SINGLE_LEVELS_DATASET = "reanalysis-era5-single-levels"
WAVE_DATASET = "reanalysis-era5-single-levels"  # waves are in single-levels


class ERA5Downloader:
    """Download ERA5 reanalysis data from the Copernicus CDS.

    Args:
        cfg: Project configuration.
        output_dir: Directory for downloaded NetCDF files.
    """

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/raw/era5")
        ensure_dir(self.output_dir)

        self.client = cdsapi.Client(
            url=cfg.credentials.cds_api_url,
            key=cfg.credentials.cds_api_key,
            quiet=True,
        )
        logger.info("CDS API client initialised")

    # ------------------------------------------------------------------
    def _get_months(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[pd.Period]:
        """Generate list of monthly periods between two dates.

        Args:
            start_date: ISO date string.
            end_date: ISO date string.

        Returns:
            List of :class:`pandas.Period` (monthly frequency).
        """
        start = pd.Period(start_date or self.cfg.temporal.start_date, freq="M")
        end = pd.Period(end_date or self.cfg.temporal.end_date, freq="M")
        return list(pd.period_range(start, end, freq="M"))

    # ------------------------------------------------------------------
    @timer
    def download(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        variables: Optional[List[str]] = None,
    ) -> List[Path]:
        """Download ERA5 monthly NetCDF files.

        Args:
            start_date: Start date (ISO).
            end_date: End date (ISO).
            variables: List of short variable codes (e.g. ``["swh", "u10"]``).
                       Defaults to config ``era5.variables``.

        Returns:
            List of paths to downloaded NetCDF files.
        """
        variables = variables or list(self.cfg.data_sources.era5.variables)
        cds_vars = [VARIABLE_MAP[v] for v in variables if v in VARIABLE_MAP]

        if not cds_vars:
            logger.warning("No valid ERA5 variables specified")
            return []

        bounds = self.cfg.study_area.bounds
        # CDS area: [North, West, South, East]
        area = [bounds.max_lat, bounds.min_lon, bounds.min_lat, bounds.max_lon]

        months = self._get_months(start_date, end_date)
        downloaded: List[Path] = []

        for period in months:
            year = period.year
            month = period.month
            _, n_days = calendar.monthrange(year, month)

            out_path = self.output_dir / f"era5_{year:04d}_{month:02d}.nc"

            if out_path.exists():
                logger.debug("ERA5 already exists — skipping: %s", out_path.name)
                downloaded.append(out_path)
                continue

            days = [f"{d:02d}" for d in range(1, n_days + 1)]
            hours = [f"{h:02d}:00" for h in range(24)]

            logger.info("Downloading ERA5 %04d-%02d (%d days)…", year, month, n_days)

            try:
                self.client.retrieve(
                    SINGLE_LEVELS_DATASET,
                    {
                        "product_type": "reanalysis",
                        "variable": cds_vars,
                        "year": str(year),
                        "month": f"{month:02d}",
                        "day": days,
                        "time": hours,
                        "area": area,
                        "format": "netcdf",
                    },
                    str(out_path),
                )
                logger.info("  ✓ %s", out_path.name)
                downloaded.append(out_path)
            except Exception as exc:
                logger.error("  ✗ ERA5 %04d-%02d failed: %s", year, month, exc)

        logger.info("ERA5 download complete: %d files", len(downloaded))
        return downloaded

    # ------------------------------------------------------------------
    def list_downloaded(self) -> List[Path]:
        """Return sorted list of locally available ERA5 NetCDF files."""
        return sorted(self.output_dir.glob("era5_*.nc"))

    # ------------------------------------------------------------------
    def load_monthly(self, year: int, month: int) -> Any:
        """Load a single ERA5 monthly file as an xarray Dataset.

        Args:
            year: Year (e.g. 2020).
            month: Month number (1–12).

        Returns:
            :class:`xarray.Dataset`.

        Raises:
            FileNotFoundError: If the file has not been downloaded yet.
        """
        import xarray as xr

        path = self.output_dir / f"era5_{year:04d}_{month:02d}.nc"
        if not path.exists():
            raise FileNotFoundError(f"ERA5 file not found: {path}. Run download() first.")
        return xr.open_dataset(path)

    # ------------------------------------------------------------------
    def compute_monthly_statistics(self, year: int, month: int) -> Dict[str, float]:
        """Compute simple monthly statistics for wave height and wind.

        Args:
            year: Year.
            month: Month.

        Returns:
            Dictionary with mean/max/std for SWH and wind speed.
        """
        import numpy as np

        ds = self.load_monthly(year, month)
        stats: Dict[str, float] = {}

        if "swh" in ds:
            swh = ds["swh"].values
            stats["swh_mean"] = float(np.nanmean(swh))
            stats["swh_max"] = float(np.nanmax(swh))
            stats["swh_std"] = float(np.nanstd(swh))

        if "u10" in ds and "v10" in ds:
            ws = np.sqrt(ds["u10"].values ** 2 + ds["v10"].values ** 2)
            stats["wind_speed_mean"] = float(np.nanmean(ws))
            stats["wind_speed_max"] = float(np.nanmax(ws))

        return stats


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def download_era5(cfg: Any, **kwargs: Any) -> List[Path]:
    """Top-level helper to download ERA5 data.

    Args:
        cfg: Project configuration.
        **kwargs: Forwarded to :meth:`ERA5Downloader.download`.
    """
    downloader = ERA5Downloader(cfg)
    return downloader.download(**kwargs)
