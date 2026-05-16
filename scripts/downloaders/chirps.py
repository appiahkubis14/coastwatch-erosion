"""
downloaders/chirps.py — CHIRPS v2.0 daily rainfall downloader
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Downloads CHIRPS v2.0 daily rainfall GeoTIFFs for Africa (p05 = 0.05°) and
clips them to the West African coastal study area bounding box.

Source: https://data.chc.ucsb.edu/products/CHIRPS-2.0/africa_daily/tifs/p05/

Output: data/raw/chirps/chirps_<YYYY>_<DDD>.tif (daily)
        data/processed/chirps/chirps_monthly_<YYYY>_<MM>.tif (monthly means)

Supports resume.
"""

from __future__ import annotations

import io
import gzip
from datetime import date, timedelta
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as transform_from_bounds

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


class CHIRPSDownloader:
    """Download and clip CHIRPS daily rainfall GeoTIFFs.

    Args:
        cfg: Project configuration.
        output_dir: Directory for raw CHIRPS files.
    """

    BASE_URL = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/africa_daily/tifs/p05/"

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/raw/chirps")
        ensure_dir(self.output_dir)
        self.bounds = (
            cfg.study_area.bounds.min_lon,
            cfg.study_area.bounds.min_lat,
            cfg.study_area.bounds.max_lon,
            cfg.study_area.bounds.max_lat,
        )

    # ------------------------------------------------------------------
    def _date_range(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[date]:
        """Generate list of dates between start and end.

        Args:
            start_date: ISO date string.
            end_date: ISO date string.

        Returns:
            List of :class:`datetime.date` objects.
        """
        start = pd.Timestamp(start_date or self.cfg.temporal.start_date).date()
        end = pd.Timestamp(end_date or self.cfg.temporal.end_date).date()
        return [start + timedelta(days=i) for i in range((end - start).days + 1)]

    # ------------------------------------------------------------------
    @timer
    def download(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        monthly: bool = True,
    ) -> List[Path]:
        """Download CHIRPS daily files and optionally build monthly composites.

        Args:
            start_date: Start date (ISO).
            end_date: End date (ISO).
            monthly: If True, also create monthly mean GeoTIFFs.

        Returns:
            List of downloaded/created file paths.
        """
        dates = self._date_range(start_date, end_date)
        logger.info("Downloading CHIRPS for %d days", len(dates))
        downloaded: List[Path] = []

        for d in dates:
            out_path = self.output_dir / f"chirps_{d.year:04d}_{d.timetuple().tm_yday:03d}.tif"
            if out_path.exists():
                downloaded.append(out_path)
                continue

            fname = f"chirps-v2.0.{d.year}.{d.month:02d}.{d.day:02d}.tif.gz"
            url = f"{self.BASE_URL}{d.year}/{fname}"

            try:
                path = self._fetch_and_clip(url, out_path)
                if path:
                    downloaded.append(path)
            except Exception as exc:
                logger.error("CHIRPS %s failed: %s", d, exc)

        if monthly:
            monthly_paths = self._build_monthly_means(downloaded)
            downloaded.extend(monthly_paths)

        logger.info("CHIRPS download complete: %d files", len(downloaded))
        return downloaded

    # ------------------------------------------------------------------
    def _fetch_and_clip(self, url: str, out_path: Path) -> Optional[Path]:
        """Download a gzipped GeoTIFF, decompress, and clip to AOI.

        Args:
            url: URL of the .tif.gz file.
            out_path: Destination path for the clipped GeoTIFF.

        Returns:
            Output path or ``None`` on failure.
        """
        resp = requests.get(url, timeout=60)
        if resp.status_code == 404:
            logger.debug("CHIRPS not available: %s", url.split("/")[-1])
            return None
        resp.raise_for_status()

        # Decompress gzip in memory
        gz_data = io.BytesIO(resp.content)
        with gzip.GzipFile(fileobj=gz_data) as gz:
            tif_data = gz.read()

        # Open with rasterio and clip
        with rasterio.open(io.BytesIO(tif_data)) as src:
            min_lon, min_lat, max_lon, max_lat = self.bounds
            window = from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)
            data = src.read(1, window=window)
            transform = src.window_transform(window)
            profile = src.profile.copy()
            profile.update(
                width=data.shape[1],
                height=data.shape[0],
                transform=transform,
                compress="lzw",
            )
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)

        logger.debug("CHIRPS clipped → %s", out_path.name)
        return out_path

    # ------------------------------------------------------------------
    def _build_monthly_means(self, daily_paths: List[Path]) -> List[Path]:
        """Aggregate daily CHIRPS GeoTIFFs into monthly means.

        Args:
            daily_paths: List of daily GeoTIFF paths.

        Returns:
            List of monthly mean GeoTIFF paths.
        """
        monthly_dir = Path("data/processed/chirps")
        ensure_dir(monthly_dir)

        # Group by year-month
        groups: dict = {}
        for p in daily_paths:
            # filename: chirps_YYYY_DDD.tif
            parts = p.stem.split("_")
            if len(parts) < 3:
                continue
            year = int(parts[1])
            doy = int(parts[2])
            d = date(year, 1, 1) + timedelta(days=doy - 1)
            key = (year, d.month)
            groups.setdefault(key, []).append(p)

        monthly_paths: List[Path] = []
        for (year, month), paths in sorted(groups.items()):
            out_path = monthly_dir / f"chirps_monthly_{year:04d}_{month:02d}.tif"
            if out_path.exists():
                monthly_paths.append(out_path)
                continue

            # Read all daily arrays
            arrays = []
            profile = None
            for p in paths:
                try:
                    with rasterio.open(p) as src:
                        arrays.append(src.read(1).astype(np.float32))
                        if profile is None:
                            profile = src.profile.copy()
                except Exception:
                    continue

            if not arrays or profile is None:
                continue

            mean_arr = np.nanmean(np.stack(arrays, axis=0), axis=0)
            profile.update(dtype="float32", compress="lzw")
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(mean_arr, 1)

            logger.debug("CHIRPS monthly mean → %s", out_path.name)
            monthly_paths.append(out_path)

        return monthly_paths

    # ------------------------------------------------------------------
    def list_downloaded(self, daily: bool = True) -> List[Path]:
        """List locally available CHIRPS files.

        Args:
            daily: If True, list daily files; else list processed monthly.

        Returns:
            Sorted list of file paths.
        """
        if daily:
            return sorted(self.output_dir.glob("chirps_*.tif"))
        return sorted(Path("data/processed/chirps").glob("chirps_monthly_*.tif"))


def download_chirps(cfg: Any, **kwargs: Any) -> List[Path]:
    """Top-level helper."""
    return CHIRPSDownloader(cfg).download(**kwargs)
