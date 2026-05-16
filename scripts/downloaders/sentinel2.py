"""
downloaders/sentinel2.py — Sentinel-2 MSI L2A data downloader
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Downloads Sentinel-2 L2A (Bottom-of-Atmosphere) scenes for the West African
coastal study area via the Copernicus Open Access Hub.

Supports:
  - Cloud cover filtering (configurable threshold)
  - Band selection
  - Resume (skip already-downloaded ZIPs)
  - Automatic extraction to .SAFE directories
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from sentinelsat import SentinelAPI
from shapely.geometry import box

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Band specifications
# ---------------------------------------------------------------------------

# Sentinel-2 L2A band filenames within .SAFE structure (10 m + 20 m)
S2_BAND_INFO: Dict[str, Tuple[str, int]] = {
    "B2":  ("B02_10m", 10),   # Blue
    "B3":  ("B03_10m", 10),   # Green
    "B4":  ("B04_10m", 10),   # Red
    "B8":  ("B08_10m", 10),   # NIR
    "B11": ("B11_20m", 20),   # SWIR-1
    "B12": ("B12_20m", 20),   # SWIR-2
    "B5":  ("B05_20m", 20),   # Red Edge 1
    "B6":  ("B06_20m", 20),   # Red Edge 2
    "B7":  ("B07_20m", 20),   # Red Edge 3
    "B8A": ("B8A_20m", 20),   # Red Edge 4
}


def _bbox_to_wkt(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> str:
    return box(min_lon, min_lat, max_lon, max_lat).wkt


# ---------------------------------------------------------------------------
# Downloader class
# ---------------------------------------------------------------------------

class Sentinel2Downloader:
    """Download Sentinel-2 L2A scenes from Copernicus Open Access Hub.

    Args:
        cfg: Project configuration.
        output_dir: Root directory for raw downloads.
    """

    HUB_URL = "https://apihub.copernicus.eu/apihub"

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/raw/sentinel2")
        ensure_dir(self.output_dir)

        self.api = SentinelAPI(
            cfg.credentials.copernicus_user,
            cfg.credentials.copernicus_password,
            self.HUB_URL,
        )
        logger.info("Sentinel-2 downloader ready")

    # ------------------------------------------------------------------
    def query(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_cloud_cover: Optional[float] = None,
    ) -> gpd.GeoDataFrame:
        """Query available Sentinel-2 L2A products.

        Args:
            start_date: ISO date string start.
            end_date: ISO date string end.
            max_cloud_cover: Maximum cloud cover percentage (0–100).

        Returns:
            GeoDataFrame of products.
        """
        bounds = self.cfg.study_area.bounds
        footprint = _bbox_to_wkt(
            bounds.min_lon, bounds.min_lat, bounds.max_lon, bounds.max_lat
        )

        start_date = start_date or self.cfg.temporal.start_date
        end_date = end_date or self.cfg.temporal.end_date
        max_cloud = max_cloud_cover or self.cfg.data_sources.sentinel2.max_cloud_cover

        logger.info(
            "Querying S2 L2A | %s → %s | max_cloud=%.0f%%",
            start_date, end_date, max_cloud,
        )

        products = self.api.query(
            footprint,
            date=(start_date.replace("-", ""), end_date.replace("-", "")),
            platformname="Sentinel-2",
            processinglevel="Level-2A",
            cloudcoverpercentage=(0, max_cloud),
        )

        gdf = self.api.to_geodataframe(products)
        gdf = gdf.sort_values("cloudcoverpercentage")
        logger.info("Found %d Sentinel-2 L2A products", len(gdf))
        return gdf

    # ------------------------------------------------------------------
    @timer
    def download(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_scenes: Optional[int] = None,
        extract: bool = True,
    ) -> List[Path]:
        """Download Sentinel-2 L2A scenes.

        Args:
            start_date: Temporal filter start.
            end_date: Temporal filter end.
            max_scenes: Cap on number of scenes (useful for testing).
            extract: Unzip immediately if ``True``.

        Returns:
            List of paths to downloaded scene directories / ZIPs.
        """
        gdf = self.query(start_date, end_date)

        if max_scenes:
            gdf = gdf.head(max_scenes)
            logger.info("Limiting to %d scenes", max_scenes)

        downloaded: List[Path] = []
        skipped = 0

        for uuid, row in gdf.iterrows():
            title: str = row["title"]
            zip_path = self.output_dir / f"{title}.zip"

            if zip_path.exists():
                logger.debug("Already exists — skipping: %s", title)
                skipped += 1
                if extract:
                    extracted = self._extract(zip_path)
                    if extracted:
                        downloaded.append(extracted)
                continue

            logger.info("Downloading: %s (cloud %.1f%%)", title, row.get("cloudcoverpercentage", "?"))
            try:
                self.api.download(uuid, directory_path=str(self.output_dir))
                logger.info("  ✓ %s", title)
            except Exception as exc:
                logger.error("  ✗ Failed: %s — %s", title, exc)
                continue

            if extract:
                extracted = self._extract(zip_path)
                if extracted:
                    downloaded.append(extracted)
            else:
                downloaded.append(zip_path)

        logger.info(
            "S2 download complete: %d new scenes, %d skipped",
            len(downloaded),
            skipped,
        )
        return downloaded

    # ------------------------------------------------------------------
    def _extract(self, zip_path: Path) -> Optional[Path]:
        """Extract a Sentinel-2 ZIP archive.

        Args:
            zip_path: Path to ``.zip``.

        Returns:
            Path to ``.SAFE`` directory or ``None``.
        """
        safe_dir = zip_path.with_suffix(".SAFE")
        if safe_dir.exists():
            return safe_dir
        try:
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(self.output_dir)
            logger.debug("Extracted → %s", safe_dir)
            return safe_dir
        except zipfile.BadZipFile as exc:
            logger.error("Bad ZIP %s: %s", zip_path, exc)
            return None

    # ------------------------------------------------------------------
    def find_band_paths(self, safe_dir: Path, bands: Optional[List[str]] = None) -> Dict[str, Path]:
        """Locate band GeoTIFF files within a .SAFE directory.

        Searches the ``GRANULE/.../IMG_DATA/`` subdirectory tree for band
        files matching the configured band names.

        Args:
            safe_dir: Path to the ``.SAFE`` root.
            bands: List of band names (e.g. ``["B2", "B3"]``). Defaults to
                   the config bands.

        Returns:
            Mapping from band name to file path.
        """
        bands = bands or self.cfg.data_sources.sentinel2.bands
        found: Dict[str, Path] = {}

        for band in bands:
            info = S2_BAND_INFO.get(band)
            if info is None:
                logger.warning("Unknown band: %s", band)
                continue
            pattern_suffix, res = info
            # Search across all resolution subfolders
            matches = list(safe_dir.rglob(f"*_{pattern_suffix}.jp2"))
            if not matches:
                # Fallback to .tif
                matches = list(safe_dir.rglob(f"*_{pattern_suffix}.tif"))
            if matches:
                found[band] = matches[0]
            else:
                logger.warning("Band %s not found in %s", band, safe_dir.name)

        return found

    # ------------------------------------------------------------------
    def list_downloaded(self) -> List[Path]:
        """Return all locally available .SAFE directories."""
        return sorted(self.output_dir.glob("*.SAFE"))

    # ------------------------------------------------------------------
    def get_scene_manifest(self) -> pd.DataFrame:
        """Build a manifest DataFrame for locally available scenes.

        Returns:
            DataFrame with columns: ``title``, ``path``, ``date``.
        """
        records = []
        for safe_dir in self.list_downloaded():
            title = safe_dir.stem
            try:
                # S2A_MSIL2A_20180403T102021_...
                parts = title.split("_")
                date_str = parts[2][:8]
                date = pd.to_datetime(date_str, format="%Y%m%d")
            except (IndexError, ValueError):
                date = pd.NaT
            records.append({"title": title, "path": safe_dir, "date": date})
        return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def download_sentinel2(cfg: Any, **kwargs: Any) -> List[Path]:
    """Top-level helper to download Sentinel-2 data.

    Args:
        cfg: Project configuration.
        **kwargs: Forwarded to :meth:`Sentinel2Downloader.download`.
    """
    downloader = Sentinel2Downloader(cfg)
    return downloader.download(**kwargs)
