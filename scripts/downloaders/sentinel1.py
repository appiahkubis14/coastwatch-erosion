"""
downloaders/sentinel1.py — Sentinel-1 SAR data downloader
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Downloads Sentinel-1 GRD (VV+VH) scenes for the West African coastal study
area via the Copernicus Open Access Hub (scihub.copernicus.eu).

Supports:
  - Spatial filtering by bounding box (Ghana coast by default)
  - Temporal filtering
  - Orbit direction selection (ASCENDING / DESCENDING)
  - Resume: already-downloaded scenes are skipped
  - Extraction of downloaded ZIP archives
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import pandas as pd
from sentinelsat import SentinelAPI, geojson_to_wkt, read_geojson
from shapely.geometry import box

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helper: build AOI WKT from bounding box
# ---------------------------------------------------------------------------

def _bbox_to_wkt(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> str:
    """Convert a lat/lon bounding box to WKT POLYGON.

    Args:
        min_lon: Western boundary (decimal degrees).
        min_lat: Southern boundary (decimal degrees).
        max_lon: Eastern boundary (decimal degrees).
        max_lat: Northern boundary (decimal degrees).

    Returns:
        WKT string suitable for sentinelsat queries.
    """
    geom = box(min_lon, min_lat, max_lon, max_lat)
    return geom.wkt


# ---------------------------------------------------------------------------
# Main downloader class
# ---------------------------------------------------------------------------

class Sentinel1Downloader:
    """Download Sentinel-1 GRD scenes from Copernicus Open Access Hub.

    Args:
        cfg: Project :class:`~scripts.utils.Config` object.
        output_dir: Root directory for raw downloads (default: ``data/raw/sentinel1``).
    """

    HUB_URL = "https://apihub.copernicus.eu/apihub"

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/raw/sentinel1")
        ensure_dir(self.output_dir)

        self.api = SentinelAPI(
            cfg.credentials.copernicus_user,
            cfg.credentials.copernicus_password,
            self.HUB_URL,
        )
        logger.info("Authenticated with Copernicus Open Access Hub")

    # ------------------------------------------------------------------
    def query(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        orbit_direction: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        """Query the hub for available Sentinel-1 GRD products.

        Args:
            start_date: ISO date string (``YYYY-MM-DD``). Defaults to config.
            end_date: ISO date string. Defaults to config.
            orbit_direction: ``"ASCENDING"`` or ``"DESCENDING"``. Defaults to config.

        Returns:
            GeoDataFrame of matching products with metadata.
        """
        bounds = self.cfg.study_area.bounds
        footprint = _bbox_to_wkt(
            bounds.min_lon, bounds.min_lat, bounds.max_lon, bounds.max_lat
        )

        start_date = start_date or self.cfg.temporal.start_date
        end_date = end_date or self.cfg.temporal.end_date
        orbit_direction = orbit_direction or self.cfg.data_sources.sentinel1.orbit_direction

        logger.info(
            "Querying Sentinel-1 GRD | %s → %s | orbit=%s",
            start_date, end_date, orbit_direction,
        )

        products = self.api.query(
            footprint,
            date=(start_date.replace("-", ""), end_date.replace("-", "")),
            platformname="Sentinel-1",
            producttype="GRD",
            orbitdirection=orbit_direction,
        )

        gdf = self.api.to_geodataframe(products)
        logger.info("Found %d Sentinel-1 GRD products", len(gdf))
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
        """Download Sentinel-1 GRD scenes.

        Already-downloaded scenes (by UUID) are skipped automatically.

        Args:
            start_date: Temporal filter start (ISO date string).
            end_date: Temporal filter end (ISO date string).
            max_scenes: Cap the number of scenes downloaded (useful for testing).
            extract: If ``True``, unzip downloaded archives immediately.

        Returns:
            List of paths to downloaded (and optionally extracted) scene directories.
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

            # Resume: skip already downloaded
            if zip_path.exists():
                logger.debug("Already exists — skipping: %s", title)
                skipped += 1
                if extract:
                    extracted = self._extract(zip_path)
                    if extracted:
                        downloaded.append(extracted)
                continue

            logger.info("Downloading: %s", title)
            try:
                self.api.download(uuid, directory_path=str(self.output_dir))
                logger.info("  ✓ Downloaded %s", title)
            except Exception as exc:
                logger.error("  ✗ Failed to download %s: %s", title, exc)
                continue

            if extract:
                extracted = self._extract(zip_path)
                if extracted:
                    downloaded.append(extracted)
            else:
                downloaded.append(zip_path)

        logger.info(
            "Download complete: %d new, %d skipped", len(downloaded) - skipped, skipped
        )
        return downloaded

    # ------------------------------------------------------------------
    def _extract(self, zip_path: Path) -> Optional[Path]:
        """Extract a Sentinel-1 ZIP archive.

        Args:
            zip_path: Path to the ``.zip`` file.

        Returns:
            Path to the extracted ``.SAFE`` directory, or ``None`` on failure.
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
            logger.error("Bad ZIP file %s: %s", zip_path, exc)
            return None

    # ------------------------------------------------------------------
    def list_downloaded(self) -> List[Path]:
        """Return paths of all extracted Sentinel-1 SAFE directories.

        Returns:
            Sorted list of ``.SAFE`` directories in the output directory.
        """
        return sorted(self.output_dir.glob("*.SAFE"))

    # ------------------------------------------------------------------
    def get_scene_manifest(self) -> pd.DataFrame:
        """Build a DataFrame of all locally available scenes.

        Returns:
            DataFrame with columns: ``title``, ``path``, ``date``.
        """
        records = []
        for safe_dir in self.list_downloaded():
            title = safe_dir.stem  # S1A_IW_GRD_...
            # Parse acquisition date from title (position 17–25)
            try:
                date_str = title.split("_")[4][:8]
                date = pd.to_datetime(date_str, format="%Y%m%d")
            except (IndexError, ValueError):
                date = pd.NaT
            records.append({"title": title, "path": safe_dir, "date": date})
        return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def download_sentinel1(cfg: Any, **kwargs: Any) -> List[Path]:
    """Top-level helper to download Sentinel-1 data given a config.

    Args:
        cfg: Project configuration object.
        **kwargs: Forwarded to :meth:`Sentinel1Downloader.download`.

    Returns:
        List of downloaded scene paths.
    """
    downloader = Sentinel1Downloader(cfg)
    return downloader.download(**kwargs)
