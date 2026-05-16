"""
downloaders/landsat.py — Landsat 8/9 Collection 2 Level-2 downloader
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Downloads Landsat 8/9 Level-2 scenes from USGS EarthExplorer / USGS
Machine-to-Machine (M2M) API.

Bands downloaded (Collection 2 Level-2 surface reflectance):
  SR_B2  Blue   (0.45 µm)
  SR_B3  Green  (0.56 µm)
  SR_B4  Red    (0.65 µm)
  SR_B5  NIR    (0.86 µm)
  SR_B6  SWIR-1 (1.6  µm)
  SR_B7  SWIR-2 (2.2  µm)

Resume: already-downloaded scenes are skipped by scene ID.
"""

from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from scripts.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)

M2M_API = "https://m2m.cr.usgs.gov/api/api/json/stable"


class LandsatDownloader:
    """Download Landsat 8/9 Collection 2 Level-2 scenes from USGS M2M API.

    Args:
        cfg: Project configuration object.
        output_dir: Directory for downloaded scenes.
    """

    DATASETS = {
        "landsat_8": "landsat_ot_c2_l2",
        "landsat_9": "landsat_ot_c2_l2",
    }
    DATASET_NAME = "landsat_ot_c2_l2"

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/raw/landsat")
        ensure_dir(self.output_dir)
        self._token: Optional[str] = None

    # ------------------------------------------------------------------
    def _authenticate(self) -> str:
        """Obtain an M2M API token.

        Returns:
            API token string.

        Raises:
            RuntimeError: On authentication failure.
        """
        payload = {
            "username": self.cfg.credentials.usgs_username,
            "password": self.cfg.credentials.usgs_password,
        }
        resp = requests.post(f"{M2M_API}/login", json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("errorCode"):
            raise RuntimeError(f"USGS login error: {data['errorMessage']}")
        token: str = data["data"]
        logger.info("Authenticated with USGS M2M API")
        return token

    # ------------------------------------------------------------------
    def _request(self, endpoint: str, payload: Dict) -> Any:
        """Make an authenticated M2M API request.

        Args:
            endpoint: API endpoint (e.g. ``"scene-search"``).
            payload: JSON payload dict.

        Returns:
            Parsed JSON ``data`` field.

        Raises:
            RuntimeError: On API errors.
        """
        if self._token is None:
            self._token = self._authenticate()

        headers = {"X-Auth-Token": self._token}
        resp = requests.post(
            f"{M2M_API}/{endpoint}", json=payload, headers=headers, timeout=60
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("errorCode"):
            raise RuntimeError(f"M2M API error [{endpoint}]: {data['errorMessage']}")
        return data["data"]

    # ------------------------------------------------------------------
    def query(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_cloud_cover: float = 30.0,
        max_results: int = 500,
    ) -> List[Dict]:
        """Search for Landsat 8/9 scenes via the M2M API.

        Args:
            start_date: ISO date string.
            end_date: ISO date string.
            max_cloud_cover: Maximum cloud cover (0–100).
            max_results: Maximum number of results to return.

        Returns:
            List of scene metadata dictionaries.
        """
        bounds = self.cfg.study_area.bounds
        start_date = start_date or self.cfg.temporal.start_date
        end_date = end_date or self.cfg.temporal.end_date

        payload = {
            "datasetName": self.DATASET_NAME,
            "spatialFilter": {
                "filterType": "mbr",
                "lowerLeft": {
                    "latitude": bounds.min_lat,
                    "longitude": bounds.min_lon,
                },
                "upperRight": {
                    "latitude": bounds.max_lat,
                    "longitude": bounds.max_lon,
                },
            },
            "temporalFilter": {
                "startDate": start_date,
                "endDate": end_date,
            },
            "additionalCriteria": {
                "filterType": "value",
                "fieldId": 20522,  # Cloud Cover
                "value": str(int(max_cloud_cover)),
                "operand": "<=",
            },
            "maxResults": max_results,
            "startingNumber": 1,
            "sortField": "acquisitionDate",
            "sortDirection": "ASC",
        }

        logger.info(
            "Querying Landsat | %s → %s | max_cloud=%.0f%%",
            start_date, end_date, max_cloud_cover,
        )

        data = self._request("scene-search", payload)
        scenes: List[Dict] = data.get("results", [])
        logger.info("Found %d Landsat scenes", len(scenes))
        return scenes

    # ------------------------------------------------------------------
    @timer
    def download(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_scenes: Optional[int] = None,
        extract: bool = True,
    ) -> List[Path]:
        """Download Landsat scenes.

        Args:
            start_date: Temporal start.
            end_date: Temporal end.
            max_scenes: Maximum number of scenes to download.
            extract: Extract tar.gz archives if True.

        Returns:
            List of downloaded paths.
        """
        scenes = self.query(start_date, end_date)
        if max_scenes:
            scenes = scenes[:max_scenes]

        downloaded: List[Path] = []
        skipped = 0

        for scene in scenes:
            scene_id: str = scene.get("displayId", scene.get("entityId", "unknown"))
            scene_dir = self.output_dir / scene_id

            if scene_dir.exists():
                logger.debug("Already downloaded: %s", scene_id)
                skipped += 1
                downloaded.append(scene_dir)
                continue

            # Initiate download request
            try:
                url = self._get_download_url(scene)
                if url is None:
                    logger.warning("No download URL for: %s", scene_id)
                    continue

                archive_path = self.output_dir / f"{scene_id}.tar.gz"
                self._stream_download(url, archive_path)

                if extract:
                    out_dir = self._extract_tar(archive_path)
                    if out_dir:
                        downloaded.append(out_dir)
                else:
                    downloaded.append(archive_path)

            except Exception as exc:
                logger.error("Failed to download %s: %s", scene_id, exc)

        logger.info(
            "Landsat download: %d downloaded, %d skipped",
            len(downloaded), skipped,
        )
        return downloaded

    # ------------------------------------------------------------------
    def _get_download_url(self, scene: Dict) -> Optional[str]:
        """Retrieve a download URL for a Landsat scene.

        Args:
            scene: Scene metadata dict from M2M search results.

        Returns:
            HTTP download URL or ``None``.
        """
        entity_id = scene.get("entityId", "")
        payload = {
            "downloads": [
                {
                    "entityId": entity_id,
                    "productId": scene.get("orderingId", entity_id),
                }
            ],
            "label": "coastal-erosion-dt",
        }
        try:
            data = self._request("download-request", payload)
            available = data.get("availableDownloads", [])
            if available:
                return available[0].get("url")
        except Exception as exc:
            logger.debug("download-request error for %s: %s", entity_id, exc)
        return None

    # ------------------------------------------------------------------
    def _stream_download(self, url: str, dest: Path) -> None:
        """Stream-download a file to disk with progress logging.

        Args:
            url: HTTP(S) URL.
            dest: Destination file path.
        """
        logger.info("Streaming: %s → %s", url[:60], dest.name)
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    downloaded += len(chunk)
            if total:
                logger.debug("  %.1f MB downloaded", downloaded / 1e6)

    # ------------------------------------------------------------------
    def _extract_tar(self, archive: Path) -> Optional[Path]:
        """Extract a .tar.gz archive.

        Args:
            archive: Path to archive.

        Returns:
            Path to extracted directory.
        """
        scene_id = archive.stem.replace(".tar", "")
        out_dir = self.output_dir / scene_id
        out_dir.mkdir(exist_ok=True)

        try:
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(out_dir)
            logger.debug("Extracted → %s", out_dir)
            archive.unlink()  # Remove archive after extraction
            return out_dir
        except (tarfile.TarError, Exception) as exc:
            logger.error("Extraction failed %s: %s", archive.name, exc)
            return None

    # ------------------------------------------------------------------
    def list_downloaded(self) -> List[Path]:
        """Return sorted list of locally available scene directories."""
        return sorted(
            p for p in self.output_dir.iterdir()
            if p.is_dir() and p.name.startswith(("LC08", "LC09"))
        )

    # ------------------------------------------------------------------
    def get_scene_manifest(self) -> pd.DataFrame:
        """Build a manifest DataFrame for local Landsat scenes.

        Returns:
            DataFrame with columns: ``scene_id``, ``path``, ``date``,
            ``satellite``.
        """
        records = []
        for scene_dir in self.list_downloaded():
            name = scene_dir.name
            try:
                # LC08_L2SP_195054_20200401_...
                parts = name.split("_")
                satellite = "Landsat-8" if parts[0] == "LC08" else "Landsat-9"
                date = pd.to_datetime(parts[3], format="%Y%m%d")
            except (IndexError, ValueError):
                satellite = "Unknown"
                date = pd.NaT
            records.append({
                "scene_id": name,
                "path": scene_dir,
                "date": date,
                "satellite": satellite,
            })
        return pd.DataFrame(records).sort_values("date").reset_index(drop=True)

    # ------------------------------------------------------------------
    def find_band_paths(self, scene_dir: Path) -> Dict[str, Path]:
        """Find surface reflectance band files in a Landsat scene directory.

        Args:
            scene_dir: Path to extracted scene directory.

        Returns:
            Mapping from band name (e.g. ``"B2"``) to file path.
        """
        bands = self.cfg.data_sources.landsat.bands
        found: Dict[str, Path] = {}

        for band in bands:
            # Collection 2: *_SR_B2.TIF
            band_num = band.replace("B", "")
            matches = list(scene_dir.glob(f"*SR_B{band_num}.TIF"))
            if not matches:
                matches = list(scene_dir.glob(f"*SR_B{band_num}.tif"))
            if matches:
                found[band] = matches[0]
            else:
                logger.warning("Band %s not found in %s", band, scene_dir.name)

        return found


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def download_landsat(cfg: Any, **kwargs: Any) -> List[Path]:
    """Top-level helper to download Landsat data.

    Args:
        cfg: Project configuration.
        **kwargs: Forwarded to :meth:`LandsatDownloader.download`.
    """
    downloader = LandsatDownloader(cfg)
    return downloader.download(**kwargs)
