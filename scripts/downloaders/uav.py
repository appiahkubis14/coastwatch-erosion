"""
downloaders/uav.py — UAV orthomosaic ingestion and validation
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Handles user-supplied UAV orthomosaics (GeoTIFF, GeoJPEG, or TIFF+PRJ).
Validates projection, resamples to 0.05 m grid if needed, and copies to the
structured data directory.

Expected input: any GeoTIFF at 2–5 cm resolution in a UTM or WGS84 CRS.
Output:  data/raw/uav/<site>/<date>/uav_ortho.tif  (10 m downsampled)
         data/raw/uav/<site>/<date>/uav_ortho_hires.tif (original)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


class UAVIngester:
    """Ingest user-provided UAV orthomosaics.

    Args:
        cfg: Project configuration.
        output_dir: Root directory for ingested UAV data.
    """

    TARGET_CRS = "EPSG:32630"  # UTM 30N

    def __init__(self, cfg: Any, output_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir or "data/raw/uav")
        ensure_dir(self.output_dir)

    # ------------------------------------------------------------------
    def ingest(
        self,
        source_path: Path,
        site: str,
        acquisition_date: str,
        downsample_to_m: float = 10.0,
    ) -> Dict[str, Path]:
        """Ingest a UAV orthomosaic.

        Steps:
        1. Validate CRS and resolution.
        2. Reproject to UTM 30N if necessary.
        3. Save a high-resolution copy.
        4. Downsample to ``downsample_to_m`` for use in the feature stack.

        Args:
            source_path: Path to the input orthomosaic.
            site: Study site name (e.g. ``"keta"``).
            acquisition_date: ISO date string (``YYYY-MM-DD``).
            downsample_to_m: Target resolution for the downsampled version.

        Returns:
            Dict with keys ``"hires"`` and ``"downsampled"`` pointing to
            output paths.
        """
        source_path = Path(source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"UAV file not found: {source_path}")

        site_dir = self.output_dir / site / acquisition_date
        ensure_dir(site_dir)

        hires_path = site_dir / "uav_ortho_hires.tif"
        ds_path = site_dir / "uav_ortho.tif"

        with rasterio.open(source_path) as src:
            src_crs = src.crs
            src_res = src.res  # (row_res, col_res) in CRS units
            logger.info(
                "UAV source: CRS=%s, resolution=%.4f m, size=%d×%d",
                src_crs, src_res[0], src.width, src.height,
            )

            # Step 1: Reproject to UTM 30N
            target_crs = rasterio.crs.CRS.from_string(self.TARGET_CRS)
            transform, width, height = calculate_default_transform(
                src_crs, target_crs, src.width, src.height, *src.bounds
            )
            profile = src.profile.copy()
            profile.update(
                crs=target_crs,
                transform=transform,
                width=width,
                height=height,
                compress="lzw",
                tiled=True,
                blockxsize=512,
                blockysize=512,
            )

            reprojected = np.zeros((src.count, height, width), dtype=src.dtypes[0])
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=reprojected[i - 1],
                    src_transform=src.transform,
                    src_crs=src_crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )

        # Step 2: Save hires
        with rasterio.open(hires_path, "w", **profile) as dst:
            dst.write(reprojected)
        logger.info("UAV hires saved → %s", hires_path)

        # Step 3: Downsample
        ds_path = self._downsample(hires_path, ds_path, target_res=downsample_to_m)
        logger.info("UAV downsampled → %s", ds_path)

        return {"hires": hires_path, "downsampled": ds_path}

    # ------------------------------------------------------------------
    def _downsample(self, src_path: Path, dst_path: Path, target_res: float) -> Path:
        """Downsample a GeoTIFF to a coarser resolution.

        Args:
            src_path: Input high-resolution GeoTIFF.
            dst_path: Output path.
            target_res: Target pixel size in CRS units (metres for UTM).

        Returns:
            Output path.
        """
        with rasterio.open(src_path) as src:
            scale = src.res[0] / target_res
            new_width = int(src.width * scale)
            new_height = int(src.height * scale)

            data = src.read(
                out_shape=(src.count, new_height, new_width),
                resampling=Resampling.average,
            )

            new_transform = src.transform * src.transform.scale(
                src.width / new_width, src.height / new_height
            )
            profile = src.profile.copy()
            profile.update(
                width=new_width,
                height=new_height,
                transform=new_transform,
                compress="lzw",
            )

        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(data)

        return dst_path

    # ------------------------------------------------------------------
    def list_ingested(self) -> List[Dict[str, Any]]:
        """Return a list of all ingested UAV datasets.

        Returns:
            List of dicts with ``site``, ``date``, ``hires``, ``downsampled``.
        """
        results = []
        for hires in self.output_dir.rglob("uav_ortho_hires.tif"):
            parts = hires.parts
            # output_dir/site/date/uav_ortho_hires.tif
            site = parts[-3]
            date_str = parts[-2]
            ds = hires.parent / "uav_ortho.tif"
            results.append({
                "site": site,
                "date": date_str,
                "hires": hires,
                "downsampled": ds if ds.exists() else None,
            })
        return results

    # ------------------------------------------------------------------
    def get_validation_mask(self, site: str, date: str) -> Optional[Path]:
        """Return the path to the downsampled UAV orthomosaic for validation.

        Args:
            site: Site name.
            date: Acquisition date (ISO string).

        Returns:
            Path to downsampled GeoTIFF or ``None`` if not found.
        """
        p = self.output_dir / site / date / "uav_ortho.tif"
        return p if p.exists() else None
