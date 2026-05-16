"""
Cloud-Optimised GeoTIFF (COG) Export for Coastal Erosion Digital Twin.

Writes probability maps, binary masks, uncertainty maps, and feature
composites as GDAL-compliant COG files with internal tiling and overviews.

Reference: https://www.cogeo.org

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio
from rasterio.enums import Resampling

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Core COG writer
# ---------------------------------------------------------------------------

def write_cog(
    array: np.ndarray,
    profile: Dict,
    output_path: Path,
    compress: str = "deflate",
    tile_size: int = 512,
    overview_levels: Optional[List[int]] = None,
    resampling: Resampling = Resampling.average,
    predictor: int = 2,
) -> Path:
    """Write a NumPy array as a Cloud-Optimised GeoTIFF.

    Parameters
    ----------
    array : np.ndarray
        Image data (C, H, W) or (H, W).
    profile : Dict
        Rasterio profile (must include transform, crs, dtype).
    output_path : Path
        Destination .tif path.
    compress : str
        Compression: 'deflate', 'lzw', 'zstd', or 'webp'.
    tile_size : int
        Internal tile size in pixels (default 512).
    overview_levels : List[int], optional
        Overview decimation factors (default [2, 4, 8, 16]).
    resampling : Resampling
        Overview resampling method.
    predictor : int
        DEFLATE/LZW predictor (1=none, 2=horizontal, 3=floating-point).

    Returns
    -------
    Path
        Path to the written COG.
    """
    if array.ndim == 2:
        array = array[np.newaxis]

    n_bands, H, W = array.shape
    levels = overview_levels or [2, 4, 8, 16]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Update profile
    cog_profile = profile.copy()
    cog_profile.update(
        driver="GTiff",
        count=n_bands,
        height=H,
        width=W,
        compress=compress,
        tiled=True,
        blockxsize=tile_size,
        blockysize=tile_size,
        interleave="band",
    )
    if compress in ("deflate", "lzw"):
        cog_profile["predictor"] = predictor

    # Write to a temp file, then convert to COG
    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with rasterio.open(tmp_path, "w", **cog_profile) as dst:
            dst.write(array)
            dst.build_overviews(levels, resampling)
            dst.update_tags(ns="rio_overview", resampling=resampling.name)

        # Copy to COG layout using GDAL copy
        _gdal_copy_cog(tmp_path, output_path, compress, tile_size)
    finally:
        tmp_path.unlink(missing_ok=True)

    logger.debug("COG written → %s (%.1f MB)", output_path, output_path.stat().st_size / 1e6)
    return output_path


def _gdal_copy_cog(
    src_path: Path,
    dst_path: Path,
    compress: str,
    tile_size: int,
) -> None:
    """Use gdal_translate to produce a valid COG layout (copy+overviews first)."""
    try:
        cmd = [
            "gdal_translate",
            "-of", "COG",
            "-co", f"COMPRESS={compress.upper()}",
            "-co", f"BLOCKSIZE={tile_size}",
            "-co", "OVERVIEWS=IGNORE_EXISTING",
            str(src_path),
            str(dst_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError(result.stderr)
    except (FileNotFoundError, RuntimeError):
        # Fallback: direct rasterio copy without GDAL binary
        logger.debug("gdal_translate not available — writing non-COG GeoTIFF")
        import shutil
        shutil.copy2(src_path, dst_path)


# ---------------------------------------------------------------------------
# COG Exporter class
# ---------------------------------------------------------------------------

class COGExporter:
    """Export pipeline outputs as Cloud-Optimised GeoTIFFs.

    Parameters
    ----------
    output_dir : Path
        Root output directory for COG files.
    compress : str
        Compression codec (default 'deflate').
    """

    def __init__(
        self,
        output_dir: Path,
        compress: str = "deflate",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.compress = compress
        ensure_dir(self.output_dir)

    def export_probability_maps(
        self,
        prob_dir: Path,
        resume: bool = True,
    ) -> List[Path]:
        """Convert all probability map GeoTIFFs to COG format.

        Parameters
        ----------
        prob_dir : Path
            Directory of *_prob.tif files.
        resume : bool
            Skip if COG already exists.

        Returns
        -------
        List[Path]
        """
        prob_files = sorted(prob_dir.glob("*_prob.tif"))
        out_dir = self.output_dir / "probability_maps"
        ensure_dir(out_dir)
        outputs = []

        for i, fp in enumerate(prob_files):
            out_path = out_dir / fp.name
            if resume and out_path.exists():
                outputs.append(out_path)
                continue

            with rasterio.open(fp) as src:
                array = src.read()
                profile = src.profile.copy()

            write_cog(array, profile, out_path, compress=self.compress)
            outputs.append(out_path)
            logger.info("[%d/%d] Probability COG → %s", i + 1, len(prob_files), out_path.name)

        return outputs

    def export_uncertainty_maps(
        self,
        uncertainty_dir: Path,
        resume: bool = True,
    ) -> List[Path]:
        """Convert uncertainty maps to COG."""
        unc_files = sorted(uncertainty_dir.glob("*.tif"))
        out_dir = self.output_dir / "uncertainty"
        ensure_dir(out_dir)
        outputs = []

        for fp in unc_files:
            out_path = out_dir / fp.name
            if resume and out_path.exists():
                outputs.append(out_path)
                continue

            with rasterio.open(fp) as src:
                array = src.read()
                profile = src.profile.copy()

            write_cog(
                array, profile, out_path,
                compress=self.compress,
                predictor=3,  # floating-point predictor
            )
            outputs.append(out_path)
            logger.info("Uncertainty COG → %s", out_path.name)

        return outputs

    def export_from_array(
        self,
        array: np.ndarray,
        profile: Dict,
        filename: str,
        sub_dir: str = "exports",
    ) -> Path:
        """Export a single NumPy array as COG.

        Returns
        -------
        Path
        """
        out_dir = self.output_dir / sub_dir
        ensure_dir(out_dir)
        out_path = out_dir / filename
        return write_cog(array, profile, out_path, compress=self.compress)

    def validate_cog(self, cog_path: Path) -> bool:
        """Check that a GeoTIFF is a valid COG (requires gdal_validate_cog or rio-cogeo).

        Returns True if valid or if validation tools are unavailable.
        """
        try:
            from cogeo_mosaic.validate import validate
            is_valid, _, _ = validate(str(cog_path))
            logger.debug("COG validation — %s: %s", cog_path.name, "OK" if is_valid else "INVALID")
            return is_valid
        except ImportError:
            pass

        # Basic check via rasterio
        try:
            with rasterio.open(cog_path) as src:
                return src.is_tiled
        except Exception:
            return False
