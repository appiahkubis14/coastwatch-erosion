"""
Shoreline Extraction from Probability Maps.

Uses the marching squares algorithm (skimage.measure.find_contours) to
extract vector shorelines from binary/probability maps, then converts
pixel coordinates to geographic coordinates and exports GeoJSON.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import xy
from shapely.geometry import LineString, MultiLineString, mapping
from shapely.ops import unary_union
from skimage.measure import find_contours

from scripts.utils import Config, get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pixel contour → geographic line
# ---------------------------------------------------------------------------

def contours_to_geographic(
    contours: list,
    transform: rasterio.Affine,
    crs_epsg: int = 32630,
    min_length_m: float = 100.0,
    simplify_tolerance_m: float = 5.0,
) -> List[LineString]:
    """Convert pixel-space marching-squares contours to geographic LineStrings.

    Parameters
    ----------
    contours : list of np.ndarray
        Contours from ``skimage.measure.find_contours``, each (N, 2) in (row, col).
    transform : rasterio.Affine
        Affine transform of the source raster.
    crs_epsg : int
        EPSG code of the raster CRS (for length filtering).
    min_length_m : float
        Discard line segments shorter than this (metres).
    simplify_tolerance_m : float
        Douglas-Peucker simplification tolerance (metres).

    Returns
    -------
    List[LineString]
        Geographic LineString objects.
    """
    from pyproj import Transformer

    lines = []
    for contour in contours:
        # contour: (N, 2) — rows then cols
        rows, cols = contour[:, 0], contour[:, 1]
        # Pixel centres → projected coordinates
        xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
        if len(xs) < 2:
            continue
        line = LineString(zip(xs, ys))

        # Simplify
        if simplify_tolerance_m > 0:
            line = line.simplify(simplify_tolerance_m, preserve_topology=False)

        if line.is_empty or line.length < min_length_m:
            continue
        lines.append(line)

    return lines


# ---------------------------------------------------------------------------
# Shoreline Extractor
# ---------------------------------------------------------------------------

class ShorelineExtractor:
    """Extract shoreline vectors from probability/binary maps.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (reads inference.threshold,
        inference.min_shoreline_length_m).
    output_dir : Path
        Directory for output GeoJSON files.
    """

    def __init__(self, cfg: Config, output_dir: Path) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        self.threshold: float = float(getattr(cfg.inference, "threshold", 0.5))
        self.min_length_m: float = float(getattr(cfg.inference, "min_shoreline_length_m", 100.0))
        self.simplify_m: float = 5.0

        logger.info(
            "ShorelineExtractor — threshold=%.2f, min_length=%.0f m",
            self.threshold,
            self.min_length_m,
        )

    # ------------------------------------------------------------------
    # Core extraction
    # ------------------------------------------------------------------

    def extract_from_array(
        self,
        prob_map: np.ndarray,
        transform: rasterio.Affine,
        crs_epsg: int = 32630,
        level: Optional[float] = None,
    ) -> List[LineString]:
        """Extract shoreline from a probability map array.

        Parameters
        ----------
        prob_map : np.ndarray
            2-D float32 probability map (H, W).
        transform : rasterio.Affine
        crs_epsg : int
        level : float, optional
            Iso-contour level (default: self.threshold).

        Returns
        -------
        List[LineString]
            Geographic shoreline segments.
        """
        lvl = level if level is not None else self.threshold
        contours = find_contours(prob_map, level=lvl)
        lines = contours_to_geographic(
            contours,
            transform=transform,
            crs_epsg=crs_epsg,
            min_length_m=self.min_length_m,
            simplify_tolerance_m=self.simplify_m,
        )
        logger.debug("Marching squares → %d raw contours → %d valid lines", len(contours), len(lines))
        return lines

    def extract_from_file(
        self,
        prob_path: Path,
        scene_date: Optional[date] = None,
    ) -> Tuple[List[LineString], Dict]:
        """Extract shoreline from a probability GeoTIFF.

        Returns
        -------
        (lines, metadata) : Tuple
        """
        with rasterio.open(prob_path) as src:
            prob = src.read(1).astype(np.float32)
            transform = src.transform
            crs = src.crs
            crs_epsg = crs.to_epsg() or 32630

        lines = self.extract_from_array(prob, transform, crs_epsg)
        metadata = {
            "source": str(prob_path),
            "date": str(scene_date) if scene_date else None,
            "n_segments": len(lines),
            "threshold": self.threshold,
            "crs_epsg": crs_epsg,
        }
        return lines, metadata

    # ------------------------------------------------------------------
    # GeoJSON export
    # ------------------------------------------------------------------

    def _lines_to_geojson(
        self,
        lines: List[LineString],
        metadata: Dict,
        crs_epsg: int,
        reproject_to_wgs84: bool = True,
    ) -> Dict:
        """Assemble a GeoJSON FeatureCollection from LineStrings."""
        from pyproj import Transformer

        if reproject_to_wgs84 and crs_epsg != 4326:
            transformer = Transformer.from_crs(crs_epsg, 4326, always_xy=True)

            def _reproject(line: LineString) -> LineString:
                xs, ys = line.xy
                lons, lats = transformer.transform(xs, ys)
                return LineString(zip(lons, lats))

            lines = [_reproject(l) for l in lines]
            crs_out = 4326
        else:
            crs_out = crs_epsg

        features = []
        for i, line in enumerate(lines):
            features.append({
                "type": "Feature",
                "geometry": mapping(line),
                "properties": {
                    "id": i,
                    "length_m": round(line.length, 2),
                    "date": metadata.get("date"),
                    "source": metadata.get("source", ""),
                    "threshold": metadata.get("threshold"),
                },
            })

        return {
            "type": "FeatureCollection",
            "crs": {"type": "EPSG", "properties": {"code": crs_out}},
            "metadata": metadata,
            "features": features,
        }

    def save_geojson(
        self,
        lines: List[LineString],
        metadata: Dict,
        output_path: Path,
        crs_epsg: int = 32630,
    ) -> Path:
        """Write shoreline GeoJSON to disk.

        Returns
        -------
        Path
            Path to the written GeoJSON file.
        """
        geojson = self._lines_to_geojson(lines, metadata, crs_epsg)
        with open(output_path, "w") as f:
            json.dump(geojson, f, indent=2)
        logger.info("Shoreline GeoJSON → %s (%d segments)", output_path, len(lines))
        return output_path

    # ------------------------------------------------------------------
    # Batch extraction
    # ------------------------------------------------------------------

    def extract_directory(
        self,
        prob_dir: Path,
        resume: bool = True,
    ) -> List[Path]:
        """Extract shorelines from all probability maps in a directory.

        Parameters
        ----------
        prob_dir : Path
            Directory of *_prob.tif files.
        resume : bool
            Skip existing GeoJSON files.

        Returns
        -------
        List[Path]
            Paths to written GeoJSON files.
        """
        prob_files = sorted(prob_dir.glob("*_prob.tif"))
        output_paths = []

        for i, pp in enumerate(prob_files):
            stem = pp.stem.replace("_prob", "")
            out_path = self.output_dir / f"{stem}_shoreline.geojson"

            if resume and out_path.exists():
                logger.info("[%d/%d] Skipping (exists): %s", i + 1, len(prob_files), stem)
                output_paths.append(out_path)
                continue

            # Parse date from stem (YYYYMM)
            try:
                scene_date = date(int(stem[:4]), int(stem[4:6]), 1)
            except (ValueError, IndexError):
                scene_date = None

            lines, metadata = self.extract_from_file(pp, scene_date)
            with rasterio.open(pp) as src:
                crs_epsg = src.crs.to_epsg() or 32630

            self.save_geojson(lines, metadata, out_path, crs_epsg)
            output_paths.append(out_path)
            logger.info("[%d/%d] %s → %d segments", i + 1, len(prob_files), stem, len(lines))

        logger.info("Shoreline extraction complete — %d files", len(output_paths))
        return output_paths

    # ------------------------------------------------------------------
    # Multi-date merged shoreline
    # ------------------------------------------------------------------

    def merge_shorelines(
        self,
        geojson_paths: List[Path],
        output_path: Path,
    ) -> Path:
        """Merge all temporal shorelines into a single GeoJSON with date attribute.

        Parameters
        ----------
        geojson_paths : List[Path]
            Individual shoreline GeoJSON files.
        output_path : Path
            Merged output path.

        Returns
        -------
        Path
        """
        all_features = []
        for gj_path in geojson_paths:
            with open(gj_path) as f:
                gj = json.load(f)
            all_features.extend(gj.get("features", []))

        merged = {
            "type": "FeatureCollection",
            "features": all_features,
            "metadata": {
                "n_scenes": len(geojson_paths),
                "n_segments": len(all_features),
            },
        }
        with open(output_path, "w") as f:
            json.dump(merged, f, indent=2)
        logger.info("Merged shorelines → %s (%d segments)", output_path, len(all_features))
        return output_path
