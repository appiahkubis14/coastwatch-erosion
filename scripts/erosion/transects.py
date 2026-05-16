"""
DSAS-Inspired Shore-Normal Transects for Coastal Erosion Digital Twin.

Generates shore-perpendicular transects at regular spacing along a baseline,
then measures shoreline positions along each transect across time to build
the time series needed for erosion rate calculation.

Reference: Thieler et al. (2009) DSAS — Digital Shoreline Analysis System.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import (
    LineString,
    MultiLineString,
    Point,
    mapping,
    shape,
)
from shapely.ops import snap, split, unary_union

from scripts.utils import Config, get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Transect builder
# ---------------------------------------------------------------------------

class TransectBuilder:
    """Generate shore-normal transects at regular intervals along a baseline.

    The baseline is typically a smoothed historical mean shoreline or a
    slightly landward reference line. Transects extend seaward and landward.

    Parameters
    ----------
    cfg : Config
        Reads erosion.transect_spacing_m, erosion.transect_length_m,
        erosion.baseline_distance_m.
    baseline_geojson : Path
        GeoJSON file with the baseline LineString (projected CRS, e.g. EPSG:32630).
    output_dir : Path
    """

    def __init__(
        self,
        cfg: Config,
        baseline_geojson: Path,
        output_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.baseline_geojson = Path(baseline_geojson)
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        self.spacing_m: float = float(getattr(cfg.erosion, "transect_spacing_m", 50.0))
        self.length_m: float = float(getattr(cfg.erosion, "transect_length_m", 500.0))
        self.baseline_dist_m: float = float(getattr(cfg.erosion, "baseline_distance_m", 100.0))

        self._baseline = self._load_baseline()
        logger.info(
            "TransectBuilder — spacing=%.0f m, length=%.0f m, baseline_dist=%.0f m",
            self.spacing_m,
            self.length_m,
            self.baseline_dist_m,
        )

    # ------------------------------------------------------------------
    # Baseline loading
    # ------------------------------------------------------------------

    def _load_baseline(self) -> LineString:
        with open(self.baseline_geojson) as f:
            gj = json.load(f)
        geoms = []
        for feat in gj.get("features", []):
            geom = shape(feat["geometry"])
            if isinstance(geom, (LineString, MultiLineString)):
                geoms.append(geom)
        if not geoms:
            raise ValueError(f"No LineString features found in {self.baseline_geojson}")
        merged = unary_union(geoms)
        if isinstance(merged, MultiLineString):
            # Pick the longest segment
            merged = max(merged.geoms, key=lambda g: g.length)
        logger.info("Baseline loaded — length=%.0f m", merged.length)
        return merged

    # ------------------------------------------------------------------
    # Normal direction calculation
    # ------------------------------------------------------------------

    @staticmethod
    def _normal_at_fraction(line: LineString, frac: float) -> Tuple[float, float]:
        """Unit vector perpendicular to the line at parametric position frac."""
        total = line.length
        d = frac * total
        delta = min(1.0, total * 0.001)

        p1 = line.interpolate(max(0, d - delta))
        p2 = line.interpolate(min(total, d + delta))
        dx = p2.x - p1.x
        dy = p2.y - p1.y
        length = np.hypot(dx, dy)
        if length < 1e-10:
            return 0.0, 1.0
        # Perpendicular (rotate 90° counter-clockwise)
        nx = -dy / length
        ny = dx / length
        return nx, ny

    # ------------------------------------------------------------------
    # Transect generation
    # ------------------------------------------------------------------

    def build_transects(self) -> List[Dict]:
        """Generate transect dicts along the baseline.

        Returns
        -------
        List[Dict]
            Each dict: {id, geometry_proj (LineString in baseline CRS),
                        origin_x, origin_y, azimuth_deg}.
        """
        baseline = self._baseline
        total_length = baseline.length
        n_transects = max(1, int(total_length / self.spacing_m))

        transects = []
        for i in range(n_transects):
            frac = i / max(n_transects - 1, 1)
            # Landward origin (slightly behind baseline)
            origin = baseline.interpolate(frac, normalized=True)
            nx, ny = self._normal_at_fraction(baseline, frac)

            # Landward point (positive normal = ocean side, negative = land side)
            land_pt = Point(origin.x - nx * self.baseline_dist_m,
                            origin.y - ny * self.baseline_dist_m)
            ocean_pt = Point(origin.x + nx * (self.length_m - self.baseline_dist_m),
                             origin.y + ny * (self.length_m - self.baseline_dist_m))

            transect_line = LineString([land_pt, ocean_pt])
            azimuth = float(np.degrees(np.arctan2(nx, ny)) % 360)

            transects.append({
                "id": i,
                "geometry": transect_line,
                "origin_x": float(origin.x),
                "origin_y": float(origin.y),
                "azimuth_deg": azimuth,
            })

        logger.info("Built %d transects", len(transects))
        return transects

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def save_geojson(
        self,
        transects: List[Dict],
        output_path: Optional[Path] = None,
        reproject_to_wgs84: bool = True,
        src_epsg: int = 32630,
    ) -> Path:
        """Export transects to GeoJSON.

        Parameters
        ----------
        transects : List[Dict]
        output_path : Path, optional
        reproject_to_wgs84 : bool
        src_epsg : int

        Returns
        -------
        Path
        """
        out_path = output_path or self.output_dir / "transects.geojson"

        if reproject_to_wgs84 and src_epsg != 4326:
            from pyproj import Transformer
            transformer = Transformer.from_crs(src_epsg, 4326, always_xy=True)

            def _reproj(line: LineString) -> LineString:
                xs, ys = line.xy
                lons, lats = transformer.transform(xs, ys)
                return LineString(zip(lons, lats))
        else:
            def _reproj(line): return line

        features = []
        for t in transects:
            geom = _reproj(t["geometry"])
            features.append({
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": {
                    "id": t["id"],
                    "origin_x": t["origin_x"],
                    "origin_y": t["origin_y"],
                    "azimuth_deg": t["azimuth_deg"],
                    "length_m": round(t["geometry"].length, 2),
                },
            })

        geojson = {"type": "FeatureCollection", "features": features}
        with open(out_path, "w") as f:
            json.dump(geojson, f, indent=2)
        logger.info("Transects GeoJSON → %s (%d transects)", out_path, len(transects))
        return out_path


# ---------------------------------------------------------------------------
# Shoreline–Transect Intersection
# ---------------------------------------------------------------------------

class TransectIntersector:
    """Measure shoreline position along each transect for each time step.

    Parameters
    ----------
    transects : List[Dict]
        Output of ``TransectBuilder.build_transects()``.
    baseline_origin_x, baseline_origin_y : float
        A reference point on the baseline for distance calculation.
    """

    def __init__(
        self,
        transects: List[Dict],
    ) -> None:
        self.transects = transects
        logger.info("TransectIntersector — %d transects", len(transects))

    def intersect_shoreline(
        self,
        shoreline_lines: List[LineString],
        scene_date: str,
    ) -> List[Dict]:
        """Measure cross-shore position of shoreline on each transect.

        Parameters
        ----------
        shoreline_lines : List[LineString]
            Shoreline segments (same CRS as transects).
        scene_date : str
            ISO date string 'YYYY-MM-DD'.

        Returns
        -------
        List[Dict]
            Each entry: {transect_id, date, distance_m (from landward end),
                         x, y}.
        """
        if not shoreline_lines:
            return []

        shore_union = unary_union(shoreline_lines)
        results = []

        for t in self.transects:
            transect_line = t["geometry"]
            try:
                intersection = transect_line.intersection(shore_union)
            except Exception:
                continue

            if intersection.is_empty:
                continue

            # Pick the first intersection point (closest to ocean end)
            if hasattr(intersection, "geoms"):
                pts = [g for g in intersection.geoms if isinstance(g, Point)]
                if not pts:
                    continue
                # Choose closest to baseline origin
                pt = min(pts, key=lambda p: transect_line.project(p))
            elif isinstance(intersection, Point):
                pt = intersection
            else:
                continue

            # Distance from landward end of transect
            dist = transect_line.project(pt)
            results.append({
                "transect_id": t["id"],
                "date": scene_date,
                "distance_m": round(float(dist), 2),
                "x": round(float(pt.x), 4),
                "y": round(float(pt.y), 4),
            })

        return results

    def build_time_series(
        self,
        shoreline_geojson_paths: List[Path],
        output_path: Optional[Path] = None,
        src_epsg: int = 32630,
    ) -> List[Dict]:
        """Intersect all temporal shorelines with all transects.

        Parameters
        ----------
        shoreline_geojson_paths : List[Path]
            Sorted list of per-scene shoreline GeoJSON files.
        output_path : Path, optional
            Where to write the combined intersection CSV (JSON format).
        src_epsg : int
            CRS EPSG of transects and shorelines.

        Returns
        -------
        List[Dict]
            All intersection records.
        """
        all_records: List[Dict] = []

        for gj_path in sorted(shoreline_geojson_paths):
            with open(gj_path) as f:
                gj = json.load(f)

            lines = [shape(feat["geometry"]) for feat in gj.get("features", [])]
            # Get date from metadata or filename
            date_str = gj.get("metadata", {}).get("date") or gj_path.stem[:7].replace("_", "-")

            records = self.intersect_shoreline(lines, date_str)
            all_records.extend(records)
            logger.debug("Intersected %s → %d records", gj_path.name, len(records))

        logger.info("Time series built — %d intersection records", len(all_records))
        if output_path:
            with open(output_path, "w") as f:
                json.dump(all_records, f, indent=2)
            logger.info("Intersection records → %s", output_path)

        return all_records
