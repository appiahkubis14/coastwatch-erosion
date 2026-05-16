"""
GeoJSON Export for Coastal Erosion Digital Twin.

Exports shoreline polygons, erosion transects, and site-level summaries
to GeoJSON with rich attribute tables compatible with GIS platforms
and Copernicus DIAS data portals.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, mapping, shape
from shapely.ops import unary_union

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# GeoJSON helpers
# ---------------------------------------------------------------------------

def _nan_to_none(obj):
    """Recursively replace NaN/Inf with None for JSON serialisation."""
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return round(obj, 6)
    if isinstance(obj, (np.float32, np.float64)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


def write_geojson(features: List[Dict], output_path: Path, metadata: Optional[Dict] = None) -> Path:
    """Write a GeoJSON FeatureCollection to disk.

    Parameters
    ----------
    features : List[Dict]
        List of GeoJSON Feature dicts.
    output_path : Path
    metadata : Dict, optional
        Extra top-level metadata fields.

    Returns
    -------
    Path
    """
    fc = {
        "type": "FeatureCollection",
        "features": _nan_to_none(features),
    }
    if metadata:
        fc["metadata"] = _nan_to_none(metadata)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(fc, f, indent=2)
    logger.info("GeoJSON → %s (%d features)", output_path, len(features))
    return output_path


# ---------------------------------------------------------------------------
# Shoreline polygon exporter
# ---------------------------------------------------------------------------

class ShorelineGeoJSONExporter:
    """Export multi-temporal shorelines as WGS84 GeoJSON.

    Parameters
    ----------
    output_dir : Path
    src_epsg : int
        CRS of the input shoreline geometries.
    """

    def __init__(self, output_dir: Path, src_epsg: int = 32630) -> None:
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)
        self.src_epsg = src_epsg

        if src_epsg != 4326:
            from pyproj import Transformer
            self._transformer = Transformer.from_crs(src_epsg, 4326, always_xy=True)
        else:
            self._transformer = None

    def _to_wgs84(self, geom):
        if self._transformer is None:
            return geom
        from pyproj import Transformer
        if isinstance(geom, LineString):
            xs, ys = geom.xy
            lons, lats = self._transformer.transform(xs, ys)
            return LineString(zip(lons, lats))
        if isinstance(geom, MultiLineString):
            return MultiLineString([self._to_wgs84(g) for g in geom.geoms])
        return geom

    def export_scene(
        self,
        lines: List[LineString],
        scene_date: Optional[Union[str, date]] = None,
        attributes: Optional[Dict] = None,
        filename: Optional[str] = None,
    ) -> Path:
        """Export a single scene's shorelines.

        Parameters
        ----------
        lines : List[LineString]
            Shoreline segments (projected CRS).
        scene_date : str | date, optional
        attributes : Dict, optional
            Extra attributes added to every Feature.
        filename : str, optional

        Returns
        -------
        Path
        """
        date_str = str(scene_date) if scene_date else "unknown"
        out_name = filename or f"shoreline_{date_str.replace('-', '')}.geojson"

        features = []
        for i, line in enumerate(lines):
            wgs_line = self._to_wgs84(line)
            props = {
                "id": i,
                "date": date_str,
                "length_m": round(line.length, 2),
                "src_crs": self.src_epsg,
            }
            if attributes:
                props.update(attributes)
            features.append({
                "type": "Feature",
                "geometry": mapping(wgs_line),
                "properties": props,
            })

        return write_geojson(
            features,
            self.output_dir / out_name,
            metadata={"date": date_str, "n_segments": len(features)},
        )

    def export_all_scenes(
        self,
        shoreline_dir: Path,
    ) -> Path:
        """Merge all per-scene GeoJSON files into one multi-temporal GeoJSON.

        Returns
        -------
        Path
            Path to the merged output.
        """
        scene_files = sorted(shoreline_dir.glob("*_shoreline.geojson"))
        all_features: List[Dict] = []

        for sf in scene_files:
            with open(sf) as f:
                gj = json.load(f)
            all_features.extend(gj.get("features", []))

        dates = [f["properties"].get("date", "unknown") for f in all_features]
        metadata = {
            "n_scenes": len(scene_files),
            "n_segments": len(all_features),
            "date_range": [min(dates), max(dates)] if dates else [],
        }
        merged_path = self.output_dir / "shorelines_all_dates.geojson"
        return write_geojson(all_features, merged_path, metadata=metadata)


# ---------------------------------------------------------------------------
# Erosion rate GeoJSON
# ---------------------------------------------------------------------------

class ErosionRateGeoJSONExporter:
    """Export per-transect erosion rates as GeoJSON point/line features.

    Parameters
    ----------
    transect_records : List[Dict]
        Must include id, origin_x, origin_y (projected).
    output_dir : Path
    src_epsg : int
    """

    def __init__(
        self,
        transect_records: List[Dict],
        output_dir: Path,
        src_epsg: int = 32630,
    ) -> None:
        self.transect_records = transect_records
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)
        self.src_epsg = src_epsg

        self._id_to_record = {r["id"]: r for r in transect_records}

        if src_epsg != 4326:
            from pyproj import Transformer
            self._transformer = Transformer.from_crs(src_epsg, 4326, always_xy=True)
        else:
            self._transformer = None

    def _project_point(self, x: float, y: float):
        if self._transformer is None:
            return x, y
        return self._transformer.transform(x, y)

    def export_rates(
        self,
        rate_records: List[Dict],
        filename: str = "erosion_rates.geojson",
    ) -> Path:
        """Export erosion rates as GeoJSON Point features.

        Each feature is positioned at the transect origin with rate attributes.
        """
        features = []
        for rate in rate_records:
            tid = rate.get("transect_id")
            trec = self._id_to_record.get(tid, {})
            ox = trec.get("origin_x", 0.0)
            oy = trec.get("origin_y", 0.0)
            lon, lat = self._project_point(ox, oy)

            props = {
                "transect_id": tid,
                "lrr_m_yr": rate.get("lrr"),
                "lrr_unc_m_yr": rate.get("lrr_unc"),
                "epr_m_yr": rate.get("epr"),
                "r2": rate.get("r2"),
                "n_obs": rate.get("n_obs"),
                "year_span": rate.get("year_span"),
                "trend": rate.get("trend"),
                "status": rate.get("status"),
                "azimuth_deg": trec.get("azimuth_deg"),
            }
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": props,
            })

        n_eroding = sum(1 for f in features if f["properties"].get("trend") == "eroding")
        metadata = {
            "n_transects": len(features),
            "n_eroding": n_eroding,
            "n_accreting": sum(1 for f in features if f["properties"].get("trend") == "accreting"),
        }
        return write_geojson(features, self.output_dir / filename, metadata=metadata)

    def export_forecast_geojson(
        self,
        forecasts: List[Dict],
        horizon_months: List[int] = None,
        filename: str = "forecasts.geojson",
    ) -> Path:
        """Export Bayesian LSTM forecasts as GeoJSON Point features."""
        horizons = horizon_months or [1, 3, 6]
        features = []

        for fc in forecasts:
            tid = fc.get("transect_id")
            trec = self._id_to_record.get(tid, {})
            ox = trec.get("origin_x", 0.0)
            oy = trec.get("origin_y", 0.0)
            lon, lat = self._project_point(ox, oy)

            props = {"transect_id": tid}
            means = fc.get("mean", [])
            stds = fc.get("std", fc.get("total_std", []))
            l90 = fc.get("lower_90", [])
            u90 = fc.get("upper_90", [])

            for hi, h in enumerate(horizons):
                if hi < len(means):
                    props[f"forecast_{h}mo_m"] = round(float(means[hi]), 2)
                if hi < len(stds):
                    props[f"forecast_{h}mo_std_m"] = round(float(stds[hi]), 2)
                if hi < len(l90):
                    props[f"forecast_{h}mo_lower90"] = round(float(l90[hi]), 2)
                if hi < len(u90):
                    props[f"forecast_{h}mo_upper90"] = round(float(u90[hi]), 2)

            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": props,
            })

        return write_geojson(features, self.output_dir / filename,
                             metadata={"n_transects": len(features), "horizons_months": horizons})
