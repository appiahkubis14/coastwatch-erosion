"""
STAC 1.0 Catalog Builder for Coastal Erosion Digital Twin.

Generates a SpatioTemporal Asset Catalog (STAC) conforming to the
STAC 1.0.0 specification, organising probability maps, shoreline GeoJSONs,
COG GeoTIFFs, and erosion rate files for discovery on Copernicus DIAS.

Reference: https://stacspec.org/en/about/stac-spec/

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import rasterio

from scripts.utils import Config, get_logger, ensure_dir

logger = get_logger(__name__)

STAC_VERSION = "1.0.0"
STAC_EXTENSIONS = [
    "https://stac-extensions.github.io/eo/v1.0.0/schema.json",
    "https://stac-extensions.github.io/projection/v1.0.0/schema.json",
    "https://stac-extensions.github.io/scientific/v1.0.0/schema.json",
]


# ---------------------------------------------------------------------------
# Bounding Box
# ---------------------------------------------------------------------------

def raster_bbox_wgs84(raster_path: Path) -> List[float]:
    """Return [west, south, east, north] in WGS84 from a GeoTIFF."""
    try:
        from pyproj import Transformer
        with rasterio.open(raster_path) as src:
            bounds = src.bounds
            epsg = src.crs.to_epsg() or 4326
        if epsg != 4326:
            t = Transformer.from_crs(epsg, 4326, always_xy=True)
            west, south = t.transform(bounds.left, bounds.bottom)
            east, north = t.transform(bounds.right, bounds.top)
        else:
            west, south, east, north = bounds.left, bounds.bottom, bounds.right, bounds.top
        return [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]
    except Exception:
        return [-3.2, 4.5, 1.2, 6.5]  # fallback: Ghana coast


def bbox_to_geometry(bbox: List[float]) -> Dict:
    """Convert [west, south, east, north] to GeoJSON Polygon."""
    w, s, e, n = bbox
    return {
        "type": "Polygon",
        "coordinates": [[
            [w, s], [e, s], [e, n], [w, n], [w, s],
        ]],
    }


# ---------------------------------------------------------------------------
# STAC Item builder
# ---------------------------------------------------------------------------

def build_stac_item(
    item_id: str,
    bbox: List[float],
    datetime_str: str,
    assets: Dict[str, Dict],
    properties: Optional[Dict] = None,
    collection_id: str = "coastal-erosion-digital-twin",
) -> Dict:
    """Build a STAC 1.0 Item dict.

    Parameters
    ----------
    item_id : str
    bbox : List[float]
        [west, south, east, north] WGS84.
    datetime_str : str
        ISO 8601 UTC datetime string.
    assets : Dict[str, Dict]
        STAC assets dict {asset_key: {href, type, title, roles}}.
    properties : Dict, optional
        Extra item properties.
    collection_id : str

    Returns
    -------
    Dict
        STAC Item.
    """
    props = {
        "datetime": datetime_str,
        "created": datetime.now(timezone.utc).isoformat(),
        "platform": "multi-sensor",
        "instruments": ["Sentinel-1 SAR", "Sentinel-2 MSI", "Landsat-8/9 OLI"],
        "constellation": "Copernicus",
        "mission": "Coastal Erosion Digital Twin — West Africa",
        "processing:level": "L4",
    }
    if properties:
        props.update(properties)

    return {
        "type": "Feature",
        "stac_version": STAC_VERSION,
        "stac_extensions": STAC_EXTENSIONS,
        "id": item_id,
        "geometry": bbox_to_geometry(bbox),
        "bbox": bbox,
        "properties": props,
        "links": [
            {
                "rel": "collection",
                "href": f"./collection.json",
                "type": "application/json",
            }
        ],
        "assets": assets,
        "collection": collection_id,
    }


# ---------------------------------------------------------------------------
# Asset builders
# ---------------------------------------------------------------------------

def asset_cog(href: str, title: str, description: str = "") -> Dict:
    return {
        "href": href,
        "type": "image/tiff; application=geotiff; profile=cloud-optimized",
        "title": title,
        "description": description,
        "roles": ["data"],
    }


def asset_geojson(href: str, title: str) -> Dict:
    return {
        "href": href,
        "type": "application/geo+json",
        "title": title,
        "roles": ["data"],
    }


def asset_csv(href: str, title: str) -> Dict:
    return {
        "href": href,
        "type": "text/csv",
        "title": title,
        "roles": ["data"],
    }


def asset_thumbnail(href: str) -> Dict:
    return {
        "href": href,
        "type": "image/png",
        "title": "Thumbnail",
        "roles": ["thumbnail"],
    }


# ---------------------------------------------------------------------------
# STAC Collection
# ---------------------------------------------------------------------------

def build_collection(
    collection_id: str,
    extent_bbox: List[float],
    temporal_range: Tuple[str, str],
    description: str,
    links: Optional[List[Dict]] = None,
) -> Dict:
    """Build a STAC Collection."""
    return {
        "type": "Collection",
        "id": collection_id,
        "stac_version": STAC_VERSION,
        "stac_extensions": STAC_EXTENSIONS,
        "description": description,
        "license": "MIT",
        "extent": {
            "spatial": {"bbox": [extent_bbox]},
            "temporal": {"interval": [list(temporal_range)]},
        },
        "links": links or [],
        "providers": [
            {
                "name": "Samuel Appiah Kubi / Paris Lodron University Salzburg",
                "roles": ["producer", "processor"],
                "url": "https://github.com/appiahkubis14/coastal-erosion-digital-twin",
            },
            {
                "name": "ESA Copernicus",
                "roles": ["licensor"],
                "url": "https://www.copernicus.eu",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Catalog Builder
# ---------------------------------------------------------------------------

class STACCatalogBuilder:
    """Build and write a STAC 1.0 catalog for the pipeline outputs.

    Parameters
    ----------
    cfg : Config
    output_dir : Path
        Root STAC output directory (e.g. data/outputs/stac/).
    base_url : str
        Public base URL for STAC hrefs (use './' for local catalogs).
    """

    COLLECTION_ID = "coastal-erosion-digital-twin"

    def __init__(
        self,
        cfg: Config,
        output_dir: Path,
        base_url: str = "./",
    ) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.base_url = base_url.rstrip("/") + "/"
        ensure_dir(self.output_dir)
        self._items: List[Dict] = []

    # ------------------------------------------------------------------
    # Item creation helpers
    # ------------------------------------------------------------------

    def add_probability_map(
        self,
        prob_path: Path,
        scene_date: str,
        binary_path: Optional[Path] = None,
    ) -> None:
        """Add a probability map COG as a STAC item."""
        bbox = raster_bbox_wgs84(prob_path)
        item_id = f"prob_{scene_date.replace('-', '')}"
        assets = {
            "probability_map": asset_cog(
                self._href(prob_path),
                "Shoreline Probability Map",
                "Pixel-wise probability that the pixel is water/shoreline (float32, 0-1).",
            )
        }
        if binary_path and binary_path.exists():
            assets["binary_mask"] = asset_cog(
                self._href(binary_path),
                "Binary Shoreline Mask",
                "Thresholded binary water/land mask (uint8, 0=land, 1=water).",
            )

        item = build_stac_item(
            item_id=item_id,
            bbox=bbox,
            datetime_str=f"{scene_date}T00:00:00Z",
            assets=assets,
            properties={
                "scene_date": scene_date,
                "product_type": "shoreline_probability",
                "threshold": float(getattr(self.cfg.inference, "threshold", 0.5)),
            },
        )
        self._items.append(item)

    def add_shoreline_geojson(
        self,
        geojson_path: Path,
        scene_date: str,
    ) -> None:
        """Add a shoreline GeoJSON as a STAC item."""
        # Approximate bbox from the Ghana coast
        bbox = [-3.2, 4.5, 1.2, 6.5]
        item_id = f"shoreline_{scene_date.replace('-', '')}"
        item = build_stac_item(
            item_id=item_id,
            bbox=bbox,
            datetime_str=f"{scene_date}T00:00:00Z",
            assets={
                "shoreline": asset_geojson(
                    self._href(geojson_path),
                    "Extracted Shoreline",
                )
            },
            properties={"scene_date": scene_date, "product_type": "shoreline_vector"},
        )
        self._items.append(item)

    def add_erosion_rates(
        self,
        csv_path: Optional[Path] = None,
        geojson_path: Optional[Path] = None,
        transects_geojson: Optional[Path] = None,
    ) -> None:
        """Add erosion rate outputs as a single STAC item."""
        bbox = [-3.2, 4.5, 1.2, 6.5]
        now = datetime.now(timezone.utc).isoformat()
        assets = {}
        if csv_path and csv_path.exists():
            assets["erosion_rates_csv"] = asset_csv(self._href(csv_path), "Erosion Rates CSV")
        if geojson_path and geojson_path.exists():
            assets["erosion_rates_geojson"] = asset_geojson(self._href(geojson_path), "Erosion Rates GeoJSON")
        if transects_geojson and transects_geojson.exists():
            assets["transects"] = asset_geojson(self._href(transects_geojson), "Shore-Normal Transects")

        item = build_stac_item(
            item_id="erosion_rates",
            bbox=bbox,
            datetime_str=now,
            assets=assets,
            properties={"product_type": "erosion_rates"},
        )
        self._items.append(item)

    def add_forecasts(
        self,
        csv_path: Optional[Path] = None,
        geojson_path: Optional[Path] = None,
        uncertainty_paths: Optional[List[Path]] = None,
    ) -> None:
        """Add forecast outputs as a STAC item."""
        bbox = [-3.2, 4.5, 1.2, 6.5]
        now = datetime.now(timezone.utc).isoformat()
        assets = {}
        if csv_path and csv_path.exists():
            assets["forecasts_csv"] = asset_csv(self._href(csv_path), "Shoreline Forecasts CSV")
        if geojson_path and geojson_path.exists():
            assets["forecasts_geojson"] = asset_geojson(self._href(geojson_path), "Shoreline Forecasts GeoJSON")
        if uncertainty_paths:
            for i, up in enumerate(uncertainty_paths):
                if up and up.exists():
                    assets[f"uncertainty_{i}"] = asset_cog(self._href(up), f"Uncertainty Map {up.stem}")

        item = build_stac_item(
            item_id="forecasts",
            bbox=bbox,
            datetime_str=now,
            assets=assets,
            properties={"product_type": "shoreline_forecast"},
        )
        self._items.append(item)

    # ------------------------------------------------------------------
    # Write catalog
    # ------------------------------------------------------------------

    def write(self) -> Path:
        """Write the complete STAC catalog to disk.

        Returns
        -------
        Path
            Path to the root catalog.json.
        """
        # Write each item
        item_links = []
        for item in self._items:
            item_path = self.output_dir / f"{item['id']}.json"
            with open(item_path, "w") as f:
                json.dump(item, f, indent=2)
            item_links.append({
                "rel": "item",
                "href": f"./{item['id']}.json",
                "type": "application/geo+json",
                "title": item["id"],
            })

        # Write collection
        collection = build_collection(
            collection_id=self.COLLECTION_ID,
            extent_bbox=[-3.2, 4.5, 1.2, 6.5],
            temporal_range=("2015-01-01T00:00:00Z", None),
            description=(
                "Coastal Erosion Digital Twin — Multi-temporal shoreline detection, "
                "erosion rate quantification, and Bayesian LSTM forecasting for "
                "West African coastlines (Ghana, Côte d'Ivoire, Togo, Benin). "
                "ESA Copernicus Masters in Digital Earth portfolio project."
            ),
            links=item_links + [{"rel": "root", "href": "./catalog.json", "type": "application/json"}],
        )
        collection_path = self.output_dir / "collection.json"
        with open(collection_path, "w") as f:
            json.dump(collection, f, indent=2)

        # Root catalog
        catalog = {
            "type": "Catalog",
            "id": "coastal-erosion-digital-twin-catalog",
            "stac_version": STAC_VERSION,
            "description": "Coastal Erosion Digital Twin — Root STAC Catalog",
            "links": [
                {"rel": "root", "href": "./catalog.json", "type": "application/json"},
                {
                    "rel": "child",
                    "href": "./collection.json",
                    "type": "application/json",
                    "title": self.COLLECTION_ID,
                },
            ] + item_links,
        }
        catalog_path = self.output_dir / "catalog.json"
        with open(catalog_path, "w") as f:
            json.dump(catalog, f, indent=2)

        logger.info(
            "STAC catalog written → %s (%d items, %d collection)",
            catalog_path,
            len(self._items),
            1,
        )
        return catalog_path

    def _href(self, path: Path) -> str:
        """Convert an absolute path to a relative STAC href."""
        try:
            rel = path.relative_to(self.output_dir.parent)
            return f"./{rel.as_posix()}"
        except ValueError:
            return str(path)
