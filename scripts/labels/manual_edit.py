"""
Manual Label Editing Integration for Coastal Erosion Digital Twin.

Provides utilities for exporting auto-generated labels to QGIS-compatible
formats, and importing manually corrected labels back into the pipeline.
Also supports burn-in of hand-digitised shoreline vectors into raster labels.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import shape, mapping

from scripts.utils import Config, get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Export for QGIS review
# ---------------------------------------------------------------------------

class QGISExporter:
    """Export labels and feature composites for manual review in QGIS.

    Creates a QGIS project skeleton: copies label GeoTIFFs and the
    corresponding NDWI composite into a review folder so the annotator
    can toggle between them.

    Parameters
    ----------
    labels_dir : Path
        Directory of auto-generated *_label.tif files.
    features_dir : Path
        Directory of *_features.tif files.
    review_dir : Path
        Output directory for the QGIS review package.
    """

    def __init__(
        self,
        labels_dir: Path,
        features_dir: Path,
        review_dir: Path,
    ) -> None:
        self.labels_dir = Path(labels_dir)
        self.features_dir = Path(features_dir)
        self.review_dir = Path(review_dir)
        ensure_dir(self.review_dir / "labels")
        ensure_dir(self.review_dir / "features")

    def export_all(self, n_samples: Optional[int] = None) -> List[Path]:
        """Copy labels and single-band NDWI GeoTIFFs to review_dir.

        Parameters
        ----------
        n_samples : int, optional
            Limit to the first N scenes.

        Returns
        -------
        List[Path]
            Paths to exported label files in the review directory.
        """
        label_files = sorted(self.labels_dir.glob("*_label.tif"))
        if n_samples:
            label_files = label_files[:n_samples]

        exported = []
        for lp in label_files:
            stem = lp.stem.replace("_label", "")
            fp = self.features_dir / f"{stem}_features.tif"

            # Copy label
            dest_label = self.review_dir / "labels" / lp.name
            shutil.copy2(lp, dest_label)

            # Extract NDWI band (band 1) from feature stack
            if fp.exists():
                self._extract_band(fp, 1, self.review_dir / "features" / f"{stem}_ndwi.tif")

            exported.append(dest_label)
            logger.debug("Exported %s for QGIS review", stem)

        # Write QGIS stylesheet hint
        self._write_qml_hint()
        logger.info("Exported %d scenes to %s", len(exported), self.review_dir)
        return exported

    @staticmethod
    def _extract_band(feature_path: Path, band_idx: int, out_path: Path) -> None:
        """Write a single band from a multi-band GeoTIFF."""
        with rasterio.open(feature_path) as src:
            data = src.read(band_idx)
            profile = src.profile.copy()
        profile.update(count=1, compress="lzw")
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data[np.newaxis, :, :])

    def _write_qml_hint(self) -> None:
        """Write a README with QGIS styling instructions."""
        readme = self.review_dir / "README_QGIS.txt"
        readme.write_text(
            "QGIS Manual Label Review Package\n"
            "=================================\n\n"
            "1. Open QGIS and load labels/*.tif (single-band uint8)\n"
            "2. Style label as: 0=land (brown), 1=water (blue), 255=nodata (transparent)\n"
            "3. Load features/*.tif (NDWI — single band float32) for context\n"
            "4. Use the 'Digitising' toolbar to correct errors:\n"
            "   - Select label layer\n"
            "   - Enable editing (pencil icon)\n"
            "   - Use 'Fill selected pixels' or 'Erase' tools\n"
            "5. Save edits and copy corrected files back to data/labels/corrected/\n"
            "6. Run: python main.py --step import_labels\n"
        )


# ---------------------------------------------------------------------------
# Shoreline Vector Burn-In
# ---------------------------------------------------------------------------

class ShorelineBurnIn:
    """Rasterise hand-digitised shoreline GeoJSON into binary label masks.

    Parameters
    ----------
    reference_label_dir : Path
        Directory of existing auto-labels (used for CRS/transform reference).
    output_dir : Path
        Where to write updated labels with hand-digitised shorelines burned in.
    buffer_m : float
        Buffer in metres around digitised lines (creates the water/land boundary).
    """

    def __init__(
        self,
        reference_label_dir: Path,
        output_dir: Path,
        buffer_m: float = 30.0,
    ) -> None:
        self.reference_label_dir = Path(reference_label_dir)
        self.output_dir = Path(output_dir)
        self.buffer_m = buffer_m
        ensure_dir(self.output_dir)

    def burn_geojson(
        self,
        geojson_path: Path,
        reference_label_path: Path,
        water_side: str = "north",
    ) -> Path:
        """Burn a shoreline GeoJSON polyline into a binary label mask.

        Everything on the `water_side` of the shoreline is set to 1 (water);
        everything on the other side to 0 (land). The approach:
        1. Rasterise the shoreline as a thin line.
        2. Apply a flood-fill from a seed point on the water side.

        Parameters
        ----------
        geojson_path : Path
            Hand-digitised shoreline as GeoJSON FeatureCollection (LineString/MultiLineString).
        reference_label_path : Path
            Reference label GeoTIFF for CRS/transform/shape.
        water_side : str
            Cardinal direction of the ocean side ('north', 'south', 'west', 'east').

        Returns
        -------
        Path
            Path to the updated label GeoTIFF.
        """
        with open(geojson_path) as f:
            geojson = json.load(f)

        with rasterio.open(reference_label_path) as src:
            profile = src.profile.copy()
            existing_label = src.read(1).astype(np.uint8)
            transform = src.transform
            H, W = src.height, src.width

        # Collect geometries
        geometries = []
        for feature in geojson.get("features", []):
            geom = shape(feature["geometry"])
            geometries.append(geom)

        if not geometries:
            logger.warning("No geometries found in %s", geojson_path)
            return reference_label_path

        # Rasterise shoreline (1 = shoreline pixel)
        shoreline_raster = rasterize(
            [(mapping(g), 1) for g in geometries],
            out_shape=(H, W),
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=True,
        )

        # Flood-fill from water side seed
        label = self._flood_fill_water(shoreline_raster, water_side, H, W)

        # Preserve nodata
        label[existing_label == 255] = 255

        # Write updated label
        stem = reference_label_path.stem
        out_path = self.output_dir / f"{stem}.tif"
        profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(label[np.newaxis, :, :])

        logger.info("Burned shoreline → %s", out_path)
        return out_path

    @staticmethod
    def _flood_fill_water(
        shoreline: np.ndarray,
        water_side: str,
        H: int,
        W: int,
    ) -> np.ndarray:
        """Flood-fill from ocean edge, blocked by shoreline pixels."""
        from scipy.ndimage import label as sci_label

        label_out = np.zeros((H, W), dtype=np.uint8)
        visited = shoreline.astype(bool)

        # Seed row/col depends on water side
        seeds = []
        if water_side == "north":
            seeds = [(0, c) for c in range(W)]
        elif water_side == "south":
            seeds = [(H - 1, c) for c in range(W)]
        elif water_side == "west":
            seeds = [(r, 0) for r in range(H)]
        elif water_side == "east":
            seeds = [(r, W - 1) for r in range(H)]

        # BFS flood fill
        from collections import deque
        queue = deque()
        for r, c in seeds:
            if not visited[r, c]:
                visited[r, c] = True
                label_out[r, c] = 1
                queue.append((r, c))

        while queue:
            r, c = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc]:
                    visited[nr, nc] = True
                    label_out[nr, nc] = 1
                    queue.append((nr, nc))

        return label_out


# ---------------------------------------------------------------------------
# Corrected Label Importer
# ---------------------------------------------------------------------------

class CorrectedLabelImporter:
    """Import manually corrected labels back into the pipeline.

    Validates dimensions match the feature stacks, enforces valid pixel values,
    and writes finalised labels to the production labels directory.

    Parameters
    ----------
    corrected_dir : Path
        Directory containing corrected *_label.tif files from QGIS.
    production_labels_dir : Path
        Destination for validated production labels.
    features_dir : Path
        Reference feature directory to validate spatial alignment.
    """

    def __init__(
        self,
        corrected_dir: Path,
        production_labels_dir: Path,
        features_dir: Path,
    ) -> None:
        self.corrected_dir = Path(corrected_dir)
        self.production_labels_dir = Path(production_labels_dir)
        self.features_dir = Path(features_dir)
        ensure_dir(self.production_labels_dir)

    def import_all(self) -> Dict[str, str]:
        """Import and validate all corrected labels.

        Returns
        -------
        Dict[str, str]
            {stem: 'ok' | 'shape_mismatch' | 'invalid_values' | 'no_feature'}
        """
        corrected_files = sorted(self.corrected_dir.glob("*_label.tif"))
        results: Dict[str, str] = {}

        for lp in corrected_files:
            stem = lp.stem.replace("_label", "")
            fp = self.features_dir / f"{stem}_features.tif"

            if not fp.exists():
                logger.warning("No feature stack for %s — skipping", stem)
                results[stem] = "no_feature"
                continue

            status = self._validate_and_copy(lp, fp, stem)
            results[stem] = status

        n_ok = sum(1 for v in results.values() if v == "ok")
        logger.info("Import complete — %d/%d labels imported successfully", n_ok, len(corrected_files))
        return results

    def _validate_and_copy(self, label_path: Path, feature_path: Path, stem: str) -> str:
        with rasterio.open(label_path) as lsrc:
            label = lsrc.read(1)
            label_profile = lsrc.profile

        with rasterio.open(feature_path) as fsrc:
            f_h, f_w = fsrc.height, fsrc.width

        if label.shape != (f_h, f_w):
            logger.error("Shape mismatch for %s: label %s vs feature (%d, %d)", stem, label.shape, f_h, f_w)
            return "shape_mismatch"

        unique = set(np.unique(label).tolist())
        valid_vals = {0, 1, 255}
        if not unique.issubset(valid_vals):
            logger.error("Invalid pixel values in %s: %s", stem, unique - valid_vals)
            return "invalid_values"

        dest = self.production_labels_dir / f"{stem}_label.tif"
        shutil.copy2(label_path, dest)
        logger.info("Imported %s → %s", stem, dest)
        return "ok"
