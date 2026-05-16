"""
Spatial Block Cross-Validation for Coastal Erosion Digital Twin.

Implements spatial block CV to avoid spatial autocorrelation leakage between
train and validation sets. Blocks are 2 km × 2 km tiles; each fold holds out
one contiguous spatial block as the validation set.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from sklearn.model_selection import KFold
import torch
from torch.utils.data import DataLoader, Subset

from scripts.utils import Config, get_logger, ensure_dir, save_json

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Block Grid Builder
# ---------------------------------------------------------------------------

class SpatialBlockGrid:
    """Divide the study area raster into spatial blocks of fixed size.

    Parameters
    ----------
    raster_path : Path
        Reference raster defining CRS / transform / shape.
    block_size_m : float
        Block edge length in metres (same CRS as raster).
    buffer_m : float
        Buffer zone around each held-out block that is excluded from training
        to avoid edge contamination (default 200 m).
    """

    def __init__(
        self,
        raster_path: Path,
        block_size_m: float = 2000.0,
        buffer_m: float = 200.0,
    ) -> None:
        self.raster_path = Path(raster_path)
        self.block_size_m = block_size_m
        self.buffer_m = buffer_m

        with rasterio.open(self.raster_path) as src:
            self.transform = src.transform
            self.height = src.height
            self.width = src.width
            self.crs = src.crs

        # Pixel size (assumes square pixels in projected CRS)
        self.pixel_size = abs(self.transform.a)
        self.block_px = int(np.ceil(block_size_m / self.pixel_size))
        self.buffer_px = int(np.ceil(buffer_m / self.pixel_size))

        self.blocks = self._build_blocks()
        logger.info(
            "SpatialBlockGrid: %d blocks (%d px each, buffer %d px) over %dx%d image",
            len(self.blocks),
            self.block_px,
            self.buffer_px,
            self.width,
            self.height,
        )

    def _build_blocks(self) -> List[Dict[str, int]]:
        """Return list of block dicts with row/col slice indices."""
        blocks: List[Dict[str, int]] = []
        row = 0
        while row < self.height:
            col = 0
            while col < self.width:
                r_end = min(row + self.block_px, self.height)
                c_end = min(col + self.block_px, self.width)
                blocks.append(
                    {
                        "row_start": row,
                        "row_end": r_end,
                        "col_start": col,
                        "col_end": c_end,
                    }
                )
                col += self.block_px
            row += self.block_px
        return blocks

    def block_mask(self, block_idx: int) -> np.ndarray:
        """Boolean mask (H, W) — True where pixels belong to block *block_idx*."""
        b = self.blocks[block_idx]
        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[b["row_start"]: b["row_end"], b["col_start"]: b["col_end"]] = True
        return mask

    def buffer_mask(self, block_idx: int) -> np.ndarray:
        """Boolean mask enlarged by buffer_px on each side (excluded from train)."""
        b = self.blocks[block_idx]
        mask = np.zeros((self.height, self.width), dtype=bool)
        r0 = max(0, b["row_start"] - self.buffer_px)
        r1 = min(self.height, b["row_end"] + self.buffer_px)
        c0 = max(0, b["col_start"] - self.buffer_px)
        c1 = min(self.width, b["col_end"] + self.buffer_px)
        mask[r0:r1, c0:c1] = True
        return mask


# ---------------------------------------------------------------------------
# Spatial CV Splitter
# ---------------------------------------------------------------------------

class SpatialBlockCV:
    """K-fold cross-validation where each fold's val set is a spatial block.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (reads validation.spatial_cv_folds,
        validation.spatial_buffer_km).
    dataset : torch.utils.data.Dataset
        Dataset whose ``pixel_indices`` attribute is an (N, 2) array of
        (row, col) coordinates for each sample.
    reference_raster : Path
        Raster used to define the spatial grid.
    """

    def __init__(
        self,
        cfg: Config,
        dataset,
        reference_raster: Path,
        output_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.n_folds: int = getattr(cfg.validation, "spatial_cv_folds", 5)
        buffer_km: float = getattr(cfg.validation, "spatial_buffer_km", 2.0)
        block_size_m: float = buffer_km * 1000.0

        self.grid = SpatialBlockGrid(
            raster_path=reference_raster,
            block_size_m=block_size_m,
            buffer_m=200.0,
        )
        self.output_dir = Path(output_dir) if output_dir else Path("data/outputs/spatial_cv")
        ensure_dir(self.output_dir)

        # Map each sample to its block index
        self._sample_block_ids = self._assign_blocks()
        # Select n_folds representative blocks (spread across the image)
        self._fold_blocks = self._select_fold_blocks()
        logger.info(
            "SpatialBlockCV initialised: %d folds, fold blocks: %s",
            self.n_folds,
            self._fold_blocks,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assign_blocks(self) -> np.ndarray:
        """Return (N,) array: block index for each dataset sample."""
        pixel_indices = np.asarray(self.dataset.pixel_indices)  # (N, 2)
        n = len(pixel_indices)
        block_ids = np.full(n, -1, dtype=int)

        for bi, block in enumerate(self.grid.blocks):
            in_block = (
                (pixel_indices[:, 0] >= block["row_start"])
                & (pixel_indices[:, 0] < block["row_end"])
                & (pixel_indices[:, 1] >= block["col_start"])
                & (pixel_indices[:, 1] < block["col_end"])
            )
            block_ids[in_block] = bi

        unassigned = np.sum(block_ids == -1)
        if unassigned > 0:
            logger.warning("%d samples could not be assigned to any block", unassigned)
        return block_ids

    def _select_fold_blocks(self) -> List[int]:
        """Pick n_folds blocks that maximise spatial spread (greedy)."""
        n_blocks = len(self.grid.blocks)
        if n_blocks <= self.n_folds:
            return list(range(n_blocks))

        # Use centroids and greedy max-min distance selection
        centroids = np.array(
            [
                [
                    (b["row_start"] + b["row_end"]) / 2,
                    (b["col_start"] + b["col_end"]) / 2,
                ]
                for b in self.grid.blocks
            ]
        )
        selected = [0]
        for _ in range(self.n_folds - 1):
            dists = np.min(
                np.linalg.norm(centroids - centroids[selected][:, None], axis=-1),
                axis=0,
            )
            selected.append(int(np.argmax(dists)))
        return sorted(selected)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def splits(self) -> Iterator[Tuple[List[int], List[int]]]:
        """Yield (train_indices, val_indices) for each fold."""
        all_indices = np.arange(len(self.dataset))

        for fold_idx, block_id in enumerate(self._fold_blocks):
            val_mask = self._sample_block_ids == block_id
            buffer_raster_mask = self.grid.buffer_mask(block_id)

            # Get pixel indices for all samples
            pixel_indices = np.asarray(self.dataset.pixel_indices)
            in_buffer = buffer_raster_mask[
                pixel_indices[:, 0], pixel_indices[:, 1]
            ]

            val_indices = all_indices[val_mask].tolist()
            train_indices = all_indices[~in_buffer].tolist()

            logger.info(
                "Fold %d/%d — block %d — train: %d, val: %d (buffer excluded: %d)",
                fold_idx + 1,
                self.n_folds,
                block_id,
                len(train_indices),
                len(val_indices),
                int(in_buffer.sum()) - int(val_mask.sum()),
            )
            yield train_indices, val_indices

    def get_dataloaders(
        self,
        fold_idx: int,
        batch_size: int = 8,
        num_workers: int = 4,
    ) -> Tuple[DataLoader, DataLoader]:
        """Return (train_loader, val_loader) for a specific fold."""
        folds = list(self.splits())
        train_idx, val_idx = folds[fold_idx]
        train_ds = Subset(self.dataset, train_idx)
        val_ds = Subset(self.dataset, val_idx)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        return train_loader, val_loader

    def run_cv(
        self,
        model_builder,
        trainer_builder,
        batch_size: int = 8,
        num_workers: int = 4,
    ) -> Dict:
        """Run full spatial CV and return aggregated metrics.

        Parameters
        ----------
        model_builder : callable
            ``model_builder() -> nn.Module`` — returns a fresh model per fold.
        trainer_builder : callable
            ``trainer_builder(model, train_loader, val_loader, fold_dir) -> Trainer``.
        """
        all_metrics: List[Dict] = []

        for fold_idx, (train_idx, val_idx) in enumerate(self.splits()):
            fold_dir = self.output_dir / f"fold_{fold_idx + 1}"
            ensure_dir(fold_dir)

            train_loader, val_loader = self.get_dataloaders(
                fold_idx, batch_size=batch_size, num_workers=num_workers
            )
            model = model_builder()
            trainer = trainer_builder(model, train_loader, val_loader, fold_dir)
            metrics = trainer.train()
            all_metrics.append(metrics)
            save_json(metrics, fold_dir / "fold_metrics.json")
            logger.info("Fold %d/%d complete — metrics: %s", fold_idx + 1, self.n_folds, metrics)

        # Aggregate
        agg = self._aggregate_metrics(all_metrics)
        save_json({"folds": all_metrics, "aggregate": agg}, self.output_dir / "cv_results.json")
        logger.info("Spatial CV complete — aggregate: %s", agg)
        return agg

    @staticmethod
    def _aggregate_metrics(fold_metrics: List[Dict]) -> Dict:
        """Mean ± std across folds for each scalar metric."""
        keys = set().union(*[m.keys() for m in fold_metrics])
        agg: Dict = {}
        for k in keys:
            vals = [m[k] for m in fold_metrics if k in m and isinstance(m[k], (int, float))]
            if vals:
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals))
        return agg

    def export_block_geojson(self) -> Path:
        """Export spatial block grid as GeoJSON for QGIS inspection."""
        import json
        from rasterio.crs import CRS
        from pyproj import Transformer

        transformer = Transformer.from_crs(self.grid.crs.to_epsg(), 4326, always_xy=True)

        features = []
        for bi, block in enumerate(self.grid.blocks):
            # Pixel corners → projected coords → WGS84
            xs = [block["col_start"], block["col_end"], block["col_end"], block["col_start"], block["col_start"]]
            ys = [block["row_start"], block["row_start"], block["row_end"], block["row_end"], block["row_start"]]
            proj_xs = [self.grid.transform.c + x * self.grid.transform.a for x in xs]
            proj_ys = [self.grid.transform.f + y * self.grid.transform.e for y in ys]
            lons, lats = transformer.transform(proj_xs, proj_ys)
            coords = [[lon, lat] for lon, lat in zip(lons, lats)]
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coords]},
                "properties": {
                    "block_id": bi,
                    "fold_block": bi in self._fold_blocks,
                },
            })

        geojson = {"type": "FeatureCollection", "features": features}
        out_path = self.output_dir / "spatial_blocks.geojson"
        with open(out_path, "w") as f:
            json.dump(geojson, f, indent=2)
        logger.info("Block grid exported to %s", out_path)
        return out_path
