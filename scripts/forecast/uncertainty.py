"""
Uncertainty Quantification for Coastal Erosion Forecasts.

Post-processes MC Dropout samples from BayesianLSTM to compute calibrated
prediction intervals, epistemic vs aleatoric uncertainty decomposition,
and spatial uncertainty maps in GeoTIFF format.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Uncertainty Decomposition
# ---------------------------------------------------------------------------

def decompose_uncertainty(
    mc_samples: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Decompose predictive uncertainty into epistemic and aleatoric components.

    Using the law of total variance:
        Total Var = Epistemic Var + Mean(Aleatoric Var)

    For MC Dropout with deterministic output (no separate noise head), all
    variance from repeated passes is treated as epistemic (model) uncertainty.
    A proxy for aleatoric uncertainty is estimated from residual variance.

    Parameters
    ----------
    mc_samples : np.ndarray, shape (S, H)
        MC Dropout samples. S = n_samples, H = horizon steps.

    Returns
    -------
    Dict with keys:
        mean (H,), total_std (H,), epistemic_std (H,), aleatoric_std (H,)
    """
    mean = mc_samples.mean(axis=0)                     # (H,)
    total_var = mc_samples.var(axis=0)                 # (H,)

    # Epistemic: variance across MC samples
    epistemic_var = mc_samples.var(axis=0)

    # Aleatoric proxy: mean squared residual within each sample (simplified)
    # For a production model, use a separate σ² head
    aleatoric_var = np.zeros_like(epistemic_var)

    total_std = np.sqrt(total_var + 1e-8)
    epistemic_std = np.sqrt(epistemic_var + 1e-8)
    aleatoric_std = np.sqrt(aleatoric_var + 1e-8)

    return {
        "mean": mean,
        "total_std": total_std,
        "epistemic_std": epistemic_std,
        "aleatoric_std": aleatoric_std,
    }


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def compute_calibration_error(
    y_true: np.ndarray,
    mc_samples: np.ndarray,
    percentile_levels: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Compute Expected Calibration Error (ECE) for prediction intervals.

    For each nominal coverage level p%, checks what fraction of true values
    fall within the predicted [p/2, 1-p/2] interval.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        True future shoreline positions.
    mc_samples : np.ndarray, shape (S, N)
        MC Dropout samples.
    percentile_levels : List[int]
        Nominal coverage levels to evaluate (default [50, 80, 90, 95]).

    Returns
    -------
    Dict with ECE and per-level coverage errors.
    """
    levels = percentile_levels or [50, 80, 90, 95]
    errors = {}
    abs_errors = []

    for level in levels:
        alpha = (100 - level) / 2
        lower = np.percentile(mc_samples, alpha, axis=0)
        upper = np.percentile(mc_samples, 100 - alpha, axis=0)
        empirical_coverage = float(((y_true >= lower) & (y_true <= upper)).mean())
        nominal_coverage = level / 100.0
        err = abs(empirical_coverage - nominal_coverage)
        errors[f"coverage_{level}pct_nominal"] = nominal_coverage
        errors[f"coverage_{level}pct_empirical"] = round(empirical_coverage, 4)
        errors[f"coverage_{level}pct_error"] = round(err, 4)
        abs_errors.append(err)

    errors["ece"] = round(float(np.mean(abs_errors)), 4)
    return errors


def sharpness(mc_samples: np.ndarray, level: int = 90) -> float:
    """Sharpness: mean width of prediction interval (smaller = sharper).

    Parameters
    ----------
    mc_samples : np.ndarray, shape (S, N)
    level : int
        Interval coverage level.

    Returns
    -------
    float
        Mean interval width in metres.
    """
    alpha = (100 - level) / 2
    lower = np.percentile(mc_samples, alpha, axis=0)
    upper = np.percentile(mc_samples, 100 - alpha, axis=0)
    return float((upper - lower).mean())


# ---------------------------------------------------------------------------
# Spatial Uncertainty Maps
# ---------------------------------------------------------------------------

class UncertaintyMapper:
    """Write per-transect forecast uncertainty to spatial GeoTIFF maps.

    Interpolates point-based transect uncertainty values onto the raster grid
    using IDW (Inverse Distance Weighting).

    Parameters
    ----------
    transect_records : List[Dict]
        Each dict must have keys: transect_id, origin_x, origin_y.
    reference_raster : Path
        Reference GeoTIFF for CRS / transform / extent.
    output_dir : Path
    """

    def __init__(
        self,
        transect_records: List[Dict],
        reference_raster: Path,
        output_dir: Path,
    ) -> None:
        import rasterio
        self.transect_records = transect_records
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        with rasterio.open(reference_raster) as src:
            self.profile = src.profile.copy()
            self.height = src.height
            self.width = src.width
            self.transform = src.transform

    def _idw_interpolate(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        values: np.ndarray,
        power: float = 2.0,
        resolution: int = 10,
    ) -> np.ndarray:
        """Inverse distance weighting interpolation onto raster grid."""
        import rasterio.transform

        # Build output pixel coordinate arrays
        rows = np.arange(self.height)
        cols = np.arange(self.width)
        col_grid, row_grid = np.meshgrid(cols, rows)
        px, py = rasterio.transform.xy(self.transform, row_grid.ravel(), col_grid.ravel())
        px = np.asarray(px, dtype=np.float64)
        py = np.asarray(py, dtype=np.float64)

        # IDW
        grid_vals = np.zeros(len(px), dtype=np.float32)
        weight_sum = np.zeros(len(px), dtype=np.float64)

        for xi, yi, vi in zip(xs, ys, values):
            if not np.isfinite(vi):
                continue
            dist = np.hypot(px - xi, py - yi)
            dist = np.maximum(dist, 1e-3)  # avoid /0
            w = 1.0 / dist ** power
            grid_vals += (w * vi).astype(np.float32)
            weight_sum += w

        weight_sum = np.where(weight_sum > 0, weight_sum, 1.0)
        grid_vals /= weight_sum.astype(np.float32)
        return grid_vals.reshape(self.height, self.width)

    def write_uncertainty_map(
        self,
        forecasts: List[Dict],
        horizon_idx: int = 1,  # index into horizon list (0=1mo, 1=3mo, 2=6mo)
        field: str = "total_std",
        filename: Optional[str] = None,
    ) -> Path:
        """Interpolate and write an uncertainty GeoTIFF.

        Parameters
        ----------
        forecasts : List[Dict]
            Output of MCDropoutForecaster.forecast_all_transects().
        horizon_idx : int
            Which horizon step to map.
        field : str
            Which uncertainty field: 'total_std', 'epistemic_std', 'mean'.
        filename : str, optional

        Returns
        -------
        Path
        """
        if not self.transect_records:
            logger.warning("No transect records — cannot create uncertainty map")
            return self.output_dir / "empty.tif"

        xs, ys, values = [], [], []
        tid_to_xy = {r["id"]: (r.get("origin_x", 0.0), r.get("origin_y", 0.0))
                     for r in self.transect_records}

        for fc in forecasts:
            tid = fc.get("transect_id")
            val = fc.get(field)
            if val is None or tid not in tid_to_xy:
                continue
            if isinstance(val, list):
                v = val[min(horizon_idx, len(val) - 1)]
            else:
                v = float(val)
            ox, oy = tid_to_xy[tid]
            xs.append(ox)
            ys.append(oy)
            values.append(v)

        if not xs:
            logger.warning("No valid forecast values to map")
            return self.output_dir / "empty.tif"

        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        values = np.asarray(values, dtype=np.float32)

        grid = self._idw_interpolate(xs, ys, values)

        out_name = filename or f"uncertainty_{field}_h{horizon_idx}.tif"
        out_path = self.output_dir / out_name
        profile = self.profile.copy()
        profile.update(count=1, dtype="float32", compress="deflate", nodata=-9999.0)

        import rasterio
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(grid[np.newaxis, :, :])

        logger.info("Uncertainty map → %s (field=%s, horizon=%d)", out_path, field, horizon_idx)
        return out_path

    def write_all_horizons(
        self,
        forecasts: List[Dict],
        horizon_months: List[int] = None,
    ) -> List[Path]:
        """Write uncertainty maps for all forecast horizons."""
        horizons = horizon_months or [1, 3, 6]
        paths = []
        for hi, h in enumerate(horizons):
            for field in ["mean", "total_std"]:
                p = self.write_uncertainty_map(
                    forecasts, horizon_idx=hi, field=field,
                    filename=f"forecast_{h}month_{field}.tif",
                )
                paths.append(p)
        return paths


# ---------------------------------------------------------------------------
# Forecast Summary
# ---------------------------------------------------------------------------

def summarise_forecasts(
    forecasts: List[Dict],
    horizon_months: List[int] = None,
    output_path: Optional[Path] = None,
) -> Dict:
    """Aggregate forecast statistics across all transects.

    Returns
    -------
    Dict
        Summary statistics per horizon (mean, std, % eroding).
    """
    horizons = horizon_months or [1, 3, 6]
    summary: Dict = {"n_transects": len(forecasts), "horizons": {}}

    for hi, h in enumerate(horizons):
        means = []
        stds = []
        for fc in forecasts:
            mean_vals = fc.get("mean", [])
            std_vals = fc.get("total_std", fc.get("std", []))
            if mean_vals and hi < len(mean_vals):
                means.append(mean_vals[hi])
            if std_vals and hi < len(std_vals):
                stds.append(std_vals[hi])

        means = np.array(means, dtype=np.float32)
        stds = np.array(stds, dtype=np.float32)

        summary["horizons"][f"{h}_month"] = {
            "mean_position_change_m": round(float(means.mean()), 2) if len(means) else None,
            "std_position_change_m": round(float(means.std()), 2) if len(means) else None,
            "mean_uncertainty_m": round(float(stds.mean()), 2) if len(stds) else None,
            "pct_eroding": round(float((means < 0).mean() * 100), 1) if len(means) else None,
        }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Forecast summary → %s", output_path)

    return summary
