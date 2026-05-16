"""
CSV Export for Coastal Erosion Digital Twin.

Exports erosion rates, shoreline time series, forecast tables, and
validation summaries to clean, well-documented CSV files.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


def _safe(val):
    """Replace NaN/Inf with empty string for CSV."""
    if val is None:
        return ""
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return ""
    if isinstance(val, (np.float32, np.float64)):
        v = float(val)
        return "" if (np.isnan(v) or np.isinf(v)) else round(v, 4)
    if isinstance(val, (np.int32, np.int64)):
        return int(val)
    return val


class CSVExporter:
    """Export pipeline outputs to CSV.

    Parameters
    ----------
    output_dir : Path
        Root directory for CSV exports.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

    # ------------------------------------------------------------------
    # Erosion rates
    # ------------------------------------------------------------------

    def export_erosion_rates(
        self,
        rate_records: List[Dict],
        filename: str = "erosion_rates.csv",
    ) -> Path:
        """Export per-transect erosion rate table.

        Columns: transect_id, lrr, lrr_unc, epr, r2, p_value, n_obs,
                 year_span, trend, status.
        """
        out_path = self.output_dir / filename
        if not rate_records:
            logger.warning("No erosion rate records to export")
            return out_path

        fieldnames = [
            "transect_id", "lrr_m_yr", "lrr_unc_m_yr", "epr_m_yr",
            "r2", "p_value", "n_obs", "year_span",
            "distance_mean_m", "distance_std_m",
            "trend", "status",
        ]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for rec in rate_records:
                row = {
                    "transect_id": _safe(rec.get("transect_id")),
                    "lrr_m_yr": _safe(rec.get("lrr")),
                    "lrr_unc_m_yr": _safe(rec.get("lrr_unc")),
                    "epr_m_yr": _safe(rec.get("epr")),
                    "r2": _safe(rec.get("r2")),
                    "p_value": _safe(rec.get("p_value")),
                    "n_obs": _safe(rec.get("n_obs")),
                    "year_span": _safe(rec.get("year_span")),
                    "distance_mean_m": _safe(rec.get("distance_mean_m")),
                    "distance_std_m": _safe(rec.get("distance_std_m")),
                    "trend": rec.get("trend", ""),
                    "status": rec.get("status", ""),
                }
                writer.writerow(row)

        logger.info("Erosion rates CSV → %s (%d rows)", out_path, len(rate_records))
        return out_path

    # ------------------------------------------------------------------
    # Shoreline time series
    # ------------------------------------------------------------------

    def export_shoreline_timeseries(
        self,
        intersection_records: List[Dict],
        smoothed: bool = False,
        filename: Optional[str] = None,
    ) -> Path:
        """Export the full shoreline position time series.

        Columns: transect_id, date, distance_m [, smoothed_distance_m, uncertainty_m].
        """
        out_name = filename or ("shoreline_ts_smoothed.csv" if smoothed else "shoreline_ts.csv")
        out_path = self.output_dir / out_name

        base_fields = ["transect_id", "date", "distance_m"]
        extra_fields = ["smoothed_distance_m", "uncertainty_m"] if smoothed else []
        fieldnames = base_fields + extra_fields

        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for rec in sorted(intersection_records, key=lambda r: (r.get("transect_id", 0), r.get("date", ""))):
                row = {
                    "transect_id": _safe(rec.get("transect_id")),
                    "date": rec.get("date", ""),
                    "distance_m": _safe(rec.get("distance_m")),
                }
                if smoothed:
                    row["smoothed_distance_m"] = _safe(rec.get("smoothed_distance_m"))
                    row["uncertainty_m"] = _safe(rec.get("uncertainty_m"))
                writer.writerow(row)

        logger.info("Shoreline time series CSV → %s (%d rows)", out_path, len(intersection_records))
        return out_path

    # ------------------------------------------------------------------
    # Forecasts
    # ------------------------------------------------------------------

    def export_forecasts(
        self,
        forecasts: List[Dict],
        horizon_months: Optional[List[int]] = None,
        filename: str = "forecasts.csv",
    ) -> Path:
        """Export LSTM forecast table.

        Columns: transect_id, horizon_months, mean_m, std_m, lower_90_m, upper_90_m.
        """
        horizons = horizon_months or [1, 3, 6]
        out_path = self.output_dir / filename

        fieldnames = [
            "transect_id", "horizon_months",
            "mean_m", "std_m", "lower_50_m", "upper_50_m", "lower_90_m", "upper_90_m",
        ]
        rows = []
        for fc in forecasts:
            tid = fc.get("transect_id", "")
            means = fc.get("mean", [])
            stds = fc.get("std", fc.get("total_std", []))
            l50 = fc.get("lower_50", [])
            u50 = fc.get("upper_50", [])
            l90 = fc.get("lower_90", [])
            u90 = fc.get("upper_90", [])

            for hi, h in enumerate(horizons):
                rows.append({
                    "transect_id": tid,
                    "horizon_months": h,
                    "mean_m": _safe(means[hi] if hi < len(means) else None),
                    "std_m": _safe(stds[hi] if hi < len(stds) else None),
                    "lower_50_m": _safe(l50[hi] if hi < len(l50) else None),
                    "upper_50_m": _safe(u50[hi] if hi < len(u50) else None),
                    "lower_90_m": _safe(l90[hi] if hi < len(l90) else None),
                    "upper_90_m": _safe(u90[hi] if hi < len(u90) else None),
                })

        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        logger.info("Forecast CSV → %s (%d rows)", out_path, len(rows))
        return out_path

    # ------------------------------------------------------------------
    # Validation metrics
    # ------------------------------------------------------------------

    def export_validation_metrics(
        self,
        metrics: Dict,
        filename: str = "validation_metrics.csv",
    ) -> Path:
        """Export flat validation metrics dict to CSV (key, value pairs)."""
        out_path = self.output_dir / filename
        rows = [{"metric": k, "value": _safe(v)} for k, v in metrics.items()]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Validation metrics CSV → %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # Site summary
    # ------------------------------------------------------------------

    def export_site_summary(
        self,
        site_records: List[Dict],
        filename: str = "site_summary.csv",
    ) -> Path:
        """Export per-site erosion summary table.

        Parameters
        ----------
        site_records : List[Dict]
            Each dict: {site_name, mean_lrr, n_transects, pct_eroding, ...}
        """
        out_path = self.output_dir / filename
        if not site_records:
            return out_path
        fieldnames = list(site_records[0].keys())
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for rec in site_records:
                writer.writerow({k: _safe(v) for k, v in rec.items()})
        logger.info("Site summary CSV → %s", out_path)
        return out_path
