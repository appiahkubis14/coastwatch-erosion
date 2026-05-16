"""
Erosion Rate Calculation for Coastal Erosion Digital Twin.

Computes per-transect shoreline change rates using ordinary least-squares
linear regression (LRR), end-point rate (EPR), and weighted linear
regression (WLR) — consistent with DSAS conventions.

Reference: Thieler et al. (2009), DSAS; Crowell et al. (1997).

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from scripts.utils import Config, get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Per-transect rate calculator
# ---------------------------------------------------------------------------

def linear_regression_rate(
    years: np.ndarray,
    distances: np.ndarray,
    min_n: int = 5,
    confidence: float = 0.95,
) -> Dict:
    """LRR — Ordinary Least Squares linear regression.

    Parameters
    ----------
    years : np.ndarray
        Decimal years of each observation.
    distances : np.ndarray
        Cross-shore distances in metres (positive = seaward).
    min_n : int
        Minimum observations required to compute a rate.
    confidence : float
        Confidence level for interval (default 0.95).

    Returns
    -------
    Dict with keys: lrr, lrr_unc, r2, p_value, n, se.
    """
    years = np.asarray(years, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    mask = np.isfinite(distances) & np.isfinite(years)
    years, distances = years[mask], distances[mask]

    n = len(years)
    if n < min_n:
        return {"lrr": np.nan, "lrr_unc": np.nan, "r2": np.nan, "p_value": np.nan, "n": n, "se": np.nan}

    slope, intercept, r_value, p_value, se = stats.linregress(years, distances)

    # Confidence interval on slope
    t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 2)
    unc = t_crit * se

    return {
        "lrr": round(float(slope), 4),         # m/year
        "lrr_unc": round(float(unc), 4),        # ±m/year at CI
        "r2": round(float(r_value ** 2), 4),
        "p_value": round(float(p_value), 6),
        "n": n,
        "se": round(float(se), 6),
    }


def end_point_rate(
    years: np.ndarray,
    distances: np.ndarray,
) -> Dict:
    """EPR — simplest rate using only the first and last observation."""
    years = np.asarray(years, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    mask = np.isfinite(distances) & np.isfinite(years)
    years, distances = years[mask], distances[mask]
    if len(years) < 2:
        return {"epr": np.nan, "years_span": np.nan, "n": len(years)}
    idx_sorted = np.argsort(years)
    y0, d0 = years[idx_sorted[0]], distances[idx_sorted[0]]
    y1, d1 = years[idx_sorted[-1]], distances[idx_sorted[-1]]
    dt = y1 - y0
    epr = (d1 - d0) / dt if dt > 0 else np.nan
    return {"epr": round(float(epr), 4), "years_span": round(float(dt), 2), "n": len(years)}


def weighted_linear_regression_rate(
    years: np.ndarray,
    distances: np.ndarray,
    weights: np.ndarray,
    min_n: int = 5,
) -> Dict:
    """WLR — Weighted Least Squares, where weights reflect data quality.

    Parameters
    ----------
    weights : np.ndarray
        Per-observation weights (e.g. inverse of shoreline detection error).

    Returns
    -------
    Dict with keys: wlr, wlr_unc, n.
    """
    years = np.asarray(years, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(distances) & np.isfinite(years) & np.isfinite(weights) & (weights > 0)
    years, distances, weights = years[mask], distances[mask], weights[mask]
    n = len(years)
    if n < min_n:
        return {"wlr": np.nan, "wlr_unc": np.nan, "n": n}

    w = weights / weights.sum()
    x_mean = np.average(years, weights=w)
    y_mean = np.average(distances, weights=w)
    num = np.sum(w * (years - x_mean) * (distances - y_mean))
    den = np.sum(w * (years - x_mean) ** 2)
    if den < 1e-12:
        return {"wlr": np.nan, "wlr_unc": np.nan, "n": n}
    slope = num / den

    # Weighted residuals for uncertainty
    residuals = distances - (y_mean + slope * (years - x_mean))
    wsse = np.sum(w * residuals ** 2)
    se_w = np.sqrt(wsse / ((n - 2) * den)) if n > 2 else np.nan

    return {
        "wlr": round(float(slope), 4),
        "wlr_unc": round(float(se_w * 1.96) if np.isfinite(se_w) else np.nan, 4),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Date utilities
# ---------------------------------------------------------------------------

def date_to_decimal_year(date_str: str) -> float:
    """Convert 'YYYY-MM' or 'YYYY-MM-DD' to a decimal year."""
    parts = date_str.split("-")
    year = int(parts[0])
    month = int(parts[1]) if len(parts) > 1 else 1
    day = int(parts[2]) if len(parts) > 2 else 1
    # Day-of-year fraction
    import datetime
    d = datetime.date(year, month, day)
    yday = d.timetuple().tm_yday
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    days_in_year = 366 if is_leap else 365
    return year + (yday - 1) / days_in_year


# ---------------------------------------------------------------------------
# Batch Rate Calculator
# ---------------------------------------------------------------------------

class ErosionRateCalculator:
    """Compute erosion rates for all transects from intersection time series.

    Parameters
    ----------
    cfg : Config
        Reads erosion.min_years, erosion.confidence_interval.
    intersection_records : List[Dict]
        Output of ``TransectIntersector.build_time_series()``.
        Each record: {transect_id, date, distance_m}.
    output_dir : Path
    """

    def __init__(
        self,
        cfg: Config,
        intersection_records: List[Dict],
        output_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        self.min_years: float = float(getattr(cfg.erosion, "min_years", 5.0))
        self.confidence: float = float(getattr(cfg.erosion, "confidence_interval", 0.95))

        # Group by transect
        self._ts_by_transect: Dict[int, List[Dict]] = defaultdict(list)
        for rec in intersection_records:
            self._ts_by_transect[int(rec["transect_id"])].append(rec)

        logger.info(
            "ErosionRateCalculator — %d transects, %d total observations",
            len(self._ts_by_transect),
            len(intersection_records),
        )

    # ------------------------------------------------------------------
    # Per-transect computation
    # ------------------------------------------------------------------

    def _compute_transect_rates(self, transect_id: int) -> Dict:
        records = sorted(self._ts_by_transect[transect_id], key=lambda r: r["date"])
        years = np.array([date_to_decimal_year(r["date"]) for r in records])
        distances = np.array([r["distance_m"] for r in records])

        year_span = years.max() - years.min() if len(years) > 1 else 0.0
        n = len(records)

        result: Dict = {
            "transect_id": transect_id,
            "n_obs": n,
            "year_span": round(float(year_span), 2),
            "distance_mean_m": round(float(np.nanmean(distances)), 2),
            "distance_std_m": round(float(np.nanstd(distances)), 2),
        }

        if year_span < self.min_years or n < 3:
            result["status"] = "insufficient_data"
            return result

        result["status"] = "ok"
        result.update(linear_regression_rate(years, distances, confidence=self.confidence))
        result.update(end_point_rate(years, distances))

        # Classify erosion tendency
        lrr = result.get("lrr", np.nan)
        if np.isfinite(lrr):
            if lrr < -0.5:
                result["trend"] = "eroding"
            elif lrr > 0.5:
                result["trend"] = "accreting"
            else:
                result["trend"] = "stable"
        else:
            result["trend"] = "unknown"

        return result

    # ------------------------------------------------------------------
    # Batch computation
    # ------------------------------------------------------------------

    def compute_all(self) -> List[Dict]:
        """Compute rates for all transects.

        Returns
        -------
        List[Dict]
            One rate dict per transect.
        """
        results = []
        for tid in sorted(self._ts_by_transect.keys()):
            rate = self._compute_transect_rates(tid)
            results.append(rate)

        n_ok = sum(1 for r in results if r.get("status") == "ok")
        n_eroding = sum(1 for r in results if r.get("trend") == "eroding")
        logger.info(
            "Rates computed — %d transects OK, %d eroding, %d accreting, %d stable",
            n_ok,
            n_eroding,
            sum(1 for r in results if r.get("trend") == "accreting"),
            sum(1 for r in results if r.get("trend") == "stable"),
        )
        return results

    def save_csv(self, results: List[Dict], output_path: Optional[Path] = None) -> Path:
        """Save erosion rates as CSV."""
        import csv
        out = output_path or self.output_dir / "erosion_rates.csv"
        if not results:
            logger.warning("No results to save")
            return out

        fieldnames = list(results[0].keys())
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        logger.info("Erosion rates CSV → %s (%d rows)", out, len(results))
        return out

    def summary_statistics(self, results: List[Dict]) -> Dict:
        """Compute summary stats across all valid transects."""
        ok = [r for r in results if r.get("status") == "ok" and np.isfinite(r.get("lrr", np.nan))]
        if not ok:
            return {"n_valid": 0}
        lrrs = np.array([r["lrr"] for r in ok])
        return {
            "n_valid": len(ok),
            "mean_lrr_m_yr": round(float(lrrs.mean()), 3),
            "median_lrr_m_yr": round(float(np.median(lrrs)), 3),
            "std_lrr_m_yr": round(float(lrrs.std()), 3),
            "min_lrr_m_yr": round(float(lrrs.min()), 3),
            "max_lrr_m_yr": round(float(lrrs.max()), 3),
            "n_eroding": int((lrrs < -0.5).sum()),
            "n_accreting": int((lrrs > 0.5).sum()),
            "n_stable": int(((lrrs >= -0.5) & (lrrs <= 0.5)).sum()),
        }
