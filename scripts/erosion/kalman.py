"""
Kalman Filter for Temporal Smoothing of Shoreline Positions.

Applies a 1-D Kalman filter (constant-velocity model) to smooth noisy
per-transect shoreline distance time series, reducing the influence of
cloud/tide contamination before erosion rate estimation.

References:
  - Welch & Bishop (2006) An Introduction to the Kalman Filter.
  - Vos et al. (2019) Sub-annual to multi-decadal shoreline variability.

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
from scipy.interpolate import interp1d

from scripts.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1-D Kalman Filter (constant velocity model)
# ---------------------------------------------------------------------------

class KalmanFilter1D:
    """Discrete-time Kalman filter for 1-D shoreline position tracking.

    State vector: x = [position (m), velocity (m/year)]
    Observation: z = position (m)

    Parameters
    ----------
    process_noise_pos : float
        Process noise standard deviation for position (m/step).
    process_noise_vel : float
        Process noise standard deviation for velocity (m/year/step).
    observation_noise : float
        Measurement noise standard deviation (m) — represents satellite
        geolocation + tide uncertainty.
    dt : float
        Time step in years (default 1/12 for monthly).
    """

    def __init__(
        self,
        process_noise_pos: float = 2.0,
        process_noise_vel: float = 0.5,
        observation_noise: float = 5.0,
        dt: float = 1.0 / 12.0,
    ) -> None:
        self.dt = dt

        # State transition matrix (constant velocity)
        self.F = np.array([[1.0, dt], [0.0, 1.0]])

        # Observation matrix (we only observe position)
        self.H = np.array([[1.0, 0.0]])

        # Process noise covariance
        q = np.array([
            [process_noise_pos ** 2, 0.0],
            [0.0, process_noise_vel ** 2],
        ])
        self.Q = q

        # Observation noise covariance
        self.R = np.array([[observation_noise ** 2]])

        # Initial state & covariance (set in reset())
        self.x = np.zeros((2, 1))
        self.P = np.eye(2) * 100.0

    def reset(self, initial_position: float, initial_velocity: float = 0.0) -> None:
        """Reset filter to initial state."""
        self.x = np.array([[initial_position], [initial_velocity]])
        self.P = np.eye(2) * 100.0

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """Predict state at next time step."""
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        return x_pred, P_pred

    def update(
        self,
        z: float,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Correct prediction with measurement z."""
        z_vec = np.array([[z]])
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        x_upd = x_pred + K @ (z_vec - self.H @ x_pred)
        P_upd = (np.eye(2) - K @ self.H) @ P_pred
        return x_upd, P_upd

    def smooth_series(
        self,
        times: np.ndarray,
        measurements: np.ndarray,
        missing_value: float = np.nan,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply Kalman filter to a 1-D time series.

        Parameters
        ----------
        times : np.ndarray
            Monotonically increasing decimal years.
        measurements : np.ndarray
            Observed shoreline distances (NaN for missing/cloudy).
        missing_value : float
            Value used to indicate missing observations.

        Returns
        -------
        (smoothed_positions, smoothed_velocities, uncertainties)
            Each (N,) float64 array; uncertainties are ±1σ of position.
        """
        n = len(times)
        positions = np.full(n, np.nan)
        velocities = np.full(n, np.nan)
        uncertainties = np.full(n, np.nan)

        # Find first valid observation
        valid_mask = np.isfinite(measurements) & (measurements != missing_value)
        if not valid_mask.any():
            return positions, velocities, uncertainties

        first_valid = int(np.argmax(valid_mask))
        self.reset(float(measurements[first_valid]))

        for i in range(n):
            dt_actual = (times[i] - times[i - 1]) if i > 0 else self.dt
            self.F[0, 1] = dt_actual

            x_pred, P_pred = self.predict()

            if valid_mask[i]:
                x_upd, P_upd = self.update(float(measurements[i]), x_pred, P_pred)
            else:
                # No measurement — propagate prediction
                x_upd, P_upd = x_pred, P_pred

            self.x = x_upd
            self.P = P_upd

            positions[i] = float(x_upd[0, 0])
            velocities[i] = float(x_upd[1, 0])
            uncertainties[i] = float(np.sqrt(max(P_upd[0, 0], 0.0)))

        return positions, velocities, uncertainties


# ---------------------------------------------------------------------------
# Batch Smoother
# ---------------------------------------------------------------------------

class KalmanSmoother:
    """Apply Kalman smoothing to all transects in an intersection record set.

    Parameters
    ----------
    process_noise_pos : float
        Shoreline position process noise (m per month).
    process_noise_vel : float
        Velocity process noise (m/year per month).
    observation_noise : float
        Measurement noise (m); typical satellite geolocation ≈ 5–10 m.
    """

    def __init__(
        self,
        process_noise_pos: float = 2.0,
        process_noise_vel: float = 0.5,
        observation_noise: float = 5.0,
    ) -> None:
        self._kf = KalmanFilter1D(
            process_noise_pos=process_noise_pos,
            process_noise_vel=process_noise_vel,
            observation_noise=observation_noise,
        )

    def smooth_records(
        self,
        intersection_records: List[Dict],
        output_path: Optional[Path] = None,
    ) -> List[Dict]:
        """Smooth all transects and return updated records.

        Parameters
        ----------
        intersection_records : List[Dict]
            Original intersection records (may have missing dates).
        output_path : Path, optional
            Write smoothed records to JSON.

        Returns
        -------
        List[Dict]
            Augmented records with 'smoothed_distance_m' and 'uncertainty_m'.
        """
        from scripts.erosion.rates import date_to_decimal_year

        # Group by transect
        by_transect: Dict[int, List[Dict]] = defaultdict(list)
        for rec in intersection_records:
            by_transect[int(rec["transect_id"])].append(rec)

        smoothed_records: List[Dict] = []

        for tid in sorted(by_transect.keys()):
            recs = sorted(by_transect[tid], key=lambda r: r["date"])
            times = np.array([date_to_decimal_year(r["date"]) for r in recs])
            distances = np.array([r.get("distance_m", np.nan) for r in recs])

            pos, vel, unc = self._kf.smooth_series(times, distances)

            for i, rec in enumerate(recs):
                new_rec = dict(rec)
                new_rec["smoothed_distance_m"] = round(float(pos[i]), 3) if np.isfinite(pos[i]) else None
                new_rec["smoothed_velocity_m_yr"] = round(float(vel[i] * 12), 3) if np.isfinite(vel[i]) else None
                new_rec["uncertainty_m"] = round(float(unc[i]), 3) if np.isfinite(unc[i]) else None
                smoothed_records.append(new_rec)

            logger.debug("Transect %d — smoothed %d observations, final vel=%.2f m/yr",
                         tid, len(recs), float(vel[-1] * 12) if np.isfinite(vel[-1]) else np.nan)

        logger.info("Kalman smoothing complete — %d records across %d transects",
                    len(smoothed_records), len(by_transect))

        if output_path:
            with open(output_path, "w") as f:
                json.dump(smoothed_records, f, indent=2)
            logger.info("Smoothed records → %s", output_path)

        return smoothed_records

    def interpolate_monthly_grid(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        start_year: float,
        end_year: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Interpolate smoothed positions onto a regular monthly grid.

        Parameters
        ----------
        times : np.ndarray
            Decimal year observation times (irregularly spaced).
        positions : np.ndarray
            Smoothed positions at those times.
        start_year, end_year : float
            Extent of the regular grid.

        Returns
        -------
        (monthly_years, monthly_positions)
        """
        n_months = int((end_year - start_year) * 12) + 1
        monthly_years = start_year + np.arange(n_months) / 12.0

        # Clip to available data range
        valid = np.isfinite(positions)
        if valid.sum() < 2:
            return monthly_years, np.full_like(monthly_years, np.nan)

        f = interp1d(
            times[valid],
            positions[valid],
            kind="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        return monthly_years, f(monthly_years).astype(np.float64)
