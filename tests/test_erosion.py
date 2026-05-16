"""
test_erosion.py — Unit tests for erosion analysis and forecasting.

Tests: transects, LRR/EPR/WLR rates, Kalman smoother, Bayesian LSTM.

Run: pytest tests/test_erosion.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import numpy as np
import pandas as pd

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

CFG = {
    "study_area": {"crs": "EPSG:32630"},
    "erosion": {
        "transect_spacing_m": 50,
        "transect_length_m": 500,
        "min_obs_for_rate": 4,
    },
    "kalman": {
        "process_noise": 1.0,
        "observation_noise": 5.0,
        "n_mc_samples": 10,
    },
    "forecast": {
        "lstm": {
            "hidden_size": 32,
            "num_layers": 2,
            "dropout": 0.2,
            "sequence_length": 12,
            "horizon_months": [3, 6, 12],
        },
        "training": {
            "lr": 1e-3,
            "max_epochs": 2,
            "patience": 5,
            "batch_size": 16,
        },
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_timeseries(n_transects=5, n_obs=24, erosion_rate=-1.5):
    """
    Generate synthetic shoreline timeseries with known erosion rate.
    Returns DataFrame with columns [date, transect_id, position_m].
    """
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-01-01", periods=n_obs, freq="MS")
    records = []
    for t in range(n_transects):
        t_years = np.arange(n_obs) / 12.0
        trend = erosion_rate * t_years
        noise = rng.normal(0, 2.0, n_obs)
        pos = trend + noise + rng.uniform(-10, 10)
        for i, d in enumerate(dates):
            records.append({"date": d, "transect_id": t, "position_m": pos[i]})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Transects
# ---------------------------------------------------------------------------

class TestTransectBuilder(unittest.TestCase):
    def test_init(self):
        from scripts.erosion.transects import TransectBuilder
        builder = TransectBuilder(CFG)
        self.assertEqual(builder.spacing_m, 50)
        self.assertEqual(builder.length_m, 500)

    def test_transect_intersector_init(self):
        from scripts.erosion.transects import TransectIntersector
        inter = TransectIntersector(CFG)
        self.assertIsNotNone(inter)


# ---------------------------------------------------------------------------
# Erosion rates
# ---------------------------------------------------------------------------

class TestErosionRates(unittest.TestCase):
    def setUp(self):
        self.ts = _make_timeseries(n_transects=3, n_obs=30, erosion_rate=-2.0)

    def test_lrr_sign(self):
        """LRR should be negative for an eroding transect."""
        from scripts.erosion.rates import linear_regression_rate
        t0 = self.ts[self.ts["transect_id"] == 0]
        t_years = (t0["date"] - t0["date"].min()).dt.days / 365.25
        lrr, *_ = linear_regression_rate(t_years.values, t0["position_m"].values)
        self.assertLess(lrr, 0.0)

    def test_lrr_magnitude(self):
        """LRR should recover the synthetic rate within 2 m/yr."""
        from scripts.erosion.rates import linear_regression_rate
        t0 = self.ts[self.ts["transect_id"] == 0]
        t_years = (t0["date"] - t0["date"].min()).dt.days / 365.25
        lrr, *_ = linear_regression_rate(t_years.values, t0["position_m"].values)
        self.assertAlmostEqual(lrr, -2.0, delta=2.0)

    def test_epr_calculation(self):
        from scripts.erosion.rates import end_point_rate
        t0 = self.ts[self.ts["transect_id"] == 0].sort_values("date")
        t_years = (t0["date"] - t0["date"].min()).dt.days / 365.25
        epr = end_point_rate(t_years.values, t0["position_m"].values)
        # EPR should be finite
        self.assertTrue(np.isfinite(epr))

    def test_wlr_shape(self):
        from scripts.erosion.rates import weighted_linear_regression_rate
        t0 = self.ts[self.ts["transect_id"] == 0].sort_values("date")
        t_years = (t0["date"] - t0["date"].min()).dt.days / 365.25
        pos = t0["position_m"].values
        weights = np.ones_like(pos)
        wlr, *_ = weighted_linear_regression_rate(t_years.values, pos, weights)
        self.assertTrue(np.isfinite(wlr))

    def test_calculator_init(self):
        from scripts.erosion.rates import ErosionRateCalculator
        calc = ErosionRateCalculator(CFG)
        self.assertIsNotNone(calc)

    def test_classification(self):
        from scripts.erosion.rates import ErosionRateCalculator
        calc = ErosionRateCalculator(CFG)
        if hasattr(calc, "_classify"):
            self.assertEqual(calc._classify(-3.0), "eroding")
            self.assertEqual(calc._classify(0.5),  "stable")
            self.assertEqual(calc._classify(2.0),  "accreting")


# ---------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------

class TestKalmanFilter(unittest.TestCase):
    def test_1d_kalman_init(self):
        from scripts.erosion.kalman import KalmanFilter1D
        kf = KalmanFilter1D(
            process_noise=CFG["kalman"]["process_noise"],
            observation_noise=CFG["kalman"]["observation_noise"],
        )
        self.assertIsNotNone(kf)

    def test_smoother_reduces_variance(self):
        """Kalman smoothed positions should have lower variance than raw."""
        from scripts.erosion.kalman import KalmanFilter1D
        rng = np.random.default_rng(10)
        # True signal + noise
        true_pos = np.linspace(0, -30, 36)
        obs = true_pos + rng.normal(0, 5.0, 36)
        kf = KalmanFilter1D(process_noise=1.0, observation_noise=5.0)
        smoothed = kf.smooth(obs)
        # Smoothed residuals should be smaller than raw residuals
        raw_err = np.var(obs - true_pos)
        smt_err = np.var(smoothed - true_pos)
        self.assertLess(smt_err, raw_err)

    def test_smoother_shape(self):
        from scripts.erosion.kalman import KalmanFilter1D
        kf = KalmanFilter1D(process_noise=1.0, observation_noise=5.0)
        obs = np.random.randn(24)
        smoothed = kf.smooth(obs)
        self.assertEqual(smoothed.shape, obs.shape)

    def test_kalman_smoother_class(self):
        from scripts.erosion.kalman import KalmanSmoother
        smoother = KalmanSmoother(CFG)
        self.assertIsNotNone(smoother)


# ---------------------------------------------------------------------------
# Forecast — Bayesian LSTM
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestBayesianLSTM(unittest.TestCase):
    def setUp(self):
        from scripts.forecast.bayesian_lstm import build_bayesian_lstm
        self.model = build_bayesian_lstm(CFG)
        self.model.eval()

    def test_model_init(self):
        self.assertIsNotNone(self.model)

    def test_forward_shape(self):
        """Output shape should be (batch, horizon_months)."""
        seq_len = CFG["forecast"]["lstm"]["sequence_length"]
        batch = 4
        x = torch.randn(batch, seq_len, 1)  # 1 feature: position
        with torch.no_grad():
            out = self.model(x)
        n_horizons = len(CFG["forecast"]["lstm"]["horizon_months"])
        self.assertEqual(out.shape, (batch, n_horizons))

    def test_mc_dropout_variance(self):
        """MC Dropout predictions should have non-zero variance."""
        from scripts.forecast.bayesian_lstm import BayesianLSTM
        seq_len = CFG["forecast"]["lstm"]["sequence_length"]
        x = torch.randn(1, seq_len, 1)
        self.model.train()  # enable dropout
        preds = []
        with torch.no_grad():
            for _ in range(20):
                preds.append(self.model(x).numpy())
        preds = np.array(preds)  # (20, 1, n_horizons)
        variance = preds.var(axis=0)
        # At least some variance expected from dropout
        self.assertGreater(float(variance.max()), 0.0)

    def test_position_scaler(self):
        from scripts.forecast.bayesian_lstm import PositionScaler
        scaler = PositionScaler()
        rng = np.random.default_rng(99)
        data = rng.normal(50, 20, 100).astype(np.float32)
        scaled = scaler.fit_transform(data)
        self.assertAlmostEqual(float(scaled.mean()), 0.0, delta=0.01)
        self.assertAlmostEqual(float(scaled.std()), 1.0, delta=0.05)
        restored = scaler.inverse_transform(scaled)
        np.testing.assert_allclose(restored, data, rtol=1e-5)


# ---------------------------------------------------------------------------
# Uncertainty decomposition
# ---------------------------------------------------------------------------

class TestUncertaintyDecomposition(unittest.TestCase):
    def test_decompose(self):
        from scripts.forecast.uncertainty import decompose_uncertainty
        rng = np.random.default_rng(7)
        # (n_samples, n_timesteps) predictions
        preds = rng.normal(0, 1, (30, 12)).astype(np.float32)
        result = decompose_uncertainty(preds)
        self.assertIn("epistemic", result)
        self.assertIn("aleatoric", result)
        # Both components should be non-negative
        self.assertTrue(np.all(result["epistemic"] >= 0))

    def test_calibration_error_range(self):
        from scripts.forecast.uncertainty import compute_calibration_error
        rng = np.random.default_rng(8)
        y_true = rng.normal(0, 1, 200)
        y_mean = rng.normal(0, 1, 200)
        y_std  = np.abs(rng.normal(1, 0.1, 200))
        ece = compute_calibration_error(y_true, y_mean, y_std)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)


if __name__ == "__main__":
    unittest.main()
