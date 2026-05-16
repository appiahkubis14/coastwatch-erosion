"""
test_model.py — Unit tests for Swin-UNETR model, loss functions, and metrics.

Run: pytest tests/test_model.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

CFG = {
    "model": {
        "name": "swin_unetr",
        "in_channels": 12,
        "out_channels": 2,
        "embed_dim": 48,        # smaller for faster tests
        "depths": [2, 2, 2, 2],
        "num_heads": [3, 6, 12, 24],
        "window_size": 7,
        "mlp_ratio": 4.0,
        "drop_rate": 0.0,
        "attn_drop_rate": 0.0,
        "drop_path_rate": 0.1,
        "patch_size": 4,
    },
    "training": {
        "loss": {
            "focal_weight": 0.4,
            "dice_weight": 0.3,
            "boundary_weight": 0.3,
            "focal_alpha": 0.25,
            "focal_gamma": 2.0,
        }
    },
}

BATCH, C, H, W = 2, 12, 128, 128


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestSwinUNETR(unittest.TestCase):
    """Test Swin-UNETR model forward pass."""

    @classmethod
    def setUpClass(cls):
        from scripts.models.swin_unetr import build_swin_unetr
        cls.model = build_swin_unetr(CFG)
        cls.model.eval()
        cls.x = torch.randn(BATCH, C, H, W)

    def test_output_shape(self):
        """Output spatial dims must match input."""
        with torch.no_grad():
            out = self.model(self.x)
        self.assertEqual(out.shape, (BATCH, 2, H, W))

    def test_output_channels(self):
        """Two output channels for binary segmentation."""
        with torch.no_grad():
            out = self.model(self.x)
        self.assertEqual(out.shape[1], 2)

    def test_no_nan_in_output(self):
        """No NaN values in output logits."""
        with torch.no_grad():
            out = self.model(self.x)
        self.assertFalse(torch.any(torch.isnan(out)).item())

    def test_softmax_sums_to_one(self):
        """Softmax over channels should sum to 1."""
        with torch.no_grad():
            out = self.model(self.x)
            probs = torch.softmax(out, dim=1)
        channel_sum = probs.sum(dim=1)
        np.testing.assert_allclose(channel_sum.numpy(), 1.0, atol=1e-5)

    def test_predict_proba(self):
        from scripts.models.swin_unetr import predict_proba
        with torch.no_grad():
            probs = predict_proba(self.model, self.x)
        self.assertEqual(probs.shape, (BATCH, H, W))
        self.assertTrue(torch.all(probs >= 0.0))
        self.assertTrue(torch.all(probs <= 1.0))

    def test_parameter_count(self):
        """Model should have a reasonable number of parameters."""
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        # With embed_dim=48 the model should have > 1M parameters
        self.assertGreater(n_params, 1_000_000)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestLossFunctions(unittest.TestCase):
    def _make_batch(self, n_pos=0.5):
        rng = np.random.default_rng(42)
        logits = torch.from_numpy(
            rng.normal(0, 1, (BATCH, 2, H, W)).astype(np.float32)
        )
        # Binary labels
        labels = (rng.random((BATCH, H, W)) < n_pos).astype(np.int64)
        labels = torch.from_numpy(labels)
        return logits, labels

    def test_focal_loss_positive(self):
        from scripts.models.losses import FocalLoss
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
        logits, labels = self._make_batch()
        loss = loss_fn(logits, labels)
        self.assertGreater(float(loss), 0.0)
        self.assertFalse(torch.isnan(loss))

    def test_dice_loss_range(self):
        from scripts.models.losses import DiceLoss
        loss_fn = DiceLoss()
        logits, labels = self._make_batch()
        loss = loss_fn(logits, labels)
        self.assertGreaterEqual(float(loss), 0.0)
        self.assertLessEqual(float(loss), 1.0)

    def test_combined_loss_positive(self):
        from scripts.models.losses import CombinedShorelineLoss
        loss_fn = CombinedShorelineLoss(CFG)
        logits, labels = self._make_batch()
        loss = loss_fn(logits, labels)
        self.assertGreater(float(loss), 0.0)
        self.assertFalse(torch.isnan(loss))

    def test_loss_decreases_with_perfect_pred(self):
        """Loss should be near 0 for near-perfect predictions."""
        from scripts.models.losses import DiceLoss
        loss_fn = DiceLoss()
        labels = torch.zeros((BATCH, H, W), dtype=torch.long)
        # Perfect land prediction: large logit for class 0
        logits = torch.zeros(BATCH, 2, H, W)
        logits[:, 0, :, :] = 10.0
        logits[:, 1, :, :] = -10.0
        loss = loss_fn(logits, labels)
        self.assertLess(float(loss), 0.1)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        from scripts.models.metrics import binary_metrics
        y_true = np.ones((100, 100), dtype=np.float32)
        y_pred = np.ones((100, 100), dtype=np.float32)
        m = binary_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["iou"], 1.0, places=4)
        self.assertAlmostEqual(m["f1"],  1.0, places=4)

    def test_all_wrong_prediction(self):
        from scripts.models.metrics import binary_metrics
        y_true = np.ones((100,), dtype=np.float32)
        y_pred = np.zeros((100,), dtype=np.float32)
        m = binary_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["iou"], 0.0, places=4)
        self.assertAlmostEqual(m["f1"],  0.0, places=4)

    def test_metric_range(self):
        from scripts.models.metrics import binary_metrics
        rng = np.random.default_rng(5)
        y_true = rng.integers(0, 2, (200,)).astype(np.float32)
        y_pred = rng.uniform(0, 1, (200,)).astype(np.float32)
        m = binary_metrics(y_true, y_pred)
        for key in ["iou", "f1", "precision", "recall"]:
            self.assertGreaterEqual(m[key], 0.0)
            self.assertLessEqual(m[key], 1.0)

    def test_metric_accumulator(self):
        from scripts.models.metrics import MetricAccumulator
        acc = MetricAccumulator()
        rng = np.random.default_rng(3)
        for _ in range(5):
            y_true = rng.integers(0, 2, (50,)).astype(np.float32)
            y_pred = rng.uniform(0, 1, (50,)).astype(np.float32)
            from scripts.models.metrics import binary_metrics
            m = binary_metrics(y_true, y_pred)
            acc.update(m)
        means = acc.mean()
        for key in ["iou", "f1"]:
            self.assertIn(key, means)
            self.assertGreaterEqual(means[key], 0.0)
            self.assertLessEqual(means[key], 1.0)


if __name__ == "__main__":
    unittest.main()
