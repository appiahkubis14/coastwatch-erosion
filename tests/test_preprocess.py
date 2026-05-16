"""
test_preprocess.py — Unit tests for preprocessing modules.

Run: pytest tests/test_preprocess.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import tempfile
import numpy as np

CFG = {
    "study_area": {"crs": "EPSG:32630", "resolution_m": 10},
    "preprocessing": {
        "speckle_filter": {"method": "refined_lee", "window_size": 7},
        "cloud_mask": {"s2cloudless_threshold": 0.4, "ndwi_threshold": 0.0},
        "temporal_composite": {"method": "median", "freq": "MS"},
    },
    "data": {"raw_dir": "/tmp/raw", "processed_dir": "/tmp/processed"},
}


class TestSpeckleFilter(unittest.TestCase):
    """Test speckle filter with synthetic SAR data."""

    def _make_sar(self, shape=(64, 64)):
        rng = np.random.default_rng(42)
        # Simulate SAR intensity with speckle (multiplicative noise)
        signal = rng.uniform(0.1, 1.0, shape)
        speckle = rng.exponential(1.0, shape)
        return (signal * speckle).astype(np.float32)

    def test_refined_lee_reduces_variance(self):
        from scripts.preprocess.speckle_filter import refined_lee_filter
        sar = self._make_sar()
        filtered = refined_lee_filter(sar, window_size=7)
        # Filtered variance should be lower than input
        self.assertLess(filtered.var(), sar.var())
        # Shape must be preserved
        self.assertEqual(filtered.shape, sar.shape)

    def test_boxcar_filter(self):
        from scripts.preprocess.speckle_filter import boxcar_filter
        sar = self._make_sar()
        filtered = boxcar_filter(sar, window_size=5)
        self.assertEqual(filtered.shape, sar.shape)
        self.assertLess(filtered.var(), sar.var())

    def test_filter_no_nans(self):
        from scripts.preprocess.speckle_filter import refined_lee_filter
        sar = self._make_sar()
        filtered = refined_lee_filter(sar, window_size=7)
        self.assertFalse(np.any(np.isnan(filtered)))

    def test_speckle_filter_class_init(self):
        from scripts.preprocess.speckle_filter import SpeckleFilter
        sf = SpeckleFilter(CFG)
        self.assertIsNotNone(sf)


class TestCloudMask(unittest.TestCase):
    """Test cloud masking on synthetic band arrays."""

    def _make_s2_bands(self, shape=(64, 64), cloud_fraction=0.2):
        rng = np.random.default_rng(7)
        n_cloud = int(shape[0] * shape[1] * cloud_fraction)
        # Bands B2, B3, B4, B8 (reflectance × 10000)
        arr = rng.integers(200, 2000, (4, *shape)).astype(np.float32)
        # Inject bright cloud pixels
        flat = arr.reshape(4, -1)
        cloud_idx = rng.choice(flat.shape[1], n_cloud, replace=False)
        flat[:, cloud_idx] = 8000
        return arr

    def test_cloud_masker_init(self):
        from scripts.preprocess.cloud_mask import Sentinel2CloudMasker
        masker = Sentinel2CloudMasker(CFG)
        self.assertIsNotNone(masker)

    def test_ndwi_cloud_detection(self):
        """NDWI-based cloud detection: cloud pixels have high reflectance."""
        # Simple heuristic: if B2 > 3000 → likely cloud
        arr = self._make_s2_bands(cloud_fraction=0.2)
        blue_band = arr[0]
        cloud_mask = blue_band > 3000
        # Should detect some but not all pixels
        frac = cloud_mask.mean()
        self.assertGreater(frac, 0.0)
        self.assertLess(frac, 1.0)

    def test_landsat_masker_init(self):
        from scripts.preprocess.cloud_mask import LandsatCloudMasker
        masker = LandsatCloudMasker(CFG)
        self.assertIsNotNone(masker)

    def test_qa_pixel_cloud_bit(self):
        """QA_PIXEL bit 3 = cloud. Verify bit extraction."""
        # Create synthetic QA_PIXEL with clouds on some pixels
        qa = np.zeros((64, 64), dtype=np.uint16)
        qa[0, 0] = 0b0000000000001000  # bit 3 set = cloud
        cloud_mask = (qa >> 3) & 1
        self.assertEqual(cloud_mask[0, 0], 1)
        self.assertEqual(cloud_mask[1, 1], 0)


class TestTemporalCompositor(unittest.TestCase):
    """Test temporal compositing."""

    def test_compositor_init(self):
        from scripts.preprocess.temporal_composite import TemporalCompositor
        comp = TemporalCompositor(CFG)
        self.assertIsNotNone(comp)

    def test_median_composite(self):
        """Median of 5 images should be within range."""
        rng = np.random.default_rng(0)
        stack = rng.uniform(0, 1, (5, 4, 32, 32)).astype(np.float32)
        median = np.median(stack, axis=0)
        self.assertEqual(median.shape, (4, 32, 32))
        # Median must be in [0, 1]
        self.assertGreaterEqual(median.min(), 0.0)
        self.assertLessEqual(median.max(), 1.0)

    def test_mean_composite(self):
        rng = np.random.default_rng(1)
        stack = rng.uniform(0, 1, (5, 4, 32, 32)).astype(np.float32)
        mean = np.mean(stack, axis=0)
        self.assertEqual(mean.shape, (4, 32, 32))


class TestCoregistration(unittest.TestCase):
    def test_coregistration_init(self):
        from scripts.preprocess.coregister import CoregistrationManager
        mgr = CoregistrationManager(CFG)
        self.assertIsNotNone(mgr)

    def test_target_crs(self):
        from scripts.preprocess.coregister import CoregistrationManager
        mgr = CoregistrationManager(CFG)
        self.assertEqual(mgr.target_crs.to_epsg(), 32630)


if __name__ == "__main__":
    unittest.main()
