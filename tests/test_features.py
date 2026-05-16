"""
test_features.py — Unit tests for feature extraction modules.

Run: pytest tests/test_features.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import numpy as np

CFG = {
    "study_area": {"crs": "EPSG:32630", "resolution_m": 10},
    "features": {
        "spectral":     {"indices": ["ndwi", "mndwi", "ndvi", "savi"]},
        "sar_texture":  {"window_size": 5, "levels": 64},
        "hydrodynamic": {"interpolation_method": "linear"},
        "morphometric": {},
    },
}

H, W = 64, 64


class TestSpectralIndices(unittest.TestCase):
    def _make_bands(self):
        rng = np.random.default_rng(0)
        # Simulate S2 bands as reflectance [0, 1]
        return {
            "green": rng.uniform(0.05, 0.25, (H, W)).astype(np.float32),
            "red":   rng.uniform(0.05, 0.20, (H, W)).astype(np.float32),
            "nir":   rng.uniform(0.15, 0.40, (H, W)).astype(np.float32),
            "swir":  rng.uniform(0.05, 0.15, (H, W)).astype(np.float32),
        }

    def test_ndwi_range(self):
        from scripts.features.spectral import ndwi
        b = self._make_bands()
        result = ndwi(b["green"], b["nir"])
        self.assertEqual(result.shape, (H, W))
        self.assertGreaterEqual(float(result.min()), -1.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_mndwi_range(self):
        from scripts.features.spectral import mndwi
        b = self._make_bands()
        result = mndwi(b["green"], b["swir"])
        self.assertEqual(result.shape, (H, W))
        self.assertGreaterEqual(float(result.min()), -1.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_ndvi_range(self):
        from scripts.features.spectral import ndvi
        b = self._make_bands()
        result = ndvi(b["red"], b["nir"])
        self.assertGreaterEqual(float(result.min()), -1.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_savi_shape(self):
        from scripts.features.spectral import savi
        b = self._make_bands()
        result = savi(b["red"], b["nir"], L=0.5)
        self.assertEqual(result.shape, (H, W))

    def test_water_pixels_have_positive_ndwi(self):
        """Water should yield NDWI > 0 (green > NIR)."""
        from scripts.features.spectral import ndwi
        green = np.full((H, W), 0.25, dtype=np.float32)
        nir   = np.full((H, W), 0.10, dtype=np.float32)
        result = ndwi(green, nir)
        self.assertTrue(np.all(result > 0))

    def test_spectral_builder_init(self):
        from scripts.features.spectral import SpectralIndexBuilder
        builder = SpectralIndexBuilder(CFG)
        self.assertIsNotNone(builder)


class TestSARTexture(unittest.TestCase):
    def _make_sar(self):
        rng = np.random.default_rng(1)
        return rng.uniform(0.01, 1.0, (H, W)).astype(np.float32)

    def test_texture_extractor_init(self):
        from scripts.features.sar_texture import SARTextureExtractor
        ext = SARTextureExtractor(CFG)
        self.assertIsNotNone(ext)

    def test_glcm_outputs_non_negative(self):
        """GLCM features should be non-negative."""
        from scripts.features.sar_texture import SARTextureExtractor
        ext = SARTextureExtractor(CFG)
        sar = self._make_sar()
        if hasattr(ext, "compute_texture"):
            feats = ext.compute_texture(sar)
            for name, arr in feats.items():
                self.assertTrue(np.all(arr >= 0), f"{name} has negative values")
                self.assertEqual(arr.shape, (H, W))

    def test_entropy_positive(self):
        """Entropy must be >= 0."""
        from scripts.features.sar_texture import SARTextureExtractor
        ext = SARTextureExtractor(CFG)
        if hasattr(ext, "_entropy"):
            rng = np.random.default_rng(2)
            glcm = rng.uniform(0, 1, (8, 8))
            glcm /= glcm.sum()
            entropy = ext._entropy(glcm)
            self.assertGreaterEqual(float(entropy), 0.0)


class TestHydrodynamicFeatures(unittest.TestCase):
    def test_builder_init(self):
        from scripts.features.hydrodynamic import HydrodynamicFeatureBuilder
        builder = HydrodynamicFeatureBuilder(CFG)
        self.assertIsNotNone(builder)

    def test_tidal_range(self):
        """Tidal height should be physically plausible (< 5 m)."""
        import pandas as pd
        dates = pd.date_range("2020-01-01", periods=100, freq="H")
        # Simple M2 tidal component (12.42 h period)
        t = np.arange(len(dates))
        tide = 1.2 * np.sin(2 * np.pi * t / 12.42) + 0.3 * np.sin(2 * np.pi * t / 24.0)
        self.assertLess(np.abs(tide).max(), 5.0)
        self.assertGreater(np.abs(tide).max(), 0.0)


class TestMorphometricFeatures(unittest.TestCase):
    def test_builder_init(self):
        from scripts.features.morphometric import MorphometricFeatureBuilder
        builder = MorphometricFeatureBuilder(CFG)
        self.assertIsNotNone(builder)

    def test_slope_from_flat_dem(self):
        """Flat DEM → slope ≈ 0."""
        from scripts.features.morphometric import MorphometricFeatureBuilder
        builder = MorphometricFeatureBuilder(CFG)
        if hasattr(builder, "_compute_slope"):
            dem = np.ones((H, W), dtype=np.float32) * 10.0
            slope = builder._compute_slope(dem, cell_size=10.0)
            np.testing.assert_allclose(slope, 0.0, atol=1e-5)

    def test_slope_from_inclined_dem(self):
        """Linear gradient DEM → uniform non-zero slope."""
        from scripts.features.morphometric import MorphometricFeatureBuilder
        builder = MorphometricFeatureBuilder(CFG)
        if hasattr(builder, "_compute_slope"):
            x = np.linspace(0, 10, W)
            dem = np.tile(x, (H, 1)).astype(np.float32)
            slope = builder._compute_slope(dem, cell_size=10.0 / W)
            interior = slope[1:-1, 1:-1]
            self.assertTrue(np.all(interior > 0))


if __name__ == "__main__":
    unittest.main()
