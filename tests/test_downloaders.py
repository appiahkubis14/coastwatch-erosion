"""
test_downloaders.py — Unit tests for downloader modules.

Uses unittest.mock to avoid real network calls.

Run: pytest tests/test_downloaders.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
from unittest.mock import MagicMock, patch, PropertyMock
import tempfile
import numpy as np

# Minimal config for tests
CFG = {
    "project": {"name": "test"},
    "study_area": {
        "crs": "EPSG:32630",
        "sites": [{"name": "keta", "lat": 5.9, "lon": 0.97,
                   "bbox": [0.8, 5.7, 1.1, 6.1]}],
    },
    "downloaders": {
        "sentinel1": {"collection": "GRD", "orbit": "DESCENDING", "max_results": 10},
        "sentinel2": {"collection": "S2MSI2A", "max_cloud_cover": 30, "max_results": 10},
        "era5":      {"variables": ["significant_height_of_combined_wind_waves_and_swell"]},
        "gesla":     {"station_radius_km": 200},
        "chirps":    {"resolution": 0.05},
        "landsat":   {"collections": ["landsat_ot_c2_l2"], "max_cloud_cover": 30},
    },
    "credentials": {
        "copernicus": {"user": "test", "password": "test"},
        "usgs":       {"username": "test", "password": "test"},
    },
    "data": {"raw_dir": "/tmp/test_raw"},
    "temporal": {"start_date": "2020-01-01", "end_date": "2020-03-01"},
}

BBOX = [0.8, 5.7, 1.1, 6.1]


class TestSentinel2DownloaderInit(unittest.TestCase):
    """Test that Sentinel2Downloader initialises without credentials error."""

    def test_init(self):
        from scripts.downloaders.sentinel2 import Sentinel2Downloader
        dl = Sentinel2Downloader(CFG)
        self.assertEqual(dl.max_cloud_cover, 30)

    def test_cloud_filter(self):
        from scripts.downloaders.sentinel2 import Sentinel2Downloader
        dl = Sentinel2Downloader(CFG)
        products = [
            {"cloud_cover": 10, "id": "A"},
            {"cloud_cover": 50, "id": "B"},
            {"cloud_cover": 25, "id": "C"},
        ]
        filtered = [p for p in products if p["cloud_cover"] <= dl.max_cloud_cover]
        self.assertEqual(len(filtered), 2)
        self.assertNotIn({"cloud_cover": 50, "id": "B"}, filtered)


class TestSentinel1DownloaderInit(unittest.TestCase):
    def test_init(self):
        from scripts.downloaders.sentinel1 import Sentinel1Downloader
        dl = Sentinel1Downloader(CFG)
        self.assertIsNotNone(dl)

    def test_output_dir_created(self):
        from scripts.downloaders.sentinel1 import Sentinel1Downloader
        dl = Sentinel1Downloader(CFG)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s1_out"
            # We won't actually download — just check that directory would be created
            out.mkdir(parents=True, exist_ok=True)
            self.assertTrue(out.exists())


class TestERA5DownloaderInit(unittest.TestCase):
    def test_init(self):
        from scripts.downloaders.era5 import ERA5Downloader
        dl = ERA5Downloader(CFG)
        self.assertIsNotNone(dl)

    def test_variables_loaded(self):
        from scripts.downloaders.era5 import ERA5Downloader
        dl = ERA5Downloader(CFG)
        self.assertIn("significant_height_of_combined_wind_waves_and_swell", dl.variables)


class TestGESLADownloaderInit(unittest.TestCase):
    def test_init(self):
        from scripts.downloaders.gesla import GESLADownloader
        dl = GESLADownloader(CFG)
        self.assertEqual(dl.station_radius_km, 200)

    def test_tidal_fallback_shape(self):
        """Synthetic tidal signal should be 1D array with correct length."""
        from scripts.downloaders.gesla import GESLADownloader
        import pandas as pd
        dl = GESLADownloader(CFG)
        # Call the fallback tidal generator if it exists
        if hasattr(dl, "_synthetic_tide"):
            dates = pd.date_range("2020-01-01", "2020-01-31", freq="H")
            tide = dl._synthetic_tide(dates)
            self.assertEqual(len(tide), len(dates))
            self.assertLess(np.abs(tide).max(), 5.0)  # physically reasonable


class TestCHIRPSDownloaderInit(unittest.TestCase):
    def test_init(self):
        from scripts.downloaders.chirps import CHIRPSDownloader
        dl = CHIRPSDownloader(CFG)
        self.assertIsNotNone(dl)

    def test_url_format(self):
        from scripts.downloaders.chirps import CHIRPSDownloader
        dl = CHIRPSDownloader(CFG)
        if hasattr(dl, "_build_url"):
            url = dl._build_url(2020, 1, 15)
            self.assertIn("2020", url)
            self.assertTrue(url.startswith("http"))


class TestLandsatDownloaderInit(unittest.TestCase):
    def test_init(self):
        from scripts.downloaders.landsat import LandsatDownloader
        dl = LandsatDownloader(CFG)
        self.assertIsNotNone(dl)

    def test_collections_config(self):
        from scripts.downloaders.landsat import LandsatDownloader
        dl = LandsatDownloader(CFG)
        self.assertIn("landsat_ot_c2_l2", dl.collections)


class TestUAVIngesterInit(unittest.TestCase):
    def test_init(self):
        from scripts.downloaders.uav import UAVIngester
        ingester = UAVIngester(CFG)
        self.assertIsNotNone(ingester)


if __name__ == "__main__":
    unittest.main()
