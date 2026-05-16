"""
features/sar_texture.py — SAR texture features via GLCM
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Computes Grey-Level Co-occurrence Matrix (GLCM) texture features from
Sentinel-1 SAR backscatter composites:

  - Entropy   (H): disorder / roughness → high over rough land, low over water
  - Contrast  (CON): intensity of local variations
  - Homogeneity (HOM): closeness of element distribution to diagonal (GLCM IDM)

These features help distinguish:
  ● Open water (low backscatter, low entropy, high homogeneity)
  ● Sandy beach (medium backscatter, medium entropy)
  ● Vegetation (high entropy, low homogeneity)

References:
  Haralick, R.M. et al. (1973). Textural Features for Image Classification.
  IEEE Transactions on Systems, Man and Cybernetics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from scipy.ndimage import generic_filter

from scripts.utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# GLCM computation (sliding window, pure NumPy)
# ---------------------------------------------------------------------------

def _glcm_features_window(patch: np.ndarray, n_levels: int = 64) -> np.ndarray:
    """Compute GLCM-based texture features for a flattened image patch.

    Called by :func:`scipy.ndimage.generic_filter` — receives the flattened
    neighbourhood window as 1-D array; must return a scalar per feature
    (we encode all features into a single call and use multiple passes).

    Args:
        patch: 1-D flattened patch values.
        n_levels: Number of grey-level bins.

    Returns:
        Scalar entropy value (for use with generic_filter).
    """
    # Reshape to 2-D
    sz = int(np.round(np.sqrt(len(patch))))
    img = patch.reshape(sz, sz).astype(np.int32)
    img = np.clip(img, 0, n_levels - 1)

    # Build GLCM (horizontal pairs)
    glcm = np.zeros((n_levels, n_levels), dtype=np.float64)
    rows, cols = img[:-1, :], img[1:, :]
    for i, j in zip(rows.ravel(), cols.ravel()):
        glcm[i, j] += 1.0

    # Symmetrise
    glcm += glcm.T
    total = glcm.sum()
    if total == 0:
        return 0.0
    glcm /= total

    # Entropy
    with np.errstate(divide="ignore"):
        h = -np.sum(glcm * np.log2(glcm + 1e-10))
    return float(h)


def compute_entropy(
    arr: np.ndarray,
    window: int = 9,
    n_levels: int = 64,
) -> np.ndarray:
    """Compute GLCM Entropy in a sliding window.

    Args:
        arr: 2-D SAR backscatter array (quantised to [0, n_levels]).
        window: Square window size (odd).
        n_levels: Number of grey levels.

    Returns:
        Entropy map (same shape as ``arr``).
    """
    # Quantise
    q_min, q_max = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
    q_max = q_max if q_max > q_min else q_min + 1
    quantised = np.clip(
        ((arr - q_min) / (q_max - q_min) * (n_levels - 1)).astype(np.int32),
        0, n_levels - 1,
    )

    ent = generic_filter(
        quantised.astype(np.float64),
        function=_glcm_features_window,
        size=window,
        mode="reflect",
        extra_arguments=(n_levels,),
    )
    return ent.astype(np.float32)


def compute_contrast(arr: np.ndarray, window: int = 9) -> np.ndarray:
    """Estimate local contrast via variance in a sliding window.

    A full GLCM contrast is expensive; local variance is a fast, equivalent
    proxy used in operational SAR processing.

    Args:
        arr: 2-D float SAR array.
        window: Window size.

    Returns:
        Contrast map.
    """
    from scipy.ndimage import uniform_filter
    mean = uniform_filter(arr.astype(np.float64), window)
    mean_sq = uniform_filter(arr.astype(np.float64) ** 2, window)
    contrast = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))
    return contrast.astype(np.float32)


def compute_homogeneity(arr: np.ndarray, window: int = 9, n_levels: int = 64) -> np.ndarray:
    """Compute GLCM IDM (Inverse Difference Moment) as homogeneity proxy.

    Equivalent to ``1 / (1 + contrast²)`` in the local window.

    Args:
        arr: 2-D float SAR array.
        window: Window size.
        n_levels: Grey levels.

    Returns:
        Homogeneity map in [0, 1].
    """
    contrast = compute_contrast(arr, window)
    homogeneity = 1.0 / (1.0 + contrast ** 2)
    return homogeneity.astype(np.float32)


# ---------------------------------------------------------------------------
# SARTextureExtractor
# ---------------------------------------------------------------------------

class SARTextureExtractor:
    """Compute SAR texture features from Sentinel-1 composite GeoTIFFs.

    Args:
        window_size: Sliding window for texture computation.
        output_dir: Output directory for texture GeoTIFFs.
        features: List of features to compute. Supported:
                  ``["entropy", "contrast", "homogeneity"]``.
    """

    FEATURE_FNS = {
        "entropy":     compute_entropy,
        "contrast":    compute_contrast,
        "homogeneity": compute_homogeneity,
    }

    def __init__(
        self,
        window_size: int = 9,
        output_dir: Optional[Path] = None,
        features: Optional[List[str]] = None,
    ) -> None:
        self.window_size = window_size
        self.output_dir = Path(output_dir or "data/features/sar_texture")
        self.features = features or ["entropy", "contrast", "homogeneity"]
        ensure_dir(self.output_dir)

        for f in self.features:
            if f not in self.FEATURE_FNS:
                raise ValueError(f"Unknown SAR texture feature '{f}'. "
                                 f"Choose from {list(self.FEATURE_FNS)}")

    # ------------------------------------------------------------------
    def extract(self, sar_path: Path, date_tag: str, polarisation: str = "VV") -> Dict[str, Path]:
        """Extract texture features from one SAR composite.

        Args:
            sar_path: Path to SAR backscatter GeoTIFF (float32, dB or linear).
            date_tag: Date tag for output filenames.
            polarisation: ``"VV"`` or ``"VH"``.

        Returns:
            Mapping from feature name → output path.
        """
        with rasterio.open(sar_path) as src:
            data = src.read(1).astype(np.float32)
            nodata = src.nodata
            profile = src.profile.copy()

        # Convert dB to linear if needed
        in_db = data.min() < -5.0
        if in_db:
            linear = 10 ** (data / 10.0)
        else:
            linear = data.copy()

        if nodata is not None:
            linear = np.where(data == nodata, np.nan, linear)

        # Fill NaN with local mean for texture computation
        nan_mask = np.isnan(linear)
        linear_filled = np.where(nan_mask, np.nanmean(linear), linear)

        outputs: Dict[str, Path] = {}

        for feat_name in self.features:
            out_path = self.output_dir / f"sar_{polarisation}_{feat_name}_{date_tag}.tif"

            if out_path.exists():
                outputs[feat_name] = out_path
                continue

            logger.debug("Computing SAR %s %s %s…", polarisation, feat_name, date_tag)

            fn = self.FEATURE_FNS[feat_name]
            feat_arr = fn(linear_filled, self.window_size)

            # Restore NaN → nodata
            feat_arr = np.where(nan_mask, -9999.0, feat_arr)

            feat_profile = profile.copy()
            feat_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")

            with rasterio.open(out_path, "w", **feat_profile) as dst:
                dst.write(feat_arr, 1)

            outputs[feat_name] = out_path
            logger.debug("SAR texture %s → %s", feat_name, out_path.name)

        return outputs

    # ------------------------------------------------------------------
    def extract_batch(
        self,
        sar_paths: List[Path],
        date_tags: List[str],
        polarisation: str = "VV",
    ) -> List[Dict[str, Path]]:
        """Extract texture features for a list of SAR composites.

        Args:
            sar_paths: Input SAR GeoTIFF paths.
            date_tags: Corresponding date tags.
            polarisation: SAR polarisation.

        Returns:
            List of feature dicts (one per scene).
        """
        results: List[Dict[str, Path]] = []
        for path, tag in zip(sar_paths, date_tags):
            try:
                results.append(self.extract(path, tag, polarisation))
            except Exception as exc:
                logger.error("SAR texture failed for %s: %s", path.name, exc)
                results.append({})
        logger.info("SAR texture extracted for %d composites", len(results))
        return results
