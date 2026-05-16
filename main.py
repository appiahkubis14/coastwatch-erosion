#!/usr/bin/env python3
"""
main.py — CLI orchestrator for the Coastal Erosion Digital Twin pipeline.

Usage examples
--------------
# Run the full pipeline end-to-end
python main.py --config config.yaml --steps all

# Download data only
python main.py --steps download

# Preprocess → features → labels
python main.py --steps preprocess features labels

# Train the Swin-UNETR model
python main.py --steps train

# Run inference on new imagery
python main.py --steps infer --site keta

# Compute erosion rates + forecasts
python main.py --steps erosion forecast

# Validate and build dashboard
python main.py --steps validate dashboard

# Export STAC catalogue and COGs
python main.py --steps export

Author  : Samuel Appiah Kubi
Project : Coastal Erosion Digital Twin
License : MIT
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List

import yaml

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Step registry
# ---------------------------------------------------------------------------

STEPS_ALL = [
    "download",
    "preprocess",
    "features",
    "labels",
    "train",
    "infer",
    "erosion",
    "forecast",
    "validate",
    "export",
    "dashboard",
]


# ---------------------------------------------------------------------------
# Step implementations
# ---------------------------------------------------------------------------

def step_download(cfg: dict, args: argparse.Namespace) -> None:
    """Download Sentinel-1/2, Landsat, ERA5, GESLA, CHIRPS."""
    from scripts.utils import get_logger
    log = get_logger("download")
    log.info("Starting data download …")

    data_dir = Path(cfg["data"]["raw_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    sites = cfg.get("study_area", {}).get("sites", [])
    if args.site:
        sites = [s for s in sites if s["name"].lower() == args.site.lower()]
        if not sites:
            log.error("Site '%s' not found in config.", args.site)
            sys.exit(1)

    start_date = cfg["temporal"]["start_date"]
    end_date   = cfg["temporal"]["end_date"]

    for site in sites:
        log.info("Downloading data for site: %s", site["name"])
        bbox = site["bbox"]

        if "sentinel1" not in args.skip:
            from scripts.downloaders.sentinel1 import Sentinel1Downloader
            dl = Sentinel1Downloader(cfg)
            dl.download(bbox, start_date, end_date, output_dir=data_dir / "sentinel1" / site["name"])

        if "sentinel2" not in args.skip:
            from scripts.downloaders.sentinel2 import Sentinel2Downloader
            dl = Sentinel2Downloader(cfg)
            dl.download(bbox, start_date, end_date, output_dir=data_dir / "sentinel2" / site["name"])

        if "landsat" not in args.skip:
            from scripts.downloaders.landsat import LandsatDownloader
            dl = LandsatDownloader(cfg)
            dl.download(bbox, start_date, end_date, output_dir=data_dir / "landsat" / site["name"])

        if "era5" not in args.skip:
            from scripts.downloaders.era5 import ERA5Downloader
            dl = ERA5Downloader(cfg)
            dl.download(bbox, start_date, end_date, output_dir=data_dir / "era5")

        if "gesla" not in args.skip:
            from scripts.downloaders.gesla import GESLADownloader
            dl = GESLADownloader(cfg)
            dl.download(site, output_dir=data_dir / "gesla")

        if "chirps" not in args.skip:
            from scripts.downloaders.chirps import CHIRPSDownloader
            dl = CHIRPSDownloader(cfg)
            dl.download(bbox, start_date, end_date, output_dir=data_dir / "chirps")

    log.info("Download complete.")


def step_preprocess(cfg: dict, args: argparse.Namespace) -> None:
    """Coregistration, cloud masking, speckle filtering, temporal compositing."""
    from scripts.utils import get_logger
    log = get_logger("preprocess")
    log.info("Starting preprocessing …")

    data_dir  = Path(cfg["data"]["raw_dir"])
    proc_dir  = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    sites = _filter_sites(cfg, args)

    for site in sites:
        log.info("Preprocessing site: %s", site["name"])

        # Cloud masking
        from scripts.preprocess.cloud_mask import Sentinel2CloudMasker, LandsatCloudMasker
        s2_masker = Sentinel2CloudMasker(cfg)
        s2_masker.process_directory(
            data_dir / "sentinel2" / site["name"],
            proc_dir / "sentinel2_masked" / site["name"],
        )
        lsat_masker = LandsatCloudMasker(cfg)
        lsat_masker.process_directory(
            data_dir / "landsat" / site["name"],
            proc_dir / "landsat_masked" / site["name"],
        )

        # Speckle filtering
        from scripts.preprocess.speckle_filter import SpeckleFilter
        spk = SpeckleFilter(cfg)
        spk.process_directory(
            data_dir / "sentinel1" / site["name"],
            proc_dir / "sentinel1_filtered" / site["name"],
        )

        # Coregistration
        from scripts.preprocess.coregister import CoregistrationManager
        coreg = CoregistrationManager(cfg)
        coreg.coregister_site(site, data_dir=data_dir, proc_dir=proc_dir)

        # Temporal composites
        from scripts.preprocess.temporal_composite import TemporalCompositor
        comp = TemporalCompositor(cfg)
        comp.build_monthly_composites(
            proc_dir / "sentinel2_masked" / site["name"],
            proc_dir / "composites" / site["name"],
        )

    log.info("Preprocessing complete.")


def step_features(cfg: dict, args: argparse.Namespace) -> None:
    """Build spectral, SAR texture, hydrodynamic, morphometric features."""
    from scripts.utils import get_logger
    log = get_logger("features")
    log.info("Building features …")

    proc_dir = Path(cfg["data"]["processed_dir"])
    feat_dir = Path(cfg["data"].get("features_dir", "data/features"))
    feat_dir.mkdir(parents=True, exist_ok=True)

    sites = _filter_sites(cfg, args)

    for site in sites:
        log.info("Features for site: %s", site["name"])

        from scripts.features.spectral import SpectralIndexBuilder
        SpectralIndexBuilder(cfg).process_directory(
            proc_dir / "composites" / site["name"],
            feat_dir / "spectral" / site["name"],
        )

        from scripts.features.sar_texture import SARTextureExtractor
        SARTextureExtractor(cfg).process_directory(
            proc_dir / "sentinel1_filtered" / site["name"],
            feat_dir / "sar_texture" / site["name"],
        )

        from scripts.features.hydrodynamic import HydrodynamicFeatureBuilder
        HydrodynamicFeatureBuilder(cfg).build(
            era5_dir=Path(cfg["data"]["raw_dir"]) / "era5",
            gesla_dir=Path(cfg["data"]["raw_dir"]) / "gesla",
            output_dir=feat_dir / "hydrodynamic" / site["name"],
            site=site,
        )

        from scripts.features.morphometric import MorphometricFeatureBuilder
        MorphometricFeatureBuilder(cfg).build(
            dem_path=Path(cfg["data"]["raw_dir"]) / "dem" / f"{site['name']}_dem.tif",
            output_dir=feat_dir / "morphometric" / site["name"],
        )

    log.info("Feature extraction complete.")


def step_labels(cfg: dict, args: argparse.Namespace) -> None:
    """Generate training labels from NDWI or import manual edits."""
    from scripts.utils import get_logger
    log = get_logger("labels")
    log.info("Generating labels …")

    proc_dir   = Path(cfg["data"]["processed_dir"])
    labels_dir = Path(cfg["data"].get("labels_dir", "data/labels"))
    labels_dir.mkdir(parents=True, exist_ok=True)

    sites = _filter_sites(cfg, args)

    for site in sites:
        log.info("Labels for site: %s", site["name"])

        from scripts.labels.generate_from_ndwi import NDWILabelGenerator
        gen = NDWILabelGenerator(cfg)
        gen.process_directory(
            proc_dir / "composites" / site["name"],
            labels_dir / site["name"],
        )

    log.info("Label generation complete.")


def step_train(cfg: dict, args: argparse.Namespace) -> None:
    """Train the Swin-UNETR model with spatial/temporal CV."""
    from scripts.utils import get_logger, get_device
    log = get_logger("train")
    log.info("Starting model training …")

    device = get_device()
    log.info("Device: %s", device)

    from scripts.train.train import train_model
    from scripts.train.spatial_cv import SpatialBlockCV

    feat_dir   = Path(cfg["data"].get("features_dir", "data/features"))
    labels_dir = Path(cfg["data"].get("labels_dir", "data/labels"))
    out_dir    = Path(cfg["data"].get("outputs_dir", "data/outputs")) / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_mode = cfg.get("training", {}).get("cv_mode", "spatial")

    if cv_mode == "spatial":
        cv = SpatialBlockCV(cfg)
        cv.run_cv(feat_dir, labels_dir, out_dir, device=device)
    else:
        from scripts.train.temporal_cv import TemporalHoldOutCV
        tcv = TemporalHoldOutCV(cfg)
        tcv.run(feat_dir, labels_dir, out_dir, device=device)

    log.info("Training complete. Checkpoints saved to %s", out_dir)


def step_infer(cfg: dict, args: argparse.Namespace) -> None:
    """Run sliding-window inference on new imagery."""
    from scripts.utils import get_logger, get_device
    log = get_logger("infer")
    log.info("Running inference …")

    device   = get_device()
    feat_dir = Path(cfg["data"].get("features_dir", "data/features"))
    out_dir  = Path(cfg["data"].get("outputs_dir", "data/outputs"))
    model_path = Path(cfg["data"].get("outputs_dir", "data/outputs")) / "models" / "best_model.pt"

    if not model_path.exists():
        log.error("No trained model found at %s — run --steps train first", model_path)
        sys.exit(1)

    from scripts.models.swin_unetr import build_swin_unetr
    import torch
    model = build_swin_unetr(cfg).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    from scripts.inference.sliding_window import SlidingWindowPredictor
    from scripts.inference.blend import tta_blend

    predictor = SlidingWindowPredictor(model, cfg, device=device)
    sites = _filter_sites(cfg, args)

    for site in sites:
        log.info("Inference for site: %s", site["name"])
        site_feat_dir = feat_dir / site["name"]
        prob_dir = out_dir / "probability_maps" / site["name"]
        prob_dir.mkdir(parents=True, exist_ok=True)
        predictor.predict_directory(site_feat_dir, prob_dir)

    # Shoreline extraction
    from scripts.inference.shoreline_extract import ShorelineExtractor
    extractor = ShorelineExtractor(cfg)
    for site in sites:
        extractor.extract_directory(
            out_dir / "probability_maps" / site["name"],
            out_dir / "shorelines" / site["name"],
        )

    log.info("Inference complete.")


def step_erosion(cfg: dict, args: argparse.Namespace) -> None:
    """Build transects, compute erosion rates, run Kalman smoother."""
    from scripts.utils import get_logger
    log = get_logger("erosion")
    log.info("Computing erosion rates …")

    out_dir = Path(cfg["data"].get("outputs_dir", "data/outputs"))
    sites   = _filter_sites(cfg, args)

    for site in sites:
        log.info("Erosion analysis for site: %s", site["name"])
        shore_dir = out_dir / "shorelines" / site["name"]
        eros_dir  = out_dir / "erosion_rates" / site["name"]
        eros_dir.mkdir(parents=True, exist_ok=True)

        from scripts.erosion.transects import TransectBuilder, TransectIntersector
        builder    = TransectBuilder(cfg)
        transects  = builder.build_from_shoreline_directory(shore_dir)
        builder.export_geojson(transects, eros_dir / "transects.geojson")

        intersector = TransectIntersector(cfg)
        timeseries  = intersector.build_timeseries(transects, shore_dir)

        from scripts.erosion.rates import ErosionRateCalculator
        calc  = ErosionRateCalculator(cfg)
        rates = calc.compute(timeseries)
        calc.save(rates, eros_dir / "erosion_rates.csv")

        from scripts.erosion.kalman import KalmanSmoother
        smoother  = KalmanSmoother(cfg)
        smoothed  = smoother.smooth_batch(timeseries)
        smoothed_path = eros_dir / "smoothed_timeseries.csv"
        smoothed.to_csv(smoothed_path, index=False)
        log.info("Smoothed timeseries → %s", smoothed_path)

    log.info("Erosion analysis complete.")


def step_forecast(cfg: dict, args: argparse.Namespace) -> None:
    """Train Bayesian LSTM and generate shoreline position forecasts."""
    from scripts.utils import get_logger, get_device
    log = get_logger("forecast")
    log.info("Running forecast …")

    device  = get_device()
    out_dir = Path(cfg["data"].get("outputs_dir", "data/outputs"))
    sites   = _filter_sites(cfg, args)

    from scripts.forecast.bayesian_lstm import (
        BayesianLSTMTrainer, MCDropoutForecaster, build_bayesian_lstm,
        ShorelineSequenceDataset, PositionScaler,
    )
    from scripts.forecast.uncertainty import (
        decompose_uncertainty, UncertaintyMapper, summarise_forecasts,
    )

    for site in sites:
        log.info("Forecast for site: %s", site["name"])
        ts_path = out_dir / "erosion_rates" / site["name"] / "smoothed_timeseries.csv"
        if not ts_path.exists():
            log.warning("No timeseries found for %s — run --steps erosion first", site["name"])
            continue

        import pandas as pd
        ts_df = pd.read_csv(ts_path)

        model = build_bayesian_lstm(cfg).to(device)
        trainer = BayesianLSTMTrainer(model, cfg, device=device)
        trainer.fit(ts_df)

        forecaster = MCDropoutForecaster(model, cfg, device=device)
        forecasts  = forecaster.forecast(ts_df)

        fc_dir = out_dir / "forecasts" / site["name"]
        fc_dir.mkdir(parents=True, exist_ok=True)
        summarise_forecasts(forecasts, fc_dir / "forecasts.csv")

    log.info("Forecast complete.")


def step_validate(cfg: dict, args: argparse.Namespace) -> None:
    """Run the full validation pipeline."""
    from scripts.utils import get_logger
    log = get_logger("validate")
    log.info("Running validation …")

    from scripts.validation.validate import run_validation
    project_root = Path(args.config).parent
    report = run_validation(
        project_root, cfg,
        spatial=not args.no_spatial_cv,
        temporal=not args.no_temporal_cv,
    )
    status = "✅ TARGETS MET" if report.target_met else "❌ Targets not yet met"
    log.info("Validation done. %s  IoU=%.3f  F1=%.3f",
             status, report.mean_iou, report.mean_f1)


def step_export(cfg: dict, args: argparse.Namespace) -> None:
    """Export COGs, GeoJSON, CSV, and STAC catalogue."""
    from scripts.utils import get_logger
    log = get_logger("export")
    log.info("Exporting outputs …")

    out_dir = Path(cfg["data"].get("outputs_dir", "data/outputs"))
    sites   = _filter_sites(cfg, args)

    from scripts.export.cog import COGExporter
    from scripts.export.geojson import ShorelineGeoJSONExporter, ErosionRateGeoJSONExporter
    from scripts.export.csv import CSVExporter
    from scripts.export.stac import STACCatalogBuilder

    for site in sites:
        log.info("Exporting site: %s", site["name"])

        # COGs
        cog_exporter = COGExporter(cfg)
        cog_exporter.export_directory(
            out_dir / "probability_maps" / site["name"],
            out_dir / "cogs" / site["name"],
        )

        # GeoJSON
        shore_exporter = ShorelineGeoJSONExporter(cfg)
        shore_exporter.export(
            out_dir / "shorelines" / site["name"],
            out_dir / "geojson" / site["name"],
        )

        rate_exporter = ErosionRateGeoJSONExporter(cfg)
        rate_exporter.export(
            out_dir / "erosion_rates" / site["name"] / "erosion_rates.csv",
            out_dir / "erosion_rates" / site["name"] / "transects.geojson",
            out_dir / "geojson" / site["name"] / "erosion_rates.geojson",
        )

        # CSV
        csv_exporter = CSVExporter(cfg)
        csv_exporter.export_all(out_dir / "erosion_rates" / site["name"], site["name"])

    # STAC
    stac_builder = STACCatalogBuilder(cfg)
    stac_builder.build(out_dir, sites)
    log.info("STAC catalogue written to %s", out_dir / "stac")

    log.info("Export complete.")


def step_dashboard(cfg: dict, args: argparse.Namespace) -> None:
    """Build the interactive Folium + Plotly dashboard."""
    from scripts.utils import get_logger
    log = get_logger("dashboard")
    log.info("Building dashboard …")

    from scripts.dashboard.dashboard import build_dashboard
    out_dir = Path(cfg["data"].get("outputs_dir", "data/outputs"))
    dash_path = build_dashboard(out_dir, cfg)
    log.info("Dashboard ready → %s", dash_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _filter_sites(cfg: dict, args: argparse.Namespace) -> list:
    sites = cfg.get("study_area", {}).get("sites", [])
    if args.site:
        sites = [s for s in sites if s["name"].lower() == args.site.lower()]
        if not sites:
            logger.error("Site '%s' not found in config.", args.site)
            sys.exit(1)
    return sites


STEP_FN = {
    "download":   step_download,
    "preprocess": step_preprocess,
    "features":   step_features,
    "labels":     step_labels,
    "train":      step_train,
    "infer":      step_infer,
    "erosion":    step_erosion,
    "forecast":   step_forecast,
    "validate":   step_validate,
    "export":     step_export,
    "dashboard":  step_dashboard,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="coastal_erosion",
        description="Coastal Erosion Digital Twin — ESA Copernicus pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --steps all
  python main.py --steps download preprocess features
  python main.py --steps train --config config.yaml
  python main.py --steps infer --site keta
  python main.py --steps erosion forecast validate dashboard export
""",
    )
    p.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    p.add_argument(
        "--steps", "-s",
        nargs="+",
        default=["all"],
        choices=STEPS_ALL + ["all"],
        metavar="STEP",
        help=(
            f"Pipeline steps to run. 'all' runs every step in order. "
            f"Available: {', '.join(STEPS_ALL)}"
        ),
    )
    p.add_argument(
        "--site",
        default=None,
        help="Restrict to a single study site (e.g. 'keta', 'grand_bassam')",
    )
    p.add_argument(
        "--skip",
        nargs="*",
        default=[],
        help="Sub-components to skip within a step (e.g. --skip sentinel1 era5)",
    )
    p.add_argument(
        "--no-spatial-cv",
        dest="no_spatial_cv",
        action="store_true",
        help="Skip spatial block CV during validation",
    )
    p.add_argument(
        "--no-temporal-cv",
        dest="no_temporal_cv",
        action="store_true",
        help="Skip temporal hold-out during validation",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print steps that would run without executing them",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config file not found: %s", config_path)
        sys.exit(1)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    logger.info("Coastal Erosion Digital Twin")
    logger.info("Config: %s", config_path.resolve())
    logger.info("Project: %s", cfg.get("project", {}).get("name", "—"))

    # Resolve steps
    steps = STEPS_ALL if "all" in args.steps else args.steps

    if args.dry_run:
        logger.info("DRY RUN — steps that would execute:")
        for s in steps:
            logger.info("  • %s", s)
        return

    # Execute
    total_start = time.time()
    for step in steps:
        logger.info("━" * 60)
        logger.info("STEP: %s", step.upper())
        logger.info("━" * 60)
        t0 = time.time()
        try:
            STEP_FN[step](cfg, args)
        except KeyboardInterrupt:
            logger.warning("Interrupted by user — exiting.")
            sys.exit(0)
        except Exception as exc:
            logger.exception("Step '%s' failed: %s", step, exc)
            sys.exit(1)
        elapsed = time.time() - t0
        logger.info("Step '%s' completed in %.1f s", step, elapsed)

    total = time.time() - total_start
    logger.info("━" * 60)
    logger.info("ALL STEPS COMPLETE in %.1f s (%.1f min)", total, total / 60)
    logger.info("━" * 60)


if __name__ == "__main__":
    main()
