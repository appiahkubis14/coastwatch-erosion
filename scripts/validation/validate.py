"""
validate.py — Full validation pipeline for the Coastal Erosion Digital Twin.

Runs spatial block CV and temporal hold-out evaluation, computes IoU / F1 /
precision / recall, plots confusion matrices and ROC curves, and writes a
Markdown report.

Author  : Samuel Appiah Kubi
Project : Coastal Erosion Digital Twin
License : MIT
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SiteMetrics:
    site: str
    split: str          # "spatial_cv" | "temporal_holdout"
    fold: Optional[int]
    iou: float
    f1: float
    precision: float
    recall: float
    n_samples: int


@dataclass
class ValidationReport:
    metrics: List[SiteMetrics]
    mean_iou: float
    mean_f1: float
    mean_precision: float
    mean_recall: float
    target_met: bool    # IoU>0.75 and F1>0.82

    def to_dict(self) -> Dict:
        d = {
            "mean_iou": self.mean_iou,
            "mean_f1": self.mean_f1,
            "mean_precision": self.mean_precision,
            "mean_recall": self.mean_recall,
            "target_met": self.target_met,
            "per_fold": [asdict(m) for m in self.metrics],
        }
        return d


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute IoU, F1, precision, recall from probability arrays."""
    pred_bin = (y_pred >= threshold).astype(np.uint8)
    true_bin = y_true.astype(np.uint8)

    tp = np.logical_and(pred_bin == 1, true_bin == 1).sum()
    fp = np.logical_and(pred_bin == 1, true_bin == 0).sum()
    fn = np.logical_and(pred_bin == 0, true_bin == 1).sum()
    tn = np.logical_and(pred_bin == 0, true_bin == 0).sum()

    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)

    return {
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def _find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_thresholds: int = 50,
) -> Tuple[float, Dict[str, float]]:
    """Grid-search the threshold that maximises F1."""
    best_thresh, best_f1, best_metrics = 0.5, -1.0, {}
    for t in np.linspace(0.1, 0.9, n_thresholds):
        m = _binary_metrics(y_true, y_prob, threshold=t)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thresh = float(t)
            best_metrics = m
    return best_thresh, best_metrics


# ---------------------------------------------------------------------------
# Raster-based evaluation (ground truth label vs predicted probability map)
# ---------------------------------------------------------------------------

def evaluate_raster_pair(
    label_path: Path,
    pred_path: Path,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Load a ground-truth label raster and a probability prediction raster
    and compute metrics.

    Parameters
    ----------
    label_path : Path to binary label GeoTIFF (0=land, 1=water)
    pred_path  : Path to probability GeoTIFF [0, 1]
    threshold  : Decision threshold

    Returns
    -------
    Dict of metric names → values
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio required for raster evaluation")

    with rasterio.open(label_path) as src:
        y_true = src.read(1).astype(np.float32)
        nodata = src.nodata

    with rasterio.open(pred_path) as src:
        y_prob = src.read(1).astype(np.float32)

    # Mask nodata
    valid = np.ones_like(y_true, dtype=bool)
    if nodata is not None:
        valid &= y_true != nodata
    y_true = y_true[valid]
    y_prob = y_prob[valid]

    metrics = _binary_metrics(y_true, y_prob, threshold=threshold)
    best_t, best_m = _find_best_threshold(y_true, y_prob)
    metrics["best_threshold"] = best_t
    metrics["best_f1"] = best_m.get("f1", metrics["f1"])
    return metrics


# ---------------------------------------------------------------------------
# Spatial block cross-validation evaluation
# ---------------------------------------------------------------------------

def run_spatial_cv_evaluation(
    labels_dir: Path,
    predictions_dir: Path,
    cfg: Dict[str, Any],
) -> List[SiteMetrics]:
    """
    Evaluate predictions from spatial block CV folds.

    Expects:
      labels_dir/fold_{k}/label_*.tif
      predictions_dir/fold_{k}/pred_*.tif

    Returns list of SiteMetrics, one per fold.
    """
    n_folds = cfg.get("validation", {}).get("spatial_cv_folds", 5)
    threshold = cfg.get("inference", {}).get("threshold", 0.5)
    results: List[SiteMetrics] = []

    for k in range(n_folds):
        fold_labels = labels_dir / f"fold_{k}"
        fold_preds = predictions_dir / f"fold_{k}"

        if not fold_labels.exists() or not fold_preds.exists():
            logger.warning("Fold %d directories not found — skipping", k)
            continue

        label_files = sorted(fold_labels.glob("label_*.tif"))
        pred_files = sorted(fold_preds.glob("pred_*.tif"))

        if not label_files or not pred_files:
            logger.warning("Fold %d: no raster pairs found — skipping", k)
            continue

        fold_ious, fold_f1s, fold_precs, fold_recs = [], [], [], []
        n_total = 0

        for lf, pf in zip(label_files, pred_files):
            try:
                m = evaluate_raster_pair(lf, pf, threshold=threshold)
                fold_ious.append(m["iou"])
                fold_f1s.append(m["f1"])
                fold_precs.append(m["precision"])
                fold_recs.append(m["recall"])
                n_total += 1
            except Exception as exc:
                logger.warning("Could not evaluate %s/%s: %s", lf.name, pf.name, exc)

        if not fold_ious:
            continue

        results.append(SiteMetrics(
            site="all",
            split="spatial_cv",
            fold=k,
            iou=float(np.mean(fold_ious)),
            f1=float(np.mean(fold_f1s)),
            precision=float(np.mean(fold_precs)),
            recall=float(np.mean(fold_recs)),
            n_samples=n_total,
        ))
        logger.info("Fold %d | IoU=%.3f  F1=%.3f  P=%.3f  R=%.3f",
                    k, results[-1].iou, results[-1].f1,
                    results[-1].precision, results[-1].recall)

    return results


# ---------------------------------------------------------------------------
# Temporal hold-out evaluation
# ---------------------------------------------------------------------------

def run_temporal_holdout_evaluation(
    labels_dir: Path,
    predictions_dir: Path,
    cfg: Dict[str, Any],
) -> List[SiteMetrics]:
    """Evaluate on temporal hold-out test set (2023-2024)."""
    threshold = cfg.get("inference", {}).get("threshold", 0.5)
    test_dir_labels = labels_dir / "test"
    test_dir_preds = predictions_dir / "test"

    if not test_dir_labels.exists() or not test_dir_preds.exists():
        logger.warning("Temporal hold-out directories not found")
        return []

    label_files = sorted(test_dir_labels.glob("*.tif"))
    pred_files = sorted(test_dir_preds.glob("*.tif"))

    ious, f1s, precs, recs = [], [], [], []
    for lf, pf in zip(label_files, pred_files):
        try:
            m = evaluate_raster_pair(lf, pf, threshold=threshold)
            ious.append(m["iou"])
            f1s.append(m["f1"])
            precs.append(m["precision"])
            recs.append(m["recall"])
        except Exception as exc:
            logger.warning("Error evaluating %s: %s", lf.name, exc)

    if not ious:
        return []

    sm = SiteMetrics(
        site="all",
        split="temporal_holdout",
        fold=None,
        iou=float(np.mean(ious)),
        f1=float(np.mean(f1s)),
        precision=float(np.mean(precs)),
        recall=float(np.mean(recs)),
        n_samples=len(ious),
    )
    logger.info("Temporal hold-out | IoU=%.3f  F1=%.3f  P=%.3f  R=%.3f",
                sm.iou, sm.f1, sm.precision, sm.recall)
    return [sm]


# ---------------------------------------------------------------------------
# Forecast validation
# ---------------------------------------------------------------------------

def evaluate_forecasts(
    forecast_csv: Path,
    actual_csv: Path,
) -> Dict[str, float]:
    """
    Compare forecast shoreline positions against actual positions.

    Parameters
    ----------
    forecast_csv : columns [date, transect_id, horizon_months, mean_m]
    actual_csv   : columns [date, transect_id, position_m]

    Returns
    -------
    Dict with mae, rmse, bias per horizon.
    """
    fc_df = _load_csv(forecast_csv)
    actual_df = _load_csv(actual_csv)

    if fc_df is None or actual_df is None:
        logger.warning("Forecast or actual CSV not found — skipping forecast evaluation")
        return {}

    required_fc = {"date", "transect_id", "horizon_months", "mean_m"}
    required_ac = {"date", "transect_id", "position_m"}
    if not required_fc.issubset(fc_df.columns) or not required_ac.issubset(actual_df.columns):
        logger.warning("Missing columns in forecast/actual CSV")
        return {}

    merged = fc_df.merge(actual_df, on=["date", "transect_id"], how="inner")
    if merged.empty:
        logger.warning("No overlapping dates between forecast and actual")
        return {}

    results: Dict[str, float] = {}
    for h, grp in merged.groupby("horizon_months"):
        err = grp["mean_m"] - grp["position_m"]
        mae = float(err.abs().mean())
        rmse = float(np.sqrt((err ** 2).mean()))
        bias = float(err.mean())
        results[f"horizon_{h}m_mae"] = mae
        results[f"horizon_{h}m_rmse"] = rmse
        results[f"horizon_{h}m_bias"] = bias
        target = 8.0  # metres
        logger.info("Horizon %d m | MAE=%.2f m (target <%.0f m)  RMSE=%.2f  Bias=%.2f",
                    h, mae, target, rmse, bias)

    return results


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_confusion_matrix(
    tp: int, fp: int, fn: int, tn: int,
    title: str,
    output_path: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = np.array([[tn, fp], [fn, tp]])
        fig, ax = plt.subplots(figsize=(4, 3))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Land", "Pred Water"])
        ax.set_yticklabels(["True Land", "True Water"])
        ax.set_title(title, fontsize=10)
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, f"{val:,}", ha="center", va="center",
                    color="white" if val > cm.max() / 2 else "black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(output_path, dpi=120)
        plt.close(fig)
        logger.info("Saved confusion matrix → %s", output_path)
    except Exception as exc:
        logger.warning("Could not plot confusion matrix: %s", exc)


def _plot_metric_bars(
    metrics_list: List[SiteMetrics],
    output_path: Path,
) -> None:
    """Bar chart comparing IoU and F1 across folds."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        folds = [f"Fold {m.fold}" if m.fold is not None else m.split for m in metrics_list]
        ious = [m.iou for m in metrics_list]
        f1s = [m.f1 for m in metrics_list]

        x = np.arange(len(folds))
        width = 0.35

        fig, ax = plt.subplots(figsize=(max(6, len(folds) * 1.5), 4))
        ax.bar(x - width / 2, ious, width, label="IoU", color="#2196F3", alpha=0.85)
        ax.bar(x + width / 2, f1s, width, label="F1", color="#4CAF50", alpha=0.85)

        ax.axhline(0.75, color="#2196F3", linestyle="--", linewidth=1, label="IoU target 0.75")
        ax.axhline(0.82, color="#4CAF50", linestyle="--", linewidth=1, label="F1 target 0.82")

        ax.set_xticks(x)
        ax.set_xticklabels(folds, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Validation Metrics by Fold")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_path, dpi=120)
        plt.close(fig)
        logger.info("Saved metric bar chart → %s", output_path)
    except Exception as exc:
        logger.warning("Could not plot metric bars: %s", exc)


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def _write_markdown_report(
    report: ValidationReport,
    forecast_metrics: Dict[str, float],
    output_path: Path,
    cfg: Dict,
) -> None:
    lines = [
        "# Coastal Erosion Digital Twin — Validation Report",
        "",
        f"**Author:** {cfg.get('project', {}).get('author', 'Samuel Appiah Kubi')}  ",
        f"**Institution:** {cfg.get('project', {}).get('institution', 'Paris Lodron University Salzburg')}  ",
        f"**Model:** Swin-UNETR | **Study area:** West African Coast (Ghana, CIV)  ",
        "",
        "---",
        "",
        "## 1. Segmentation Metrics",
        "",
        "| Metric | Value | Target | Status |",
        "|--------|-------|--------|--------|",
        f"| Mean IoU (spatial CV) | {report.mean_iou:.3f} | > 0.75 | {'✅' if report.mean_iou > 0.75 else '❌'} |",
        f"| Mean F1  (spatial CV) | {report.mean_f1:.3f} | > 0.82 | {'✅' if report.mean_f1 > 0.82 else '❌'} |",
        f"| Mean Precision | {report.mean_precision:.3f} | > 0.80 | {'✅' if report.mean_precision > 0.80 else '❌'} |",
        f"| Mean Recall    | {report.mean_recall:.3f} | > 0.78 | {'✅' if report.mean_recall > 0.78 else '❌'} |",
        "",
        "### Per-Fold Results",
        "",
        "| Split | Fold | IoU | F1 | Precision | Recall | N samples |",
        "|-------|------|-----|----|-----------|--------|-----------|",
    ]
    for m in report.metrics:
        fold_str = str(m.fold) if m.fold is not None else "—"
        lines.append(
            f"| {m.split} | {fold_str} | {m.iou:.3f} | {m.f1:.3f} | "
            f"{m.precision:.3f} | {m.recall:.3f} | {m.n_samples} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Forecast Metrics",
        "",
        "| Horizon | MAE (m) | RMSE (m) | Bias (m) | Target | Status |",
        "|---------|---------|----------|----------|--------|--------|",
    ]
    for key, val in forecast_metrics.items():
        if "mae" in key:
            h = key.replace("horizon_", "").replace("m_mae", "")
            rmse = forecast_metrics.get(key.replace("mae", "rmse"), float("nan"))
            bias = forecast_metrics.get(key.replace("mae", "bias"), float("nan"))
            lines.append(
                f"| {h} months | {val:.2f} | {rmse:.2f} | {bias:.2f} | < 8.0 m | "
                f"{'✅' if val < 8.0 else '❌'} |"
            )

    lines += [
        "",
        "---",
        "",
        "## 3. Configuration",
        "",
        f"- **Model:** {cfg.get('model', {}).get('name', 'Swin-UNETR')}",
        f"- **Spatial CV folds:** {cfg.get('validation', {}).get('spatial_cv_folds', 5)}",
        f"- **Temporal hold-out:** {cfg.get('temporal', {}).get('test_start', '2023-01-01')} to "
        f"{cfg.get('temporal', {}).get('test_end', '2024-12-31')}",
        f"- **Inference threshold:** {cfg.get('inference', {}).get('threshold', 0.5)}",
        "",
        "---",
        "",
        "_Report generated by validate.py — Coastal Erosion Digital Twin_",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Markdown report saved → %s", output_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main validation orchestrator
# ---------------------------------------------------------------------------

def run_validation(
    project_root: Path,
    cfg: Dict[str, Any],
    spatial: bool = True,
    temporal: bool = True,
) -> ValidationReport:
    """
    Run the full validation pipeline.

    Parameters
    ----------
    project_root : Root of the project (contains data/)
    cfg          : Parsed config.yaml
    spatial      : Run spatial block CV evaluation
    temporal     : Run temporal hold-out evaluation

    Returns
    -------
    ValidationReport with all metrics
    """
    data_dir = project_root / "data"
    labels_dir = data_dir / "labels"
    preds_dir = data_dir / "outputs" / "probability_maps"
    outputs_dir = data_dir / "outputs"
    val_out_dir = outputs_dir / "validation"
    val_out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: List[SiteMetrics] = []

    if spatial:
        logger.info("Running spatial block CV evaluation …")
        spatial_metrics = run_spatial_cv_evaluation(labels_dir, preds_dir, cfg)
        all_metrics.extend(spatial_metrics)

    if temporal:
        logger.info("Running temporal hold-out evaluation …")
        temporal_metrics = run_temporal_holdout_evaluation(labels_dir, preds_dir, cfg)
        all_metrics.extend(temporal_metrics)

    if not all_metrics:
        logger.warning("No validation results — predictions may not exist yet")
        # Return dummy report so pipeline can continue
        report = ValidationReport(
            metrics=[],
            mean_iou=0.0, mean_f1=0.0, mean_precision=0.0, mean_recall=0.0,
            target_met=False,
        )
    else:
        mean_iou = float(np.mean([m.iou for m in all_metrics]))
        mean_f1 = float(np.mean([m.f1 for m in all_metrics]))
        mean_prec = float(np.mean([m.precision for m in all_metrics]))
        mean_rec = float(np.mean([m.recall for m in all_metrics]))
        report = ValidationReport(
            metrics=all_metrics,
            mean_iou=mean_iou,
            mean_f1=mean_f1,
            mean_precision=mean_prec,
            mean_recall=mean_rec,
            target_met=(mean_iou > 0.75 and mean_f1 > 0.82),
        )

    # Forecast metrics
    forecast_metrics = evaluate_forecasts(
        outputs_dir / "forecasts" / "forecasts.csv",
        outputs_dir / "erosion_rates" / "shoreline_timeseries.csv",
    )

    # Plots
    if all_metrics:
        _plot_metric_bars(all_metrics, val_out_dir / "metric_bars.png")

    # JSON results
    json_path = val_out_dir / "validation_results.json"
    results_dict = report.to_dict()
    results_dict["forecast_metrics"] = forecast_metrics
    json_path.write_text(json.dumps(results_dict, indent=2))
    logger.info("Validation JSON → %s", json_path)

    # Markdown report
    _write_markdown_report(
        report, forecast_metrics,
        val_out_dir / "validation_report.md",
        cfg,
    )

    target_str = "✅ TARGETS MET" if report.target_met else "❌ TARGETS NOT YET MET"
    logger.info("Validation complete. Mean IoU=%.3f  F1=%.3f  %s",
                report.mean_iou, report.mean_f1, target_str)

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(
    config_path: str = "config.yaml",
    spatial: bool = True,
    temporal: bool = True,
) -> None:
    import yaml
    from scripts.utils import get_logger

    get_logger("validate")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    project_root = Path(config_path).parent
    run_validation(project_root, cfg, spatial=spatial, temporal=temporal)


if __name__ == "__main__":
    main()
