"""
Temporal Hold-Out Validation for Coastal Erosion Digital Twin.

Implements temporal train/val/test splits: train on 2015–2020,
validate on 2021–2022, test on 2023–2024 — preventing future leakage.
Also provides sliding-window temporal CV for shorter time series.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import logging
from datetime import datetime, date
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.utils import Config, get_logger, ensure_dir, save_json

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Temporal Split Definitions
# ---------------------------------------------------------------------------

class TemporalSplit:
    """Named train / val / test date ranges."""

    def __init__(
        self,
        train_start: str,
        train_end: str,
        val_start: str,
        val_end: str,
        test_start: str,
        test_end: str,
    ) -> None:
        self.train_start = datetime.strptime(train_start, "%Y-%m-%d").date()
        self.train_end = datetime.strptime(train_end, "%Y-%m-%d").date()
        self.val_start = datetime.strptime(val_start, "%Y-%m-%d").date()
        self.val_end = datetime.strptime(val_end, "%Y-%m-%d").date()
        self.test_start = datetime.strptime(test_start, "%Y-%m-%d").date()
        self.test_end = datetime.strptime(test_end, "%Y-%m-%d").date()

    def __repr__(self) -> str:
        return (
            f"TemporalSplit("
            f"train={self.train_start}→{self.train_end}, "
            f"val={self.val_start}→{self.val_end}, "
            f"test={self.test_start}→{self.test_end})"
        )

    @classmethod
    def from_config(cls, cfg: Config) -> "TemporalSplit":
        t = cfg.temporal
        return cls(
            train_start=t.train_start,
            train_end=t.train_end,
            val_start=t.val_start,
            val_end=t.val_end,
            test_start=t.test_start,
            test_end=t.test_end,
        )

    def label_sample(self, sample_date: date) -> str:
        """Return 'train', 'val', 'test', or 'exclude'."""
        if self.train_start <= sample_date <= self.train_end:
            return "train"
        if self.val_start <= sample_date <= self.val_end:
            return "val"
        if self.test_start <= sample_date <= self.test_end:
            return "test"
        return "exclude"


# ---------------------------------------------------------------------------
# Temporal Hold-Out CV
# ---------------------------------------------------------------------------

class TemporalHoldOutCV:
    """Temporal hold-out cross-validation using dataset timestamps.

    The dataset must expose a ``timestamps`` attribute: a list/array of
    ``datetime.date`` (or parseable str YYYY-MM-DD) of length N.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration.
    dataset : Dataset
        PyTorch dataset with a ``timestamps`` attribute.
    output_dir : Path, optional
        Where to write per-split metrics.
    """

    def __init__(
        self,
        cfg: Config,
        dataset,
        output_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.split = TemporalSplit.from_config(cfg)
        self.output_dir = Path(output_dir) if output_dir else Path("data/outputs/temporal_cv")
        ensure_dir(self.output_dir)

        timestamps = getattr(dataset, "timestamps", None)
        if timestamps is None:
            raise AttributeError("Dataset must expose a 'timestamps' attribute.")

        self._dates = self._parse_dates(timestamps)
        self._labels = np.array([self.split.label_sample(d) for d in self._dates])

        n_train = int((self._labels == "train").sum())
        n_val = int((self._labels == "val").sum())
        n_test = int((self._labels == "test").sum())
        logger.info(
            "TemporalHoldOutCV — split: %s | train: %d, val: %d, test: %d",
            self.split,
            n_train,
            n_val,
            n_test,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_dates(timestamps) -> List[date]:
        parsed = []
        for ts in timestamps:
            if isinstance(ts, date):
                parsed.append(ts)
            elif isinstance(ts, datetime):
                parsed.append(ts.date())
            else:
                parsed.append(datetime.strptime(str(ts)[:10], "%Y-%m-%d").date())
        return parsed

    def _indices_for(self, split_label: str) -> List[int]:
        return np.where(self._labels == split_label)[0].tolist()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_train_indices(self) -> List[int]:
        return self._indices_for("train")

    def get_val_indices(self) -> List[int]:
        return self._indices_for("val")

    def get_test_indices(self) -> List[int]:
        return self._indices_for("test")

    def get_dataloaders(
        self,
        batch_size: int = 8,
        num_workers: int = 4,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Return (train_loader, val_loader, test_loader)."""
        train_ds = Subset(self.dataset, self.get_train_indices())
        val_ds = Subset(self.dataset, self.get_val_indices())
        test_ds = Subset(self.dataset, self.get_test_indices())

        def make_loader(ds, shuffle: bool) -> DataLoader:
            return DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=shuffle,
            )

        return make_loader(train_ds, True), make_loader(val_ds, False), make_loader(test_ds, False)

    def run(
        self,
        model_builder,
        trainer_builder,
        batch_size: int = 8,
        num_workers: int = 4,
    ) -> Dict:
        """Train on train split, evaluate on val + test.

        Parameters
        ----------
        model_builder : callable
            Returns a fresh ``nn.Module``.
        trainer_builder : callable
            ``trainer_builder(model, train_loader, val_loader, out_dir) -> Trainer``.
        """
        train_loader, val_loader, test_loader = self.get_dataloaders(
            batch_size=batch_size, num_workers=num_workers
        )
        model = model_builder()
        trainer = trainer_builder(model, train_loader, val_loader, self.output_dir)
        val_metrics = trainer.train()

        # Evaluate on held-out test set
        test_metrics = trainer.evaluate(test_loader, split_name="test")
        results = {
            "split": str(self.split),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        save_json(results, self.output_dir / "temporal_cv_results.json")
        logger.info("Temporal CV complete — test metrics: %s", test_metrics)
        return results


# ---------------------------------------------------------------------------
# Sliding-Window Temporal CV
# ---------------------------------------------------------------------------

class SlidingWindowTemporalCV:
    """Expanding or sliding window temporal CV for shorter time series.

    Creates multiple folds where each fold expands the training window by
    ``step_months`` and evaluates on the following ``val_months`` period.

    Parameters
    ----------
    cfg : Config
    dataset : Dataset with ``timestamps`` attribute.
    min_train_months : int
        Minimum months of training data before first fold.
    val_months : int
        Number of months in each validation window.
    step_months : int
        Step size (months) between folds.
    expanding : bool
        If True (default), training window grows. If False, fixed-size sliding.
    window_months : int
        Fixed training window size (only used if expanding=False).
    """

    def __init__(
        self,
        cfg: Config,
        dataset,
        min_train_months: int = 24,
        val_months: int = 6,
        step_months: int = 6,
        expanding: bool = True,
        window_months: int = 36,
        output_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.min_train_months = min_train_months
        self.val_months = val_months
        self.step_months = step_months
        self.expanding = expanding
        self.window_months = window_months
        self.output_dir = Path(output_dir) if output_dir else Path("data/outputs/sliding_temporal_cv")
        ensure_dir(self.output_dir)

        timestamps = getattr(dataset, "timestamps", None)
        if timestamps is None:
            raise AttributeError("Dataset must expose a 'timestamps' attribute.")
        self._dates = TemporalHoldOutCV._parse_dates(timestamps)
        self._date_arr = np.array(self._dates)

        self._folds = self._build_folds()
        logger.info(
            "SlidingWindowTemporalCV — %d folds (%s window, val=%d months, step=%d months)",
            len(self._folds),
            "expanding" if expanding else f"sliding({window_months}m)",
            val_months,
            step_months,
        )

    def _build_folds(self) -> List[Dict]:
        """Build list of fold dicts: {train_end, val_start, val_end}."""
        if not self._dates:
            return []

        all_dates = sorted(set(self._dates))
        start = all_dates[0]
        end = all_dates[-1]

        # Work in month offsets from start
        def month_offset(d: date) -> int:
            return (d.year - start.year) * 12 + (d.month - start.month)

        def offset_to_date(offset: int) -> date:
            y = start.year + (start.month - 1 + offset) // 12
            m = (start.month - 1 + offset) % 12 + 1
            return date(y, m, 1)

        total_months = month_offset(end)
        folds = []
        cursor = self.min_train_months

        while cursor + self.val_months <= total_months:
            train_end_month = cursor
            val_start_month = cursor
            val_end_month = cursor + self.val_months

            if self.expanding:
                train_start_month = 0
            else:
                train_start_month = max(0, cursor - self.window_months)

            folds.append({
                "train_start": offset_to_date(train_start_month),
                "train_end": offset_to_date(train_end_month),
                "val_start": offset_to_date(val_start_month),
                "val_end": offset_to_date(val_end_month),
            })
            cursor += self.step_months

        return folds

    def splits(self) -> Iterator[Tuple[List[int], List[int]]]:
        """Yield (train_indices, val_indices) per fold."""
        all_indices = np.arange(len(self.dataset))
        for fold in self._folds:
            train_mask = np.array(
                [(fold["train_start"] <= d < fold["train_end"]) for d in self._dates]
            )
            val_mask = np.array(
                [(fold["val_start"] <= d < fold["val_end"]) for d in self._dates]
            )
            yield all_indices[train_mask].tolist(), all_indices[val_mask].tolist()

    def run_cv(
        self,
        model_builder,
        trainer_builder,
        batch_size: int = 8,
        num_workers: int = 4,
    ) -> Dict:
        all_metrics = []
        for fold_idx, (train_idx, val_idx) in enumerate(self.splits()):
            fold_dir = self.output_dir / f"fold_{fold_idx + 1}"
            ensure_dir(fold_dir)

            train_ds = Subset(self.dataset, train_idx)
            val_ds = Subset(self.dataset, val_idx)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                      num_workers=num_workers, pin_memory=True, drop_last=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, pin_memory=True)

            model = model_builder()
            trainer = trainer_builder(model, train_loader, val_loader, fold_dir)
            metrics = trainer.train()
            metrics["fold"] = self._folds[fold_idx]
            all_metrics.append(metrics)
            save_json(metrics, fold_dir / "fold_metrics.json")
            logger.info("Sliding fold %d/%d — %s", fold_idx + 1, len(self._folds), metrics)

        results = {"folds": all_metrics}
        save_json(results, self.output_dir / "sliding_cv_results.json")
        return results
