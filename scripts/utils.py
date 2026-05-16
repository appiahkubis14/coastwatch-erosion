"""
utils.py — Core utilities for Coastal Erosion Digital Twin
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Provides: logging, config loading, checkpoint management,
          reproducibility seeding, timing decorators.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import torch
import yaml


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: str = "INFO", log_file: Optional[Path] = None) -> logging.Logger:
    """Create a structured logger with optional file output.

    Args:
        name: Logger name (typically ``__name__``).
        level: One of DEBUG, INFO, WARNING, ERROR, CRITICAL.
        log_file: If given, attach a FileHandler as well.

    Returns:
        Configured :class:`logging.Logger`.
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        logger.addHandler(ch)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        logger.addHandler(fh)

    return logger


_root_logger = get_logger("coastal_erosion")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class Config:
    """Dot-access configuration wrapper around a YAML file.

    Example::

        cfg = Config("config.yaml")
        print(cfg.model.name)           # Swin-UNETR
        print(cfg["training"]["epochs"]) # 100
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self._path = Path(path)
        with open(self._path, "r") as f:
            self._data: Dict[str, Any] = yaml.safe_load(f)
        self._wrap()

    def _wrap(self) -> None:
        for key, value in self._data.items():
            if isinstance(value, dict):
                setattr(self, key, Config._from_dict(value))
            else:
                setattr(self, key, value)

    @classmethod
    def _from_dict(cls, d: Dict[str, Any]) -> "Config":
        obj = cls.__new__(cls)
        obj._data = d
        obj._path = None  # type: ignore[assignment]
        for key, value in d.items():
            if isinstance(value, dict):
                setattr(obj, key, cls._from_dict(value))
            else:
                setattr(obj, key, value)
        return obj

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config({self._data!r})"

    def to_dict(self) -> Dict[str, Any]:
        return self._data


def load_config(path: Union[str, Path] = "config.yaml") -> Config:
    """Load and return a :class:`Config` object.

    Args:
        path: Path to ``config.yaml``.

    Returns:
        Populated :class:`Config`.
    """
    cfg = Config(path)
    _root_logger.info("Loaded config from %s", path)
    return cfg


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    """Set all random seeds for full reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    _root_logger.debug("Seeds set to %d", seed)


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Return the best available :class:`torch.device`.

    Returns:
        ``cuda`` if available, otherwise ``cpu``.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        _root_logger.info("Using GPU: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        _root_logger.warning("CUDA not available — using CPU (training will be slow)")
    return device


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

class CheckpointManager:
    """Save and restore training checkpoints with versioning.

    Keeps the ``keep_last`` most recent checkpoints and always retains
    ``best.pth`` (the checkpoint with the highest validation score).

    Args:
        directory: Directory to store checkpoints.
        keep_last: Number of recent checkpoints to keep.
    """

    def __init__(self, directory: Union[str, Path], keep_last: int = 5) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self._best_score: float = -float("inf")
        self.logger = get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    def save(
        self,
        state: Dict[str, Any],
        epoch: int,
        score: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> Path:
        """Serialise ``state`` to disk.

        Args:
            state: Dictionary containing model weights, optimiser state, etc.
            epoch: Current epoch number (used in filename).
            score: Validation metric used to decide whether this is the best
                   checkpoint.  Higher is better.
            tag: Optional extra tag appended to the filename.

        Returns:
            Path to the saved checkpoint file.
        """
        stem = f"epoch_{epoch:04d}"
        if tag:
            stem = f"{stem}_{tag}"
        ckpt_path = self.directory / f"{stem}.pth"
        torch.save(state, ckpt_path)
        self.logger.info("Checkpoint saved → %s", ckpt_path)

        # Optionally overwrite best
        if score is not None and score > self._best_score:
            self._best_score = score
            best_path = self.directory / "best.pth"
            shutil.copy2(ckpt_path, best_path)
            self.logger.info("New best checkpoint (score=%.4f) → %s", score, best_path)

        # Always write a "last" symlink / copy
        last_path = self.directory / "last.pth"
        shutil.copy2(ckpt_path, last_path)

        self._prune()
        return ckpt_path

    # ------------------------------------------------------------------
    def load(self, which: str = "last", map_location: Optional[str] = None) -> Dict[str, Any]:
        """Load a checkpoint from disk.

        Args:
            which: One of ``"last"``, ``"best"``, an epoch number (int as str),
                   or a full file path.
            map_location: Torch map_location string (e.g. ``"cpu"``).

        Returns:
            The unpickled state dictionary.

        Raises:
            FileNotFoundError: If the requested checkpoint does not exist.
        """
        if which in ("last", "best"):
            path = self.directory / f"{which}.pth"
        elif which.isdigit():
            matches = sorted(self.directory.glob(f"epoch_{int(which):04d}*.pth"))
            if not matches:
                raise FileNotFoundError(f"No checkpoint found for epoch {which}")
            path = matches[0]
        else:
            path = Path(which)

        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location=map_location or str(get_device()))
        self.logger.info("Checkpoint loaded ← %s", path)
        return state

    # ------------------------------------------------------------------
    def _prune(self) -> None:
        """Delete old epoch checkpoints beyond ``keep_last``."""
        epoch_files = sorted(self.directory.glob("epoch_*.pth"))
        to_delete = epoch_files[: max(0, len(epoch_files) - self.keep_last)]
        for p in to_delete:
            p.unlink()
            self.logger.debug("Pruned checkpoint: %s", p)

    # ------------------------------------------------------------------
    @property
    def best_score(self) -> float:
        """Highest validation score seen so far."""
        return self._best_score


# ---------------------------------------------------------------------------
# Progress tracking / resume helpers
# ---------------------------------------------------------------------------

class StepTracker:
    """Persist pipeline step completion status to a JSON file.

    Allows ``main.py`` to skip already-completed steps on resume.

    Args:
        path: Path to the JSON state file.
    """

    def __init__(self, path: Union[str, Path] = "data/logs/pipeline_state.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._state: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.path.exists():
            with open(self.path) as f:
                return json.load(f)
        return {}

    def _save(self) -> None:
        with open(self.path, "w") as f:
            json.dump(self._state, f, indent=2)

    def mark_done(self, step: str, metadata: Optional[Dict] = None) -> None:
        """Mark a pipeline step as complete.

        Args:
            step: Step identifier string.
            metadata: Optional metadata dict (e.g., paths, timestamps).
        """
        self._state[step] = {
            "status": "done",
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
        self._save()
        _root_logger.info("Step '%s' marked as DONE", step)

    def is_done(self, step: str) -> bool:
        """Check whether a step has already completed.

        Args:
            step: Step identifier string.

        Returns:
            ``True`` if the step completed successfully.
        """
        return self._state.get(step, {}).get("status") == "done"

    def reset(self, step: Optional[str] = None) -> None:
        """Reset one or all steps.

        Args:
            step: If given, reset only that step. Otherwise reset all.
        """
        if step:
            self._state.pop(step, None)
        else:
            self._state.clear()
        self._save()


# ---------------------------------------------------------------------------
# Timing decorator
# ---------------------------------------------------------------------------

def timer(func: Callable) -> Callable:
    """Decorator that logs the wall-clock runtime of a function.

    Args:
        func: Function to wrap.

    Returns:
        Wrapped function.
    """
    logger = get_logger(func.__module__)

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.info("%s completed in %.2f s", func.__qualname__, elapsed)
        return result

    return wrapper


# ---------------------------------------------------------------------------
# Path utilities
# ---------------------------------------------------------------------------

def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if it does not exist.

    Args:
        path: Directory path.

    Returns:
        Resolved :class:`Path` object.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_root() -> Path:
    """Return the repository root (parent of ``scripts/``).

    Returns:
        Absolute path to the project root.
    """
    return Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Raster metadata helpers
# ---------------------------------------------------------------------------

def read_raster_meta(path: Union[str, Path]) -> Dict[str, Any]:
    """Read raster metadata without loading pixel data.

    Args:
        path: Path to a GeoTIFF or other rasterio-readable file.

    Returns:
        Dictionary with keys: ``crs``, ``transform``, ``width``, ``height``,
        ``count``, ``dtype``, ``nodata``.
    """
    import rasterio

    with rasterio.open(path) as src:
        return {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
        }


# ---------------------------------------------------------------------------
# JSON-serialisable helper
# ---------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy scalars and arrays."""

    def default(self, obj: Any) -> Any:  # type: ignore[override]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> None:
    """Serialise ``data`` to JSON, handling NumPy types.

    Args:
        data: JSON-serialisable object (NumPy types are supported).
        path: Output file path.
        indent: Indentation width.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, cls=NumpyEncoder, indent=indent)
    _root_logger.debug("JSON saved → %s", path)
