"""
Bayesian LSTM for Shoreline Position Forecasting.

Implements a multi-layer LSTM with Monte Carlo Dropout for probabilistic
forecasting of shoreline position at 1, 3, and 6 month horizons.
MC Dropout provides Bayesian uncertainty estimates without full variational
inference.

References:
  - Gal & Ghahramani (2016) Dropout as a Bayesian Approximation.
  - Vos et al. (2023) Global beach erosion detection.

Author: Samuel Appiah Kubi
Institution: Paris Lodron University Salzburg
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from scripts.utils import Config, get_logger, ensure_dir, CheckpointManager

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# MC-Dropout LSTM Model
# ---------------------------------------------------------------------------

class BayesianLSTM(nn.Module):
    """Multi-layer LSTM with persistent MC Dropout for uncertainty estimation.

    Parameters
    ----------
    input_size : int
        Number of input features per time step.
    hidden_size : int
        LSTM hidden state dimension.
    num_layers : int
        Number of stacked LSTM layers.
    output_size : int
        Forecast horizon (number of future steps to predict).
    dropout : float
        Dropout probability (applied at ALL inference times, not just train).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # MC Dropout layer (applied at inference time too)
        self.mc_dropout = nn.Dropout(p=dropout)

        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, T, input_size)
            Input sequence.

        Returns
        -------
        torch.Tensor, shape (B, output_size)
            Predicted future positions.
        """
        lstm_out, _ = self.lstm(x)          # (B, T, H)
        last_hidden = lstm_out[:, -1, :]    # (B, H)
        dropped = self.mc_dropout(last_hidden)
        out = self.head(dropped)            # (B, output_size)
        return out

    def enable_mc_dropout(self) -> None:
        """Set all dropout layers to train mode for MC Dropout inference."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()


# ---------------------------------------------------------------------------
# Sequence Dataset
# ---------------------------------------------------------------------------

class ShorelineSequenceDataset(Dataset):
    """Sliding-window dataset of shoreline position time series.

    Parameters
    ----------
    positions : np.ndarray, shape (N, T)
        Normalised shoreline distances for N transects, T months.
    covariates : np.ndarray, shape (N, T, C), optional
        Hydrodynamic covariates (wave height, tide, wind).
    lookback : int
        Number of past months to use as input.
    horizon_months : List[int]
        Which future months to predict (e.g. [1, 3, 6]).
    """

    def __init__(
        self,
        positions: np.ndarray,
        lookback: int = 24,
        horizon_months: List[int] = None,
        covariates: Optional[np.ndarray] = None,
    ) -> None:
        self.lookback = lookback
        self.horizon = sorted(horizon_months or [1, 3, 6])
        self.max_horizon = max(self.horizon)

        # Build samples: (X, y) pairs
        self._samples: List[Tuple[np.ndarray, np.ndarray]] = []
        N, T = positions.shape

        for n in range(N):
            for t in range(lookback, T - self.max_horizon + 1):
                # Input window
                pos_window = positions[n, t - lookback: t]  # (lookback,)

                if covariates is not None:
                    cov_window = covariates[n, t - lookback: t, :]  # (lookback, C)
                    x = np.concatenate([
                        pos_window[:, None],
                        cov_window,
                    ], axis=-1).astype(np.float32)  # (lookback, 1+C)
                else:
                    x = pos_window[:, None].astype(np.float32)  # (lookback, 1)

                # Target: positions at each horizon step
                y = np.array([positions[n, t + h - 1] for h in self.horizon], dtype=np.float32)

                if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
                    continue

                self._samples.append((x, y))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self._samples[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class PositionScaler:
    """Z-score scaler for shoreline position time series."""

    def __init__(self) -> None:
        self.mean_: float = 0.0
        self.std_: float = 1.0

    def fit(self, data: np.ndarray) -> "PositionScaler":
        valid = data[np.isfinite(data)]
        self.mean_ = float(np.mean(valid))
        self.std_ = float(np.std(valid)) + 1e-8
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean_) / self.std_

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * self.std_ + self.mean_

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            json.dump({"mean": self.mean_, "std": self.std_}, f)

    @classmethod
    def load(cls, path: Path) -> "PositionScaler":
        with open(path) as f:
            d = json.load(f)
        s = cls()
        s.mean_ = d["mean"]
        s.std_ = d["std"]
        return s


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class BayesianLSTMTrainer:
    """Training wrapper for BayesianLSTM.

    Parameters
    ----------
    cfg : Config
        Reads forecast.lstm_hidden_size, forecast.lstm_num_layers,
        forecast.dropout, forecast.horizon_months.
    input_size : int
    output_dir : Path
    device : torch.device
    """

    def __init__(
        self,
        cfg: Config,
        input_size: int,
        output_dir: Path,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        hidden = int(getattr(cfg.forecast, "lstm_hidden_size", 128))
        n_layers = int(getattr(cfg.forecast, "lstm_num_layers", 2))
        dropout = float(getattr(cfg.forecast, "dropout", 0.2))
        self.horizon_months: List[int] = list(getattr(cfg.forecast, "horizon_months", [1, 3, 6]))

        self.model = BayesianLSTM(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=n_layers,
            output_size=len(self.horizon_months),
            dropout=dropout,
        ).to(device)

        self.checkpoint_mgr = CheckpointManager(self.output_dir / "checkpoints", max_keep=3)
        logger.info(
            "BayesianLSTMTrainer — hidden=%d, layers=%d, dropout=%.2f, horizon=%s",
            hidden, n_layers, dropout, self.horizon_months,
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        lr: float = 1e-3,
        patience: int = 15,
    ) -> Dict:
        """Train the model.

        Returns
        -------
        Dict
            Final training history.
        """
        optimiser = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, patience=7, factor=0.5, verbose=True
        )
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        patience_counter = 0
        history: List[Dict] = []

        for epoch in range(1, epochs + 1):
            # Train
            self.model.train()
            train_losses = []
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimiser.zero_grad()
                pred = self.model(x)
                loss = criterion(pred, y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                train_losses.append(loss.item())

            # Validate
            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(self.device), y.to(self.device)
                    pred = self.model(x)
                    val_losses.append(criterion(pred, y).item())

            train_loss = np.mean(train_losses)
            val_loss = np.mean(val_losses)
            scheduler.step(val_loss)

            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            if epoch % 10 == 0 or epoch == 1:
                logger.info("LSTM epoch %d/%d — train=%.4f, val=%.4f", epoch, epochs, train_loss, val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.checkpoint_mgr.save(self.model, optimiser, epoch, {"val_loss": val_loss})
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        # Load best
        self.checkpoint_mgr.load_best(self.model, optimiser)
        return {"history": history, "best_val_loss": best_val_loss}


# ---------------------------------------------------------------------------
# Monte Carlo Inference
# ---------------------------------------------------------------------------

class MCDropoutForecaster:
    """Probabilistic shoreline forecasting via MC Dropout sampling.

    Parameters
    ----------
    model : BayesianLSTM
        Trained model.
    n_samples : int
        Number of forward passes for MC Dropout (default 30).
    device : torch.device
    """

    def __init__(
        self,
        model: BayesianLSTM,
        n_samples: int = 30,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model = model
        self.n_samples = n_samples
        self.device = device

    def predict(
        self,
        x: np.ndarray,
        scaler: Optional[PositionScaler] = None,
    ) -> Dict:
        """Generate probabilistic forecast for a single sequence.

        Parameters
        ----------
        x : np.ndarray, shape (T, F)
            Input sequence (normalised if scaler is None).
        scaler : PositionScaler, optional
            If provided, outputs are rescaled to metres.

        Returns
        -------
        Dict with keys:
            mean (H,), std (H,), lower_90 (H,), upper_90 (H,), samples (S, H)
        """
        self.model.enable_mc_dropout()
        x_t = torch.from_numpy(x[np.newaxis].astype(np.float32)).to(self.device)

        sample_preds = []
        with torch.no_grad():
            for _ in range(self.n_samples):
                pred = self.model(x_t).cpu().numpy()[0]  # (H,)
                sample_preds.append(pred)

        samples = np.stack(sample_preds, axis=0)  # (S, H)

        if scaler is not None:
            samples = scaler.inverse_transform(samples)

        mean = samples.mean(axis=0)
        std = samples.std(axis=0)

        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "lower_90": np.percentile(samples, 5, axis=0).tolist(),
            "upper_90": np.percentile(samples, 95, axis=0).tolist(),
            "lower_50": np.percentile(samples, 25, axis=0).tolist(),
            "upper_50": np.percentile(samples, 75, axis=0).tolist(),
            "samples": samples.tolist(),
        }

    def forecast_all_transects(
        self,
        position_matrix: np.ndarray,
        lookback: int,
        scaler: Optional[PositionScaler] = None,
        output_path: Optional[Path] = None,
    ) -> List[Dict]:
        """Forecast all transects using the last `lookback` months.

        Parameters
        ----------
        position_matrix : np.ndarray, shape (N, T)
            Full normalised position matrix.
        lookback : int
        scaler : PositionScaler, optional
        output_path : Path, optional

        Returns
        -------
        List[Dict]
            One forecast dict per transect.
        """
        N, T = position_matrix.shape
        forecasts = []

        for n in range(N):
            seq = position_matrix[n, -lookback:]  # (lookback,)
            x = seq[:, None].astype(np.float32)   # (lookback, 1)
            forecast = self.predict(x, scaler=scaler)
            forecast["transect_id"] = n
            forecasts.append(forecast)

        if output_path:
            with open(output_path, "w") as f:
                json.dump([{k: v for k, v in f_.items() if k != "samples"} for f_ in forecasts], f, indent=2)
            logger.info("Forecasts → %s (%d transects)", output_path, len(forecasts))

        return forecasts


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_bayesian_lstm(cfg: Config, input_size: int) -> BayesianLSTM:
    """Instantiate a BayesianLSTM from config."""
    return BayesianLSTM(
        input_size=input_size,
        hidden_size=int(getattr(cfg.forecast, "lstm_hidden_size", 128)),
        num_layers=int(getattr(cfg.forecast, "lstm_num_layers", 2)),
        output_size=len(list(getattr(cfg.forecast, "horizon_months", [1, 3, 6]))),
        dropout=float(getattr(cfg.forecast, "dropout", 0.2)),
    )
