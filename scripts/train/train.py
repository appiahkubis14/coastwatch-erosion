"""
train/train.py — Training loop for Swin-UNETR shoreline segmentation
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Features:
  - Mixed-precision (AMP) training
  - Gradient accumulation
  - CosineAnnealingWarmRestarts scheduler
  - Early stopping
  - TensorBoard logging
  - Checkpoint / resume support
  - Spatial block cross-validation support (see spatial_cv.py)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from scripts.models.losses import build_loss
from scripts.models.metrics import MetricAccumulator, binary_metrics
from scripts.models.swin_unetr import build_swin_unetr
from scripts.utils import (
    CheckpointManager,
    get_device,
    get_logger,
    seed_everything,
    ensure_dir,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def train_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    criterion: nn.Module,
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    accumulation_steps: int = 1,
    step: int = 0,
) -> Dict[str, float]:
    """Perform one forward + backward pass (with gradient accumulation).

    Args:
        model: Swin-UNETR model.
        batch: Dict with keys ``"image"`` and ``"mask"``.
        criterion: Combined loss function.
        scaler: AMP gradient scaler.
        optimizer: Optimiser.
        device: Compute device.
        accumulation_steps: Number of micro-steps before gradient update.
        step: Current accumulation step index.

    Returns:
        Dict with loss components.
    """
    images = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)

    with autocast():
        logits = model(images)
        loss_dict = criterion.component_losses(logits, masks)
        total_loss = torch.tensor(loss_dict["total"], device=device)

        # Recompute as tensor for backward
        with autocast():
            loss_tensor = criterion(logits, masks)

    loss_tensor = loss_tensor / accumulation_steps
    scaler.scale(loss_tensor).backward()

    if (step + 1) % accumulation_steps == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    return loss_dict


# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------

@torch.no_grad()
def val_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate one validation batch.

    Args:
        model: Swin-UNETR model.
        batch: Dict with ``"image"`` and ``"mask"``.
        criterion: Loss function.
        device: Compute device.
        threshold: Binarisation threshold for metrics.

    Returns:
        Tuple of (loss_dict, metric_dict).
    """
    images = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)

    with autocast():
        logits = model(images)

    loss_dict = criterion.component_losses(logits, masks)
    probs = torch.sigmoid(logits)
    metric_dict = binary_metrics(probs, masks, threshold=threshold)

    return loss_dict, metric_dict


# ---------------------------------------------------------------------------
# Main trainer class
# ---------------------------------------------------------------------------

class Trainer:
    """Orchestrate Swin-UNETR training.

    Args:
        cfg: Project configuration.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        resume: Checkpoint tag to resume from (``"last"``, ``"best"``, epoch num).
    """

    def __init__(
        self,
        cfg: Any,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader

        seed_everything(cfg.training.seed)
        self.device = get_device()

        # Model
        self.model = build_swin_unetr(cfg).to(self.device)
        logger.info(
            "Swin-UNETR: %.2fM parameters",
            sum(p.numel() for p in self.model.parameters()) / 1e6,
        )

        # Loss
        self.criterion = build_loss(cfg)

        # Optimiser
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=cfg.training.epochs // 3,
            T_mult=1,
            eta_min=cfg.training.learning_rate * 0.01,
        )

        # AMP
        self.scaler = GradScaler(enabled=cfg.training.mixed_precision)

        # Checkpointing
        model_dir = Path(cfg.logging.model_dir)
        self.ckpt_manager = CheckpointManager(model_dir, keep_last=5)

        # TensorBoard
        log_dir = ensure_dir(Path(cfg.logging.log_dir) / "tensorboard")
        self.writer = SummaryWriter(log_dir=str(log_dir))

        # State
        self.start_epoch = 0
        self.best_iou = 0.0
        self.patience_counter = 0

        # Resume
        if resume:
            self._resume(resume)

    # ------------------------------------------------------------------
    def _resume(self, which: str) -> None:
        """Load checkpoint and restore training state.

        Args:
            which: ``"last"``, ``"best"``, or epoch number string.
        """
        try:
            state = self.ckpt_manager.load(which, map_location=str(self.device))
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.start_epoch = state.get("epoch", 0) + 1
            self.best_iou = state.get("best_iou", 0.0)
            logger.info(
                "Resumed from checkpoint '%s' (epoch %d, best IoU=%.4f)",
                which, self.start_epoch, self.best_iou,
            )
        except FileNotFoundError:
            logger.warning("Checkpoint '%s' not found — starting from scratch", which)

    # ------------------------------------------------------------------
    def train(self) -> Dict[str, float]:
        """Run the full training loop.

        Returns:
            Dict with final best validation metrics.
        """
        logger.info(
            "Starting training: %d epochs | %d train batches | %d val batches",
            self.cfg.training.epochs,
            len(self.train_loader),
            len(self.val_loader),
        )

        for epoch in range(self.start_epoch, self.cfg.training.epochs):
            t0 = time.time()

            # --- Train epoch ---
            train_metrics = self._train_epoch(epoch)

            # --- Validation epoch ---
            val_metrics = self._val_epoch(epoch)

            # --- Scheduler step ---
            self.scheduler.step(epoch)

            # --- Logging ---
            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                "Epoch %03d/%03d | %.1fs | lr=%.2e | "
                "train_loss=%.4f | val_iou=%.4f | val_f1=%.4f",
                epoch + 1, self.cfg.training.epochs, elapsed, lr,
                train_metrics.get("total", 0),
                val_metrics.get("iou", 0),
                val_metrics.get("f1", 0),
            )

            # TensorBoard
            self.writer.add_scalar("train/loss", train_metrics.get("total", 0), epoch)
            self.writer.add_scalar("val/iou", val_metrics.get("iou", 0), epoch)
            self.writer.add_scalar("val/f1", val_metrics.get("f1", 0), epoch)
            self.writer.add_scalar("lr", lr, epoch)

            # Checkpoint
            val_iou = val_metrics.get("iou", 0)
            state = {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "best_iou": max(self.best_iou, val_iou),
                "val_metrics": val_metrics,
            }
            self.ckpt_manager.save(state, epoch, score=val_iou)

            # Early stopping
            if val_iou > self.best_iou:
                self.best_iou = val_iou
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.cfg.training.early_stopping_patience:
                    logger.info(
                        "Early stopping at epoch %d (patience=%d)",
                        epoch + 1, self.cfg.training.early_stopping_patience,
                    )
                    break

        self.writer.close()
        logger.info("Training complete. Best IoU: %.4f", self.best_iou)
        return {"best_iou": self.best_iou}

    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad()
        acc = MetricAccumulator()

        for step, batch in enumerate(self.train_loader):
            loss_dict = train_step(
                self.model, batch, self.criterion, self.scaler,
                self.optimizer, self.device,
                accumulation_steps=self.cfg.training.gradient_accumulation,
                step=step,
            )
            acc.update(loss_dict, n=batch["image"].shape[0])

        return acc.compute()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        loss_acc = MetricAccumulator()
        metric_acc = MetricAccumulator()

        for batch in self.val_loader:
            loss_dict, metric_dict = val_step(
                self.model, batch, self.criterion, self.device,
                threshold=self.cfg.inference.threshold,
            )
            n = batch["image"].shape[0]
            loss_acc.update(loss_dict, n=n)
            metric_acc.update(metric_dict, n=n)

        metrics = metric_acc.compute()
        losses = loss_acc.compute()
        return {**metrics, **losses}


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def train_model(
    cfg: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    resume: Optional[str] = None,
) -> Dict[str, float]:
    """Top-level training entry point.

    Args:
        cfg: Project configuration.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        resume: Checkpoint to resume from.

    Returns:
        Dict with best validation metrics.
    """
    trainer = Trainer(cfg, train_loader, val_loader, resume=resume)
    return trainer.train()
