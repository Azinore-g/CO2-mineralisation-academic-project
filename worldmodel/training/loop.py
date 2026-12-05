"""Training loop utilities."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .losses import worldmodel_loss


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    recon_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Train for one epoch.

    Returns:
        avg_total_loss, avg_pred_loss, avg_recon_loss
    """
    model.train()
    total_loss = 0.0
    total_pred = 0.0
    total_recon = 0.0

    for s_t, a_t, dt, s_tp1 in loader:
        s_t = s_t.to(device, non_blocking=True)
        a_t = a_t.to(device, non_blocking=True)
        dt = dt.to(device, non_blocking=True)
        s_tp1 = s_tp1.to(device, non_blocking=True)

        optimizer.zero_grad()
        loss, pred, recon = worldmodel_loss(model, s_t, a_t, dt, s_tp1, recon_weight)
        loss.backward()
        optimizer.step()

        bs = s_t.size(0)
        total_loss += loss.item() * bs
        total_pred += pred.item() * bs
        total_recon += recon.item() * bs

    n = len(loader.dataset)
    return total_loss / n, total_pred / n, total_recon / n


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    recon_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Validate model.

    Returns:
        avg_total_loss, avg_pred_loss, avg_recon_loss
    """
    model.eval()
    total_loss = 0.0
    total_pred = 0.0
    total_recon = 0.0

    for s_t, a_t, dt, s_tp1 in loader:
        s_t = s_t.to(device, non_blocking=True)
        a_t = a_t.to(device, non_blocking=True)
        dt = dt.to(device, non_blocking=True)
        s_tp1 = s_tp1.to(device, non_blocking=True)

        loss, pred, recon = worldmodel_loss(model, s_t, a_t, dt, s_tp1, recon_weight)

        bs = s_t.size(0)
        total_loss += loss.item() * bs
        total_pred += pred.item() * bs
        total_recon += recon.item() * bs

    n = len(loader.dataset)
    return total_loss / n, total_pred / n, total_recon / n