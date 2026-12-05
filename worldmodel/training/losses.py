"""Loss functions for world model training."""

from __future__ import annotations

import torch
import torch.nn as nn


def worldmodel_loss(
    model,
    s_t: torch.Tensor,
    a_t: torch.Tensor,
    dt: torch.Tensor,
    s_tp1: torch.Tensor,
    recon_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-objective loss: prediction + reconstruction.

    Returns:
        total_loss, pred_loss, recon_loss
    """
    s_tp1_hat, z_t, z_tp1 = model(s_t, a_t, dt)

    pred_loss = nn.functional.mse_loss(s_tp1_hat, s_tp1)

    recon_t = model.decode(model.encode(s_t))
    recon_tp1 = model.decode(model.encode(s_tp1))
    recon_loss = nn.functional.mse_loss(recon_t, s_t) + nn.functional.mse_loss(recon_tp1, s_tp1)

    total_loss = pred_loss + recon_weight * recon_loss
    return total_loss, pred_loss, recon_loss