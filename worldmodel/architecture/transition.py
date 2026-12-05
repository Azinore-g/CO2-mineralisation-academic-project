"""Latent transition: dz/dt = f(z, a)."""

from __future__ import annotations

import torch
import torch.nn as nn


class Transition(nn.Module):
    """Continuous-time latent dynamics: z_{t+1} = z_t + f(z_t, a_t) * dt."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Compute latent rate dz/dt.

        Args:
            z: (B, latent_dim)
            a: (B, action_dim)

        Returns:
            rate: (B, latent_dim)
        """
        x = torch.cat([z, a], dim=-1)
        return self.net(x)