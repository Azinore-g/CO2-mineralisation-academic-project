"""World Model: composes Encoder + Transition + Decoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import Encoder
from .transition import Transition
from .decoder import Decoder


class WorldModel(nn.Module):
    """Autoencoder with continuous-time latent dynamics."""

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        action_dim: int,
        grid_shape: tuple[int, int, int],
        base_channels: int = 32,
        transition_hidden: int = 256,
    ):
        super().__init__()
        self.grid_shape = grid_shape
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        self.encoder = Encoder(in_channels, latent_dim, grid_shape, base_channels)
        self.transition = Transition(latent_dim, action_dim, transition_hidden)
        self.decoder = Decoder(in_channels, latent_dim, grid_shape, base_channels)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        """State → latent.

        Args:
            s: (B, C, Z, Y, X)

        Returns:
            z: (B, latent_dim)
        """
        return self.encoder(s)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent → state reconstruction.

        Args:
            z: (B, latent_dim)

        Returns:
            s_hat: (B, C, Z, Y, X)
        """
        return self.decoder(z)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Integrate latent dynamics: z_{t+1} = z_t + f(z_t, a_t) * dt.

        Args:
            z: (B, latent_dim)
            a: (B, action_dim)
            dt: (B, 1) or (B,) — time step in 1000-year units

        Returns:
            z_next: (B, latent_dim)
        """
        rate = self.transition(z, a)
        if dt.dim() == 1:
            dt = dt.unsqueeze(-1)
        return z + rate * dt

    def forward(
        self,
        s_t: torch.Tensor,
        a_t: torch.Tensor,
        dt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full step: encode → predict → decode.

        Args:
            s_t: (B, C, Z, Y, X)
            a_t: (B, action_dim)
            dt: (B, 1) or (B,)

        Returns:
            s_tp1_hat: (B, C, Z, Y, X)
            z_t: (B, latent_dim)
            z_tp1: (B, latent_dim)
        """
        z_t = self.encode(s_t)
        z_tp1 = self.predict_next(z_t, a_t, dt)
        s_tp1_hat = self.decode(z_tp1)
        return s_tp1_hat, z_t, z_tp1