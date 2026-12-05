"""Encoder: 3D CNN → latent vector."""

from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Encodes 3D state fields to latent representation.

    Adapts to grid size: uses stride-2 convs only when spatial dims allow,
    otherwise uses stride-1 + adaptive pooling.
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        grid_shape: tuple[int, int, int],
        base_channels: int = 32,
    ):
        super().__init__()
        self.grid_shape = grid_shape
        self.latent_dim = latent_dim

        nz, ny, nx = grid_shape

        # Determine how many stride-2 layers we can afford
        # Each stride-2 reduces spatial dims by ~2
        min_dim = min(nz, ny, nx)
        max_stride2_layers = 0
        while min_dim > 4:
            min_dim = (min_dim + 1) // 2
            max_stride2_layers += 1
        max_stride2_layers = min(max_stride2_layers, 3)  # Cap at 3

        layers = []
        ch_in = in_channels
        ch_out = base_channels

        # First conv (always stride 1)
        layers.extend([
            nn.Conv3d(ch_in, ch_out, 3, padding=1),
            nn.GroupNorm(min(8, ch_out), ch_out),
            nn.SiLU(),
        ])
        ch_in = ch_out

        # Stride-2 layers (up to max_stride2_layers)
        for i in range(max_stride2_layers):
            ch_out = base_channels * (2 ** (i + 1))
            layers.extend([
                nn.Conv3d(ch_in, ch_out, 3, stride=2, padding=1),
                nn.GroupNorm(min(8, ch_out), ch_out),
                nn.SiLU(),
            ])
            ch_in = ch_out

        # If we couldn't use 3 stride-2 layers, add adaptive pool to fixed size
        if max_stride2_layers < 3:
            layers.append(nn.AdaptiveAvgPool3d((2, 2, 2)))

        layers.append(nn.Flatten())

        self.net = nn.Sequential(*layers)

        # Compute flattened size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *grid_shape)
            flat_size = self.net(dummy).shape[1]

        self.proj = nn.Linear(flat_size, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode state to latent.

        Args:
            x: (B, C, Z, Y, X)

        Returns:
            z: (B, latent_dim)
        """
        h = self.net(x)
        z = self.proj(h)
        return z