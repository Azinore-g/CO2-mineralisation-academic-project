"""Decoder: latent vector → 3D field."""

from __future__ import annotations

import torch
import torch.nn as nn


class Decoder(nn.Module):
    """Decodes latent vector to 3D state fields."""

    def __init__(
        self,
        out_channels: int,
        latent_dim: int,
        grid_shape: tuple[int, int, int],
        base_channels: int = 32,
    ):
        super().__init__()
        self.grid_shape = grid_shape
        self.out_channels = out_channels

        nz, ny, nx = grid_shape

        # Start from a fixed low-resolution feature map and expand it. This is
        # independent of grid size, while the encoder may adaptively pool for
        # grids that are too small to support stride-2 convolutions.
        start_z, start_y, start_x = 2, 2, 2
        start_ch = base_channels * 8
        self.start_shape = (start_ch, start_z, start_y, start_x)
        flat_size = start_ch * start_z * start_y * start_x
        self.proj = nn.Linear(latent_dim, flat_size)

        layers = []
        ch_in = start_ch
        for i in range(3):
            ch_out = base_channels * (2 ** (2 - i))
            layers.extend([
                nn.ConvTranspose3d(ch_in, ch_out, 3, stride=2, padding=1, output_padding=1),
                nn.GroupNorm(min(8, ch_out), ch_out),
                nn.SiLU(),
            ])
            ch_in = ch_out

        layers.append(nn.Conv3d(ch_in, out_channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to state.

        Args:
            z: (B, latent_dim)

        Returns:
            x: (B, C, Z, Y, X)
        """
        h = self.proj(z)
        h = h.view(-1, *self.start_shape)
        x = self.net(h)
        x = torch.nn.functional.interpolate(
            x,
            size=self.grid_shape,
            mode="trilinear",
            align_corners=False,
        )
        return x