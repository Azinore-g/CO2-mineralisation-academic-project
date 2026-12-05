"""Hyperparameters only — NO data dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class WorldModelConfig:
    # Architecture
    latent_dim: int = 64
    base_channels: int = 32
    transition_hidden: int = 256

    # Training
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 50
    recon_weight: float = 0.5
    val_split: float = 0.2
    max_steps: int = 24

    # Data
    seed: int = 1234

    # Paths
    ckpt_dir: Path = Path("runs/worldmodel/checkpoints")
    scaler_path: Path = Path("runs/worldmodel/geochem_scaler.json")
    fig_dir: Path = Path("figures/worldmodel")


WM_CONFIG = WorldModelConfig()


def ensure_wm_dirs(cfg: WorldModelConfig = WM_CONFIG):
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)