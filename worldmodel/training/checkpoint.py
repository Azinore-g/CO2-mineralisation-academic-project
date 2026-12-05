"""Checkpoint save/load."""

from __future__ import annotations

import json
from pathlib import Path

import torch


def save_ckpt(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    path: Path,
    meta: dict | None = None,
):
    """Save model checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "meta": meta or {},
    }, path)

    if meta:
        meta_path = path.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=2))


def load_ckpt(
    model: torch.nn.Module,
    path: Path,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
) -> dict:
    """Load model checkpoint safely (weights_only=True prevents pickle RCE)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("meta", {})