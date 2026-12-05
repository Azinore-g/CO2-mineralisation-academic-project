"""Pipeline 2: Train world model surrogate — auto-discovers data dimensions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.optim import AdamW

# Project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from worldmodel import (
    WorldModel,
    build_dataloaders,
    train_one_epoch,
    validate,
    save_ckpt,
    get_device,
    seed_everything,
    WM_CONFIG,
    ensure_wm_dirs,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train world model surrogate")
    ap.add_argument("--run-dir", default="runs/train_data_5000", help="Directory with .npz + manifest")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs/worldmodel/checkpoints/geochem.pt")
    args = ap.parse_args()

    seed_everything(WM_CONFIG.seed)
    device = get_device()
    ensure_wm_dirs()
    print(f"Device: {device}")

    # 1. Build dataloaders — auto-discovers (C, Z, Y, X) from data
    train_dl, val_dl, scaler, data_shape = build_dataloaders(
        Path(args.run_dir),
        batch_size=args.batch,
        max_steps=WM_CONFIG.max_steps,
        val_split=WM_CONFIG.val_split,
        seed=WM_CONFIG.seed,
    )

    in_channels, *grid_shape = data_shape
    print(f"Discovered data shape: {data_shape} -> C={in_channels}, grid={grid_shape}")
    print(f"Train batches: {len(train_dl)}, Val batches: {len(val_dl)}")

    # 2. Save scaler
    scaler.save(Path("runs/worldmodel/geochem_scaler.json"))

    # 3. Build model with DISCOVERED dimensions
    model = WorldModel(
        in_channels=in_channels,
        latent_dim=args.latent,
        action_dim=3,
        grid_shape=tuple(grid_shape),
        base_channels=WM_CONFIG.base_channels,
        transition_hidden=WM_CONFIG.transition_hidden,
    ).to(device)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=WM_CONFIG.weight_decay)

    # 4. Train
    best = float("inf")
    for epoch in range(args.epochs):
        tr_loss, tr_pred, tr_recon = train_one_epoch(
            model, train_dl, opt, device, WM_CONFIG.recon_weight
        )
        vl_loss, vl_pred, vl_recon = validate(model, val_dl, device, WM_CONFIG.recon_weight)

        if vl_loss < best:
            best = vl_loss
            save_ckpt(
                model, opt, epoch, Path(args.out),
                meta={
                    "in_channels": in_channels,
                    "grid_shape": list(grid_shape),
                    "latent_dim": args.latent,
                    "action_dim": 3,
                    "best_val": best,
                    "data_shape": list(data_shape),
                }
            )

        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(
                f"Epoch {epoch:3d} | Train {tr_loss:.5f} (pred {tr_pred:.5f} + recon {tr_recon:.5f}) | "
                f"Val {vl_loss:.5f} (pred {vl_pred:.5f} + recon {vl_recon:.5f}) | Best {best:.5f}"
            )

    print(f"Saved {args.out} (best val {best:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())