"""Test full training pipeline with synthetic data."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from worldmodel import (
    WorldModel, build_dataloaders, train_one_epoch, validate,
    save_ckpt, load_ckpt, get_device, seed_everything, FieldScaler,
    WM_CONFIG, ensure_wm_dirs,
)


def create_synthetic_data(run_dir: Path, n_runs: int = 8, n_steps: int = 24):
    """Create synthetic .npz files and manifest for testing."""
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for i in range(n_runs):
        name = f"g{i:03d}"
        states = np.random.randn(n_steps, 5, 4, 9, 9).astype(np.float32)
        times = np.linspace(0, 5000 * 365.25, n_steps).astype(np.float64)
        action = np.array([
            np.random.uniform(2e5, 1.5e6),
            np.random.uniform(15000, 60000),
            np.random.randint(2010, 2025)
        ], dtype=np.float64)

        np.savez_compressed(
            run_dir / f"{name}.npz",
            states=states,
            times=times,
            action=action,
        )
        manifest.append({
            "name": name,
            "ok": True,
            "stg": float(action[0]),
            "bhp": float(action[1]),
            "shutin_year": int(action[2]),
            "wall_seconds": 10.0,
            "errors": [],
            "steps": n_steps,
        })

    import json
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Created {n_runs} synthetic runs in {run_dir}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "geo_5000"

        # Create synthetic data
        create_synthetic_data(run_dir, n_runs=8, n_steps=24)

        # Build dataloaders
        seed_everything(1234)
        device = get_device()
        ensure_wm_dirs()

        train_dl, val_dl, scaler, data_shape = build_dataloaders(
            run_dir, batch_size=4, max_steps=24, val_split=0.25, seed=1234
        )

        in_channels, *grid_shape = data_shape
        print(f"Data shape: {data_shape}, train batches: {len(train_dl)}, val batches: {len(val_dl)}")

        # Model
        model = WorldModel(
            in_channels=in_channels,
            latent_dim=32,
            action_dim=3,
            grid_shape=tuple(grid_shape),
            base_channels=16,
            transition_hidden=128,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # Quick training
        print("Training...")
        for epoch in range(5):
            tr = train_one_epoch(model, train_dl, opt, device, 0.5)
            vl = validate(model, val_dl, device, 0.5)
            print(f"  Epoch {epoch}: train={tr[0]:.5f}, val={vl[0]:.5f}")

        # Save checkpoint
        ckpt_path = Path(tmp) / "test_ckpt.pt"
        save_ckpt(model, opt, 5, ckpt_path, meta={"test": True})
        print(f"Checkpoint saved: {ckpt_path}")

        # Test load
        model2 = WorldModel(
            in_channels=in_channels,
            latent_dim=32,
            action_dim=3,
            grid_shape=tuple(grid_shape),
            base_channels=16,
            transition_hidden=128,
        ).to(device)
        load_ckpt(model2, ckpt_path, device=device)
        print("Checkpoint load: OK")

    print("\n[PASS] Synthetic training test PASSED")


if __name__ == "__main__":
    main()