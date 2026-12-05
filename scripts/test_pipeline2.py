"""Test script for Pipeline 2 components."""

import sys
from pathlib import Path

import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 60)
print("PIPELINE 2 COMPONENT TESTS")
print("=" * 60)

# 1. Test worldmodel imports
print("\n1. Testing worldmodel imports...")
try:
    from worldmodel import (
        WorldModel, Encoder, Decoder, Transition,
        FieldScaler, TransitionDataset, build_dataloaders,
        train_one_epoch, validate, save_ckpt, load_ckpt,
        get_device, seed_everything, WM_CONFIG, ensure_wm_dirs,
    )
    print("   All imports: OK")
except Exception as e:
    print(f"   FAILED: {e}")

# 2. Test device detection
print("\n2. Testing device detection...")
try:
    device = get_device()
    print(f"   Device: {device}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"   FAILED: {e}")

# 3. Test model construction with dummy dims
print("\n3. Testing model construction...")
try:
    import torch
    model = WorldModel(in_channels=5, latent_dim=64, action_dim=3, grid_shape=(4, 9, 9))
    print(f"   Model created: OK")
    print(f"   Params: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(2, 5, 4, 9, 9)
    a = torch.randn(2, 3)
    dt = torch.randn(2, 1)
    s_hat, z_t, z_tp1 = model(x, a, dt)
    print(f"   Forward pass: OK")
    print(f"   Output shapes: s_hat={s_hat.shape}, z_t={z_t.shape}, z_tp1={z_tp1.shape}")
except Exception as e:
    print(f"   FAILED: {e}")

# 4. Test scaler
print("\n4. Testing FieldScaler...")
try:
    import numpy as np
    scaler = FieldScaler()
    data = np.random.randn(10, 5, 4, 9, 9).astype(np.float32)
    scaler.fit(data)
    normed = scaler.transform(data)
    denormed = scaler.inverse_transform(normed)
    assert np.allclose(data, denormed, atol=1e-5)
    print("   Scaler fit/transform/inverse: OK")
except Exception as e:
    print(f"   FAILED: {e}")

# 5. Test config
print("\n5. Testing config...")
try:
    print(f"   WM_CONFIG: latent_dim={WM_CONFIG.latent_dim}, batch_size={WM_CONFIG.batch_size}")
    print(f"   Paths: ckpt_dir={WM_CONFIG.ckpt_dir}")
except Exception as e:
    print(f"   FAILED: {e}")

print("\n" + "=" * 60)
print("ALL PIPELINE 2 COMPONENT TESTS COMPLETE")
print("=" * 60)
print("\nNext: Run training with actual data")
print("  python scripts/train_surrogate.py --run-dir runs/geo_5000 --epochs 10")