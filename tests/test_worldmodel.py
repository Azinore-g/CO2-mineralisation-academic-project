import json

import numpy as np
import torch

from worldmodel import (
    FieldScaler,
    WorldModel,
    build_dataloaders,
    load_ckpt,
    save_ckpt,
)


def create_run_dir(tmp_path, n_runs=4, n_steps=8):
    run_dir = tmp_path / "geo_5000"
    run_dir.mkdir()
    manifest = []

    for i in range(n_runs):
        name = f"g{i:03d}"
        states = np.full(
            (n_steps, 5, 4, 9, 9),
            fill_value=i + 1,
            dtype=np.float32,
        )
        times = np.arange(n_steps, dtype=np.float64) * 365.25
        action = np.array([5e5, 30000.0, 2015.0], dtype=np.float64)
        np.savez_compressed(
            run_dir / f"{name}.npz",
            states=states,
            times=times,
            action=action,
        )
        manifest.append({"name": name, "ok": True})

    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


def test_worldmodel_forward_shapes():
    model = WorldModel(
        in_channels=5,
        latent_dim=32,
        action_dim=3,
        grid_shape=(4, 9, 9),
        base_channels=16,
        transition_hidden=64,
    )
    state = torch.randn(2, 5, 4, 9, 9)
    action = torch.randn(2, 3)
    dt = torch.tensor([[0.1], [0.2]])

    next_state, z_t, z_tp1 = model(state, action, dt)

    assert next_state.shape == state.shape
    assert z_t.shape == (2, 32)
    assert z_tp1.shape == (2, 32)


def test_decoder_does_not_zero_pad_or_collapse_spatial_field():
    model = WorldModel(
        in_channels=5,
        latent_dim=32,
        action_dim=3,
        grid_shape=(4, 9, 9),
        base_channels=16,
        transition_hidden=64,
    )
    torch.manual_seed(1234)
    latent = torch.randn(2, 32)

    decoded = model.decode(latent)

    assert decoded.shape == (2, 5, 4, 9, 9)
    assert torch.count_nonzero(decoded).item() > decoded.numel() // 2


def test_scaler_round_trip():
    states = np.random.default_rng(1234).normal(size=(20, 5, 4, 9, 9)).astype(np.float32)
    scaler = FieldScaler().fit(states)

    normalized = scaler.transform(states)
    restored = scaler.inverse_transform(normalized)

    np.testing.assert_allclose(restored, states, rtol=1e-5, atol=1e-5)


def test_dataloaders_split_at_trajectory_level(tmp_path):
    run_dir = create_run_dir(tmp_path)

    train_dl, val_dl, _, data_shape = build_dataloaders(
        run_dir,
        batch_size=4,
        max_steps=24,
        val_split=0.25,
        seed=1234,
    )

    assert data_shape == (5, 4, 9, 9)
    assert len(train_dl.dataset) == 21
    assert len(val_dl.dataset) == 7


def test_checkpoint_save_and_load(tmp_path):
    model = WorldModel(
        in_channels=5,
        latent_dim=32,
        action_dim=3,
        grid_shape=(4, 9, 9),
        base_channels=16,
        transition_hidden=64,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "model.pt"

    save_ckpt(model, optimizer, 3, ckpt, meta={"test": True})
    restored = WorldModel(
        in_channels=5,
        latent_dim=32,
        action_dim=3,
        grid_shape=(4, 9, 9),
        base_channels=16,
        transition_hidden=64,
    )
    meta = load_ckpt(restored, ckpt, device="cpu")

    assert meta == {"test": True}
