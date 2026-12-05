"""Build dataloaders from run directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .scaler import FieldScaler
from .dataset import TransitionDataset


ACTION_LO = np.array([2.0e5, 15000.0, 2010.0], dtype=np.float64)
ACTION_HI = np.array([1.5e6, 60000.0, 2025.0], dtype=np.float64)


def norm_action(a: np.ndarray) -> np.ndarray:
    """Normalize action to [-1, 1]."""
    return (2.0 * (a - ACTION_LO) / (ACTION_HI - ACTION_LO) - 1.0).astype(np.float32)


def subsample(states: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample trajectory to k timesteps."""
    if len(states) <= k:
        idx = np.arange(len(states))
    else:
        idx = np.unique(np.linspace(0, len(states) - 1, k).round().astype(int))
    return states[idx], idx


def load_from_run_dir(
    run_dir: Path,
    max_steps: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all successful runs, return (S_t, A_t, dt, S_{t+1}) arrays.

    Returns:
        S_t: (N, C, Z, Y, X)
        A_t: (N, 3)
        dt: (N,)
        S_next: (N, C, Z, Y, X)
    """
    s_groups, a_groups, d_groups, next_groups = _load_transition_groups(run_dir, max_steps)
    if not s_groups:
        raise ValueError(f"No valid trajectories in {run_dir}")

    return (
        np.concatenate(s_groups),
        np.concatenate(a_groups),
        np.concatenate(d_groups),
        np.concatenate(next_groups),
    )


def _load_transition_groups(
    run_dir: Path,
    max_steps: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Load transitions grouped by their source trajectory."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    s_groups: list[np.ndarray] = []
    a_groups: list[np.ndarray] = []
    d_groups: list[np.ndarray] = []
    next_groups: list[np.ndarray] = []
    expected_shape: tuple[int, ...] | None = None

    for entry in manifest:
        if not entry.get("ok"):
            continue
        npz_path = run_dir / f"{entry['name']}.npz"
        if not npz_path.exists():
            continue

        data = np.load(npz_path)
        if "states" not in data or "times" not in data or "action" not in data:
            raise ValueError(f"{npz_path.name}: required states, times, or action data is missing")

        states, idx = subsample(data["states"], max_steps)
        times = data["times"][idx]
        action = norm_action(data["action"])
        states = np.asarray(states, dtype=np.float32)

        if states.ndim != 5:
            raise ValueError(
                f"{npz_path.name}: expected states shape (T, C, Z, Y, X), got {states.shape}"
            )
        if not np.isfinite(states).all():
            raise ValueError(f"{npz_path.name}: states contain NaN or infinite values")
        if not np.isfinite(action).all():
            raise ValueError(f"{npz_path.name}: action contains NaN or infinite values")
        if expected_shape is None:
            expected_shape = states.shape[1:]
        elif states.shape[1:] != expected_shape:
            raise ValueError(
                f"{npz_path.name}: state shape {states.shape[1:]} does not match {expected_shape}"
            )
        if len(states) < 2:
            continue

        dts = (times[1:] - times[:-1]) / 365.25 / 1000.0
        if not np.isfinite(dts).all() or np.any(dts <= 0):
            raise ValueError(f"{npz_path.name}: time offsets must be finite and increasing")

        s_groups.append(states[:-1])
        next_groups.append(states[1:])
        a_groups.append(np.repeat(action[None, :], len(states) - 1, axis=0))
        d_groups.append(dts.astype(np.float32))

    return s_groups, a_groups, d_groups, next_groups


def build_dataloaders(
    run_dir: Path,
    batch_size: int = 16,
    max_steps: int = 24,
    val_split: float = 0.2,
    seed: int = 1234,
) -> Tuple[DataLoader, DataLoader, FieldScaler, tuple]:
    """Build train/val dataloaders.

    Returns:
        train_dl, val_dl, scaler, data_shape (C, Z, Y, X)
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be strictly between 0 and 1")

    s_groups, a_groups, d_groups, next_groups = _load_transition_groups(run_dir, max_steps)
    n_runs = len(s_groups)
    if n_runs < 2:
        raise ValueError("At least two valid trajectories are required for train/validation split")

    n_val = max(1, int(round(n_runs * val_split)))
    n_val = min(n_val, n_runs - 1)
    permutation = np.random.default_rng(seed).permutation(n_runs)
    val_indices = set(permutation[:n_val].tolist())
    train_indices = [i for i in range(n_runs) if i not in val_indices]

    def concatenate(indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate([s_groups[i] for i in indices]),
            np.concatenate([a_groups[i] for i in indices]),
            np.concatenate([d_groups[i] for i in indices]),
            np.concatenate([next_groups[i] for i in indices]),
        )

    S_train, A_train, D_train, S_next_train = concatenate(train_indices)
    S_val, A_val, D_val, S_next_val = concatenate(sorted(val_indices))

    scaler = FieldScaler().fit(S_train)
    S_train_n = scaler.transform(S_train).astype(np.float32)
    S_next_train_n = scaler.transform(S_next_train).astype(np.float32)
    S_val_n = scaler.transform(S_val).astype(np.float32)
    S_next_val_n = scaler.transform(S_next_val).astype(np.float32)

    train_ds = TransitionDataset(
        torch.from_numpy(S_train_n),
        torch.from_numpy(A_train),
        torch.from_numpy(D_train[:, None]),
        torch.from_numpy(S_next_train_n),
    )
    val_ds = TransitionDataset(
        torch.from_numpy(S_val_n),
        torch.from_numpy(A_val),
        torch.from_numpy(D_val[:, None]),
        torch.from_numpy(S_next_val_n),
    )

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    data_shape = S_train.shape[1:]  # (C, Z, Y, X)

    return train_dl, val_dl, scaler, data_shape