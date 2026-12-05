"""Per-channel normalization for 3D fields."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class FieldScaler:
    """Normalize each channel independently across batch and spatial dims."""

    def __init__(self):
        self.mean: np.ndarray | None = None  # (C, 1, 1, 1)
        self.std: np.ndarray | None = None

    def fit(self, arr: np.ndarray) -> "FieldScaler":
        """Fit scaler on training data.

        Args:
            arr: (N, C, Z, Y, X)

        Returns:
            self
        """
        self.mean = arr.mean(axis=(0, 2, 3, 4), keepdims=True)
        self.std = arr.std(axis=(0, 2, 3, 4), keepdims=True) + 1e-8
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array."""
        return (arr - self.mean) / self.std

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Denormalize array."""
        return arr * self.std + self.mean

    def save(self, path: Path):
        """Save scaler to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "mean": self.mean.tolist(),
                "std": self.std.tolist(),
            }, f)

    def load(self, path: Path) -> "FieldScaler":
        """Load scaler from JSON."""
        with open(path) as f:
            d = json.load(f)
        self.mean = np.array(d["mean"])
        self.std = np.array(d["std"])
        return self