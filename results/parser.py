"""Parse GEM .sr3 (HDF5) output files into structured numpy arrays.

CMG 2021.10 writes simulation results as HDF5 with this structure:
  /SpatialProperties/<timestep_index>/<FIELD_NAME>  -> flat float32 array
  /General/MasterTimeTable/Offset in days         -> float64 array (days per timestep)

Cell ordering: I (x) fastest, then J (y), then K (z).
Flat array of length nx*ny*nz reshapes C-order to (nz, ny, nx).

Usage:
    states, times = parse_sr3("runs/geo_5000/g001/g001.sr3",
                              fields=("PRES", "SG", "MINERAL(11)", "MINERAL(12)", "MINERAL(13)"),
                              grid_shape=(4, 9, 9))
    # states: (T, C, nz, ny, nx) float32
    # times:  (T,) float64 days since start
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# HDF5 Path Constants (CMG 2021.10 .sr3 format)
# ──────────────────────────────────────────────────────────────────────────────

SPATIAL_PROPS_ROOT = "SpatialProperties"
TIME_TABLE_PATH = "General/MasterTimeTable"
TIME_COLUMN = "Offset in days"


# ──────────────────────────────────────────────────────────────────────────────
# Discovery Helpers
# ──────────────────────────────────────────────────────────────────────────────

def list_available_fields(sr3_path: Path) -> list[str]:
    """Return sorted list of field names available in the .sr3 file."""
    with h5py.File(sr3_path, "r") as f:
        # Find first numeric timestep group
        groups = [k for k in f[SPATIAL_PROPS_ROOT].keys() if k.isdigit()]
        if not groups:
            return []
        first = sorted(groups)[0]
        return sorted(f[f"{SPATIAL_PROPS_ROOT}/{first}"].keys())


def list_timestep_indices(sr3_path: Path) -> list[int]:
    """Return sorted list of timestep indices present in the file."""
    with h5py.File(sr3_path, "r") as f:
        return sorted(int(k) for k in f[SPATIAL_PROPS_ROOT].keys() if k.isdigit())


def read_time_offsets(sr3_path: Path) -> np.ndarray:
    """Read the MasterTimeTable 'Offset in days' column as float64 array."""
    with h5py.File(sr3_path, "r") as f:
        return f[TIME_TABLE_PATH][TIME_COLUMN][:].astype(np.float64)


# ──────────────────────────────────────────────────────────────────────────────
# Core Extraction
# ──────────────────────────────────────────────────────────────────────────────

def parse_sr3(
    sr3_path: Path | str,
    fields: Sequence[str],
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract requested fields from all timesteps in an .sr3 file.

    Parameters
    ----------
    sr3_path: Path to .sr3 file
    fields: Sequence of field names (e.g., ["PRES", "SG", "MINERAL(11)"])
    grid_shape: Tuple (nz, ny, nx) — note Z, Y, X order

    Returns
    -------
    states: np.ndarray of shape (n_timesteps, n_fields, nz, ny, nx), dtype float32
    times_days: np.ndarray of shape (n_timesteps,), dtype float64 — simulation time in days

    Raises
    ------
    KeyError: If any requested field is not present in the file
    ValueError: If flat array size doesn't match grid_shape product
    FileNotFoundError: If .sr3 file doesn't exist
    """
    sr3_path = Path(sr3_path)
    if not sr3_path.exists():
        raise FileNotFoundError(f".sr3 file not found: {sr3_path}")

    with h5py.File(sr3_path, "r") as f:
        # Discover timestep groups (numeric keys under SpatialProperties)
        timestep_keys = sorted(
            (k for k in f[SPATIAL_PROPS_ROOT].keys() if k.isdigit()),
            key=int,
        )
        if not timestep_keys:
            raise ValueError(f"No timestep groups found in {sr3_path}")

        # Validate all requested fields exist (check first timestep)
        first_group = f[f"{SPATIAL_PROPS_ROOT}/{timestep_keys[0]}"]
        available_fields = set(first_group.keys())
        missing = [name for name in fields if name not in available_fields]
        if missing:
            raise KeyError(
                f"{sr3_path.name}: missing fields {missing}; available={sorted(available_fields)}"
            )

        # Read time offsets once
        time_offsets = f[TIME_TABLE_PATH][TIME_COLUMN][:].astype(np.float64)

        # Pre-allocate output array
        n_timesteps = len(timestep_keys)
        n_fields = len(fields)
        nz, ny, nx = grid_shape
        n_cells = nz * ny * nx

        states = np.empty((n_timesteps, n_fields, nz, ny, nx), dtype=np.float32)

        # Extract each timestep
        for t, key in enumerate(timestep_keys):
            group = f[f"{SPATIAL_PROPS_ROOT}/{key}"]
            timestep_index = int(key)

            for c, field_name in enumerate(fields):
                flat = np.asarray(group[field_name][:], dtype=np.float32)

                if flat.size != n_cells:
                    raise ValueError(
                        f"{field_name}@{key}: {flat.size} values, "
                        f"expected {n_cells} (grid {grid_shape})"
                    )

                # Reshape: flat (I fastest, J, K) -> (nz, ny, nx) C-order
                states[t, c] = flat.reshape(grid_shape)

        # Map timestep indices to simulation days
        times_days = time_offsets[[int(k) for k in timestep_keys]]

    return states, times_days


# ──────────────────────────────────────────────────────────────────────────────
# Convenience: Extract from Run Directory
# ──────────────────────────────────────────────────────────────────────────────

def parse_run_directory(
    run_dir: Path | str,
    fields: Sequence[str],
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Find .sr3 in a run directory and extract fields.

    Looks for '<run_dir_name>.sr3' first, falls back to any *.sr3.
    """
    run_dir = Path(run_dir)
    expected = run_dir / f"{run_dir.name}.sr3"

    if expected.exists():
        sr3_path = expected
    else:
        candidates = list(run_dir.glob("*.sr3"))
        if not candidates:
            raise FileNotFoundError(f"No .sr3 file found in {run_dir}")
        sr3_path = candidates[0]

    return parse_sr3(sr3_path, fields, grid_shape)


# ──────────────────────────────────────────────────────────────────────────────
# Field Name Constants (CMG Standard for Geochemistry)
# ──────────────────────────────────────────────────────────────────────────────

# Mineral indices in gmghg006:
# MINERAL(11) = CALCITE
# MINERAL(12) = KAOLINITE
# MINERAL(13) = ANORTHITE

GEOCHEM_FIELDS = ("PRES", "SG", "MINERAL(11)", "MINERAL(12)", "MINERAL(13)")
"""Standard 5-channel field set for gmghg006-type geochemistry runs."""

FIELD_UNITS_FIELDS = ("PRES", "SG")
"""Standard 2-channel field set for gmghg001-type field-unit runs (no geochem)."""