"""Predict a reservoir response for a chosen action using the trained world model.

The model is rolled forward autoregressively from the shared initial state at t=0
over the same CMG report times (0 -> 3000 years). The result is saved in the same
.npz format as the CMG data, so it can be reused by the evaluation/plotting tools.

Examples:
    python scripts/predict_actions.py --stg 800000 --bhp 35000 --shutin 2018

    # Also compare the free rollout against a held-out CMG run
    python scripts/predict_actions.py --stg 1018082 --bhp 35872 --shutin 2024 \
        --compare-with runs/test_5000/g004.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from worldmodel import (
    WorldModel,
    FieldScaler,
    load_ckpt,
    get_device,
    WM_CONFIG,
)
from worldmodel.data.loader import ACTION_LO, ACTION_HI, norm_action, subsample
from evaluate_model import compute_metrics, print_metrics_table

FIELD_NAMES = ["PRES", "SG", "Calcite", "Kaolinite", "Anorthite"]
FIELD_UNITS = ["kPa", "fraction", "kg/m3", "kg/m3", "kg/m3"]
MINERAL_NAMES = ["Calcite", "Kaolinite", "Anorthite"]
MINERAL_INDICES = [2, 3, 4]
LAYER_IDX = 2  # middle layer of the 4-layer grid, used for 2D slices


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Predict the 3000-year reservoir response for one action."
    )
    ap.add_argument("--stg", type=float, required=True,
                    help="Injection rate (m3/day), valid 2.0e5 to 1.5e6")
    ap.add_argument("--bhp", type=float, required=True,
                    help="Bottom-hole pressure limit (kPa), valid 15000 to 60000")
    ap.add_argument("--shutin", type=int, required=True,
                    help="Shut-in year (calendar year), valid 2010 to 2025")
    ap.add_argument("--ckpt", default="runs/worldmodel/checkpoints/geochem.pt",
                    help="Model checkpoint path")
    ap.add_argument("--scaler", default="runs/worldmodel/geochem_scaler.json",
                    help="Normalization statistics path")
    ap.add_argument("--reference", default=None,
                    help="CMG .npz supplying the t=0 state and report times "
                         "(default: first available run in runs/eval_5000, runs/test_5000, runs/train_data_5000)")
    ap.add_argument("--out-dir", default="figures/worldmodel",
                    help="Directory for prediction figures")
    ap.add_argument("--save-dir", default="runs/predictions",
                    help="Directory for the predicted .npz trajectory")
    ap.add_argument("--name", default=None,
                    help="Output name (default: built from the action)")
    ap.add_argument("--max-steps", type=int, default=24,
                    help="Subsample the report times to this many steps "
                         "(default 24, the training grid; 0 = all 28)")
    ap.add_argument("--compare-with", default=None,
                    help="Held-out CMG .npz to compare the free rollout against")
    return ap.parse_args()


def default_reference() -> Path:
    """Return the first existing CMG run used for the initial state and time grid."""
    candidates = [
        Path("runs/eval_5000/g000.npz"),
        Path("runs/test_5000/g000.npz"),
        Path("runs/train_data_5000/g000.npz"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "No reference CMG run found. Pass --reference path/to/run.npz "
        "(or generate data first with scripts/generate_training_data.py)."
    )


def load_model(ckpt_path: Path, scaler_path: Path, device: torch.device):
    """Load the trained world model and its field scaler."""
    meta_path = ckpt_path.with_suffix(".json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text())
    model = WorldModel(
        in_channels=meta["in_channels"],
        latent_dim=meta["latent_dim"],
        action_dim=meta["action_dim"],
        grid_shape=tuple(meta["grid_shape"]),
        base_channels=WM_CONFIG.base_channels,
        transition_hidden=WM_CONFIG.transition_hidden,
    ).to(device)

    load_ckpt(model, ckpt_path, device=device)
    model.eval()

    scaler = FieldScaler().load(scaler_path)
    return model, scaler


def validate_action(action: np.ndarray) -> list[str]:
    """Return a list of range violations (empty means the action is in range)."""
    labels = ["STG (m3/day)", "BHP (kPa)", "Shut-in year"]
    problems = []
    for i, label in enumerate(labels):
        if action[i] < ACTION_LO[i] or action[i] > ACTION_HI[i]:
            problems.append(
                f"  {label:16s} got {action[i]:.6g}, valid "
                f"{ACTION_LO[i]:.6g} to {ACTION_HI[i]:.6g}"
            )
    return problems


def predict_trajectory(
    model: WorldModel,
    scaler: FieldScaler,
    initial_state: np.ndarray,
    times_days: np.ndarray,
    action: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Free autoregressive rollout from t=0 over the given report times.

    Returns:
        states: (T, C, Z, Y, X) in physical units, including the initial state.
    """
    dts = (np.diff(times_days) / 365.25 / 1000.0).astype(np.float32)
    a_t = torch.from_numpy(norm_action(action)[None, :]).to(device)

    s = torch.from_numpy(
        scaler.transform(initial_state[None].astype(np.float32)).astype(np.float32)
    ).to(device)

    states = [initial_state.astype(np.float64)]
    with torch.no_grad():
        for step in range(len(dts)):
            dt = torch.tensor([[float(dts[step])]], dtype=torch.float32, device=device)
            s_next, _, _ = model(s, a_t, dt)
            states.append(scaler.inverse_transform(s_next.cpu().numpy())[0])
            s = s_next

    return np.stack(states)


def nearest_indices(times_years: np.ndarray, years: list[float]) -> list[int]:
    """Index of the report time closest to each requested year."""
    return [int(np.argmin(np.abs(times_years - y))) for y in years]


def match_times(target_days: np.ndarray, source_days: np.ndarray) -> np.ndarray:
    """Map each target time to the nearest index in the source run."""
    idx = np.array([int(np.argmin(np.abs(source_days - t))) for t in target_days])
    diffs = np.abs(source_days[idx] - target_days)
    if diffs.max() > 1.0:
        raise ValueError(
            "The comparison run does not share the prediction time grid "
            f"(max difference {diffs.max():.1f} days)."
        )
    return idx


def action_label(action: np.ndarray) -> str:
    """Compact one-line description of the action, for figure titles."""
    return (f"STG {action[0]:.3g} m3/day  |  BHP {action[1]:.0f} kPa  |  "
            f"Shut-in {action[2]:.0f}")


def plot_prediction_snapshots(states: np.ndarray, times_years: np.ndarray,
                              action: np.ndarray, out_dir: Path, name: str):
    """2D slices of every predicted field at selected years."""
    years = [0, 10, 100, 1000, 3000]
    idx = nearest_indices(times_years, years)

    fig, axes = plt.subplots(len(FIELD_NAMES), len(idx), figsize=(13, 11),
                             constrained_layout=True)
    for c, field in enumerate(FIELD_NAMES):
        vmin = min(states[i, c, LAYER_IDX].min() for i in idx)
        vmax = max(states[i, c, LAYER_IDX].max() for i in idx)

        for j, i in enumerate(idx):
            ax = axes[c, j]
            im = ax.imshow(states[i, c, LAYER_IDX], cmap="viridis",
                           vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_title(f"Year {times_years[i]:.0f}", fontsize=10)
            if j == 0:
                ax.set_ylabel(field, fontsize=10, fontweight="bold")

        fig.colorbar(im, ax=axes[c, :].tolist(), fraction=0.025, pad=0.01,
                     label=FIELD_UNITS[c])

    fig.suptitle(f"Predicted Reservoir Fields  |  {action_label(action)}  "
                 f"(layer {LAYER_IDX + 1}/4)", fontsize=12, fontweight="bold")
    plt.savefig(out_dir / f"prediction_fields_{name}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_prediction_timeseries(states: np.ndarray, times_years: np.ndarray,
                               action: np.ndarray, out_dir: Path, name: str):
    """Spatial averages of the free rollout across the full horizon."""
    mask = times_years > 0
    years = times_years[mask]
    means = states.mean(axis=(2, 3, 4))[mask]

    fig, axes = plt.subplots(len(FIELD_NAMES), 1, figsize=(9, 9.5),
                             sharex=True, constrained_layout=True)
    for c, field in enumerate(FIELD_NAMES):
        ax = axes[c]
        ax.plot(years, means[:, c], "o-", color="#d62728", linewidth=1.6,
                markersize=4, label="World Model (free rollout)")
        ax.set_ylabel(f"{field} (avg)", fontsize=9)
        ax.set_title(f"{field}: Spatial Average", fontsize=10, pad=5)
        ax.grid(True, alpha=0.3, which="both")
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, loc="best")

    axes[-1].set_xlabel("Simulation Time (years, log scale)", fontsize=10)
    axes[-1].set_xscale("log")
    fig.suptitle(f"Predicted Spatial Averages — Full Horizon  |  {action_label(action)}",
                 fontsize=11, fontweight="bold")
    plt.savefig(out_dir / f"prediction_timeseries_{name}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_prediction_mass(states: np.ndarray, times_years: np.ndarray,
                         action: np.ndarray, out_dir: Path, name: str):
    """Total mineral mass in the domain across the full horizon."""
    mask = times_years > 0
    years = times_years[mask]
    masses = states.sum(axis=(2, 3, 4))[mask]

    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True,
                             constrained_layout=True)
    for ax, field, c in zip(axes, MINERAL_NAMES, MINERAL_INDICES):
        ax.plot(years, masses[:, c], "o-", color="#d62728", linewidth=1.6,
                markersize=4, label="World Model (free rollout)")
        ax.set_ylabel(f"Total {field} Mass", fontsize=9)
        ax.set_title(f"{field}: Total Mineral Mass in Domain", fontsize=10, pad=5)
        ax.grid(True, alpha=0.3, which="both")
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, loc="best")

    axes[-1].set_xlabel("Simulation Time (years, log scale)", fontsize=10)
    axes[-1].set_xscale("log")
    fig.suptitle(f"Predicted Mineral Mass (CO2 Trapping) — Full Horizon  |  {action_label(action)}",
                 fontsize=11, fontweight="bold")
    plt.savefig(out_dir / f"prediction_mass_{name}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_comparison_timeseries(pred: np.ndarray, true: np.ndarray,
                               times_years: np.ndarray, tag: str,
                               out_dir: Path):
    """CMG vs free rollout spatial averages across the full horizon."""
    mask = times_years > 0
    years = times_years[mask]
    pred_means = pred.mean(axis=(2, 3, 4))[mask]
    true_means = true.mean(axis=(2, 3, 4))[mask]

    fig, axes = plt.subplots(len(FIELD_NAMES), 1, figsize=(9, 9.5),
                             sharex=True, constrained_layout=True)
    for c, field in enumerate(FIELD_NAMES):
        ax = axes[c]
        ax.plot(years, true_means[:, c], "o-", color="black", linewidth=1.5,
                markersize=4, label="CMG (true)")
        ax.plot(years, pred_means[:, c], "s--", color="#d62728", linewidth=1.5,
                markersize=4, label="World Model (free rollout)")
        ax.set_ylabel(f"{field} (avg)", fontsize=9)
        ax.set_title(f"{field}: Spatial Average", fontsize=10, pad=5)
        ax.grid(True, alpha=0.3, which="both")
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, loc="best")

    axes[-1].set_xlabel("Simulation Time (years, log scale)", fontsize=10)
    axes[-1].set_xscale("log")
    fig.suptitle(f"Free Rollout vs CMG — Full Horizon — {tag}",
                 fontsize=11, fontweight="bold")
    plt.savefig(out_dir / f"comparison_timeseries_{tag}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_comparison_mass(pred: np.ndarray, true: np.ndarray,
                         times_years: np.ndarray, tag: str, out_dir: Path):
    """CMG vs free rollout total mineral mass across the full horizon."""
    mask = times_years > 0
    years = times_years[mask]
    pred_mass = pred.sum(axis=(2, 3, 4))[mask]
    true_mass = true.sum(axis=(2, 3, 4))[mask]

    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True,
                             constrained_layout=True)
    for ax, field, c in zip(axes, MINERAL_NAMES, MINERAL_INDICES):
        ax.plot(years, true_mass[:, c], "o-", color="black", linewidth=1.5,
                markersize=4, label="CMG (true)")
        ax.plot(years, pred_mass[:, c], "s--", color="#d62728", linewidth=1.5,
                markersize=4, label="World Model (free rollout)")
        ax.set_ylabel(f"Total {field} Mass", fontsize=9)
        ax.set_title(f"{field}: Total Mineral Mass in Domain", fontsize=10, pad=5)
        ax.grid(True, alpha=0.3, which="both")
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, loc="best")

    axes[-1].set_xlabel("Simulation Time (years, log scale)", fontsize=10)
    axes[-1].set_xscale("log")
    fig.suptitle(f"Free Rollout vs CMG — Mineral Mass — {tag}",
                 fontsize=11, fontweight="bold")
    plt.savefig(out_dir / f"comparison_mass_{tag}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_comparison_snapshots(pred: np.ndarray, true: np.ndarray,
                              times_years: np.ndarray, tag: str, out_dir: Path):
    """Side-by-side 2D slices: CMG and free rollout at two years."""
    years = [10, 3000]
    idx = nearest_indices(times_years, years)

    fig, axes = plt.subplots(len(FIELD_NAMES), len(idx) * 2, figsize=(11, 13),
                             constrained_layout=True)
    for c, field in enumerate(FIELD_NAMES):
        vmin = min(min(pred[i, c, LAYER_IDX].min(), true[i, c, LAYER_IDX].min())
                   for i in idx)
        vmax = max(max(pred[i, c, LAYER_IDX].max(), true[i, c, LAYER_IDX].max())
                   for i in idx)

        for j, i in enumerate(idx):
            for k, (label, arr) in enumerate([("CMG", true), ("Pred", pred)]):
                ax = axes[c, 2 * j + k]
                im = ax.imshow(arr[i, c, LAYER_IDX], cmap="viridis",
                               vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_title(f"{label} — Year {times_years[i]:.0f}",
                                 fontsize=9)
            if j == 0:
                axes[c, 0].set_ylabel(field, fontsize=10, fontweight="bold")

        fig.colorbar(im, ax=axes[c, :].tolist(), fraction=0.025, pad=0.01,
                     label=FIELD_UNITS[c])

    fig.suptitle(f"CMG vs Free Rollout — {tag}  (layer {LAYER_IDX + 1}/4)",
                 fontsize=12, fontweight="bold")
    plt.savefig(out_dir / f"comparison_fields_{tag}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def print_drift_table(pred: np.ndarray, true: np.ndarray,
                      times_years: np.ndarray):
    """NRMSE (%) at selected years - shows error growth with rollout length."""
    years = [1, 10, 100, 1000, 3000]
    idx = nearest_indices(times_years, years)

    print("\n=== Error growth over the free rollout (NRMSE, % of true field range) ===")
    header = "  " + f"{'Field':12s}" + "".join(f"{'Yr ' + str(y):>11s}" for y in years)
    header += f"{'All':>11s}"
    print(header)

    for c, field in enumerate(FIELD_NAMES):
        value_range = true[:, c].max() - true[:, c].min()
        value_range = max(value_range, 1e-12)
        row = f"  {field:12s}"
        for i in idx:
            rmse = np.sqrt(np.mean((pred[i, c] - true[i, c]) ** 2))
            row += f"{100.0 * rmse / value_range:>11.2f}"
        rmse_all = np.sqrt(np.mean((pred[:, c] - true[:, c]) ** 2))
        row += f"{100.0 * rmse_all / value_range:>11.2f}"
        print(row)


def main() -> int:
    args = parse_args()
    action = np.array([args.stg, args.bhp, float(args.shutin)], dtype=np.float64)

    problems = validate_action(action)
    if problems:
        print("Action is outside the simulated range. The model was trained only on:")
        print(f"  STG          {ACTION_LO[0]:.6g} to {ACTION_HI[0]:.6g} m3/day")
        print(f"  BHP          {ACTION_LO[1]:.6g} to {ACTION_HI[1]:.6g} kPa")
        print(f"  Shut-in year {ACTION_LO[2]:.0f} to {ACTION_HI[2]:.0f}")
        print("\nReceived:")
        print("\n".join(problems))
        return 1

    device = get_device()
    print(f"Device: {device}")

    reference = Path(args.reference) if args.reference else default_reference()
    if not reference.exists():
        print(f"Reference run not found: {reference}")
        return 1

    with np.load(reference) as ref:
        ref_states = ref["states"][:]
        times_days = ref["times"].astype(np.float64)

    if args.max_steps:
        _, idx = subsample(ref_states, args.max_steps)
        times_days = times_days[idx]

    initial_state = ref_states[0]
    times_years = times_days / 365.25

    if args.name:
        name = args.name
    elif args.compare_with:
        name = f"pred_vs_{Path(args.compare_with).stem}"
    else:
        name = (f"stg{action[0]:.0f}_bhp{action[1]:.0f}"
                f"_shutin{int(action[2])}")

    print(f"Action:    {action_label(action)}")
    print(f"Reference: {reference} (t=0 state and report times)")
    print(f"Horizon:   {times_years[0]:.0f} -> {times_years[-1]:.0f} years "
          f"({len(times_years)} report times)")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return 1

    model, scaler = load_model(ckpt_path, Path(args.scaler), device)

    t0 = time.perf_counter()
    pred = predict_trajectory(model, scaler, initial_state, times_days, action, device)
    elapsed = time.perf_counter() - t0

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{name}.npz"
    np.savez(
        save_path,
        states=pred.astype(np.float32),
        times=times_days,
        action=action,
    )

    print(f"\nFree rollout completed in {elapsed:.2f}s")
    print(f"Saved trajectory: {save_path}")

    print("\nPredicted field ranges:")
    for c, field in enumerate(FIELD_NAMES):
        print(f"  {field:12s} min={pred[:, c].min():>12.4g}  "
              f"max={pred[:, c].max():>12.4g}  ({FIELD_UNITS[c]})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_prediction_snapshots(pred, times_years, action, out_dir, name)
    plot_prediction_timeseries(pred, times_years, action, out_dir, name)
    plot_prediction_mass(pred, times_years, action, out_dir, name)
    print(f"Figures saved to {out_dir}:")
    print(f"  prediction_fields_{name}.png")
    print(f"  prediction_timeseries_{name}.png")
    print(f"  prediction_mass_{name}.png")

    if args.compare_with:
        compare_path = Path(args.compare_with)
        if not compare_path.exists():
            print(f"\nComparison run not found: {compare_path}")
            return 1

        with np.load(compare_path) as cmp:
            true_all = cmp["states"][:]
            cmp_times = cmp["times"].astype(np.float64)

        idx = match_times(times_days, cmp_times)
        true = true_all[idx]
        tag = compare_path.stem

        metrics = compute_metrics({"s_pred": pred, "s_true": true})
        print_metrics_table(metrics, f"Free-Rollout vs CMG - {tag} (no CMG feedback after t=0)")
        print_drift_table(pred, true, times_years)

        plot_comparison_timeseries(pred, true, times_years, tag, out_dir)
        plot_comparison_mass(pred, true, times_years, tag, out_dir)
        plot_comparison_snapshots(pred, true, times_years, tag, out_dir)
        print(f"\nComparison figures saved to {out_dir}:")
        print(f"  comparison_timeseries_{tag}.png")
        print(f"  comparison_mass_{tag}.png")
        print(f"  comparison_fields_{tag}.png")

    print("\nNote: this is a free autoregressive rollout - predictions are fed back")
    print("into the model, so errors compound over the 3000-year horizon.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
