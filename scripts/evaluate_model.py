"""Evaluate trained world model and generate presentation figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from worldmodel import (
    WorldModel,
    FieldScaler,
    build_dataloaders,
    load_ckpt,
    get_device,
    WM_CONFIG,
)

FIELD_NAMES = ["PRES", "SG", "Calcite", "Kaolinite", "Anorthite"]


def load_model(ckpt_path: Path, device: torch.device) -> tuple[WorldModel, FieldScaler]:
    """Load model and scaler from checkpoint."""
    meta_path = ckpt_path.with_suffix(".json")
    with open(meta_path) as f:
        meta = json.load(f)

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

    scaler = FieldScaler()
    scaler.load(Path("runs/worldmodel/geochem_scaler.json"))

    return model, scaler


def evaluate_rollout(
    model: WorldModel,
    scaler: FieldScaler,
    npz_path: Path,
    device: torch.device,
    max_steps: int = 24,
) -> dict[str, np.ndarray]:
    """Run autoregressive rollout on a test trajectory and compute errors."""
    from worldmodel.data.loader import norm_action, subsample

    # Load single trajectory
    data = np.load(npz_path)
    states = data["states"]
    times = data["times"]
    action = norm_action(data["action"])

    # Subsample
    states, idx = subsample(states, max_steps)
    times = times[idx]

    # Create transitions
    S_t = states[:-1]
    S_next = states[1:]
    dts = (times[1:] - times[:-1]) / 365.25 / 1000.0
    A_t = np.repeat(action[None, :], len(S_t), axis=0)

    # Normalize
    S_t_n = scaler.transform(S_t.astype(np.float32))
    S_next_n = scaler.transform(S_next.astype(np.float32))

    # Convert to tensors (ensure float32)
    s_t = torch.from_numpy(S_t_n.astype(np.float32)).to(device)
    a_t = torch.from_numpy(A_t.astype(np.float32)).to(device)
    dt = torch.from_numpy(dts.astype(np.float32)).to(device).unsqueeze(-1)
    s_true = torch.from_numpy(S_next_n.astype(np.float32)).to(device)

    with torch.no_grad():
        # One-step prediction
        s_pred, _, _ = model(s_t, a_t, dt)

        # Autoregressive rollout
        rollout_steps = min(10, len(s_t))
        s_rollout = [s_t[0:1]]
        for i in range(rollout_steps):
            s_next, _, _ = model(s_rollout[-1], a_t[i:i+1], dt[i:i+1])
            s_rollout.append(s_next)
        s_rollout = torch.cat(s_rollout, dim=0)

    # Denormalize for interpretation
    s_pred_np = scaler.inverse_transform(s_pred.cpu().numpy())
    s_true_np = scaler.inverse_transform(s_true.cpu().numpy())
    s_rollout_np = scaler.inverse_transform(s_rollout.cpu().numpy())
    true_traj = scaler.inverse_transform(states.astype(np.float32))  # full true trajectory, aligned by year

    # Per-field RMSE (one-step)
    rmse_per_field = {}
    for c, name in enumerate(FIELD_NAMES):
        mse = np.mean((s_pred_np[:, c] - s_true_np[:, c]) ** 2)
        rmse_per_field[name] = np.sqrt(mse)

    # Times in years for the predicted timesteps (t=0 corresponds to times[1] since we predict t+1 from t)
    pred_times_years = times[1:] / 365.25  # Convert days to years

    return {
        "s_pred": s_pred_np,
        "s_true": s_true_np,
        "s_rollout": s_rollout_np,
        "true_traj": true_traj,             # true states at years all_times_years[i]
        "all_times_years": times / 365.25,  # year of every state in true_traj
        "rmse_per_field": rmse_per_field,
        "pred_times_years": pred_times_years,  # Years for each prediction timestep
        "rollout_times_years": np.concatenate([[times[0] / 365.25], pred_times_years[:rollout_steps]]),  # Includes initial state
    }


def plot_predictions(results: dict, out_dir: Path, run_name: str):
    """Plot one-step predictions — clear True vs Pred vs Error layout with years."""
    s_pred = results["s_pred"]
    s_true = results["s_true"]
    pred_times = results.get("pred_times_years", np.arange(len(s_true)))  # fallback to indices
    n_fields = len(FIELD_NAMES)

    layer_idx = 2  # middle layer of 4
    t_indices = [0, min(len(s_true) // 2, len(s_true) - 1)]

    # Smaller figure
    fig = plt.figure(figsize=(14, 14))
    gs = fig.add_gridspec(n_fields * 2, 3, hspace=0.12, wspace=0.04,
                          left=0.07, right=0.93, top=0.94, bottom=0.03)

    for c, name in enumerate(FIELD_NAMES):
        for row_idx, t in enumerate(t_indices):
            global_row = c * 2 + row_idx
            vmin = min(s_true[t, c].min(), s_pred[t, c].min())
            vmax = max(s_true[t, c].max(), s_pred[t, c].max())

            # Time label in years
            time_label = f"Year {pred_times[t]:.0f}" if t < len(pred_times) else f"t={t}"

            # TRUE
            ax_true = fig.add_subplot(gs[global_row, 0])
            im_true = ax_true.imshow(s_true[t, c, layer_idx], vmin=vmin, vmax=vmax, cmap="viridis")
            ax_true.axis("off")
            if row_idx == 0:
                ax_true.set_title("TRUE (CMG)", fontsize=10, pad=4, fontweight='bold')
            ax_true.text(-0.08, 0.5, time_label, transform=ax_true.transAxes,
                        fontsize=9, ha='right', va='center', rotation=90)

            # PREDICTED
            ax_pred = fig.add_subplot(gs[global_row, 1])
            im_pred = ax_pred.imshow(s_pred[t, c, layer_idx], vmin=vmin, vmax=vmax, cmap="viridis")
            ax_pred.axis("off")
            if row_idx == 0:
                ax_pred.set_title("PREDICTED (World Model)", fontsize=10, pad=4, fontweight='bold')

            # ERROR
            ax_err = fig.add_subplot(gs[global_row, 2])
            diff = s_pred[t, c, layer_idx] - s_true[t, c, layer_idx]
            vmax_err = max(abs(diff.min()), abs(diff.max()))
            im_err = ax_err.imshow(diff, vmin=-vmax_err, vmax=vmax_err, cmap="RdBu_r")
            ax_err.axis("off")
            if row_idx == 0:
                ax_err.set_title("ERROR (Pred − True)", fontsize=10, pad=4, fontweight='bold')

            # Colorbars - only on last field row
            if c == n_fields - 1:
                fig.colorbar(im_true, ax=[fig.add_subplot(gs[global_row, 0]),
                                          fig.add_subplot(gs[global_row, 1])],
                            orientation='vertical', fraction=0.04, pad=0.02,
                            label=f"{name} value")
                fig.colorbar(im_err, ax=ax_err,
                            orientation='vertical', fraction=0.04, pad=0.02,
                            label="Error")

        # Field label on far left
        ax_label = fig.add_subplot(gs[c*2 : c*2+2, 0])
        ax_label.axis("off")
        ax_label.text(-0.25, 0.5, name, transform=ax_label.transAxes,
                     fontsize=11, fontweight='bold', ha='center', va='center', rotation=90)

    fig.suptitle(f"One-Step Predictions vs CMG — {run_name} (Layer {layer_idx+1}/4)",
                 fontsize=13, fontweight='bold', y=0.985)

    plt.savefig(out_dir / f"predictions_{run_name}.png", dpi=120, bbox_inches="tight")
    plt.close()


def plot_rollout_comparison(results: dict, out_dir: Path, run_name: str):
    """Plot autoregressive rollout — True vs Rollout at the SAME simulation years."""
    s_rollout = results["s_rollout"]
    true_traj = results["true_traj"]  # aligned by year: true_traj[t] is the state at year t
    rollout_times = results.get("rollout_times_years", np.arange(len(s_rollout)))  # fallback to indices
    rollout_len = min(len(s_rollout), 6)  # Show first 6 steps
    n_fields = len(FIELD_NAMES)

    layer_idx = 2  # middle layer of 4

    # Compute global vmin/vmax per field
    field_vmin = []
    field_vmax = []
    for c in range(n_fields):
        all_true = true_traj[:rollout_len, c, layer_idx]
        all_rollout = s_rollout[:rollout_len, c, layer_idx]
        field_vmin.append(min(all_true.min(), all_rollout.min()))
        field_vmax.append(max(all_true.max(), all_rollout.max()))

    # Smaller figure
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(n_fields * 2, rollout_len, hspace=0.1, wspace=0.03,
                          left=0.05, right=0.95, top=0.94, bottom=0.03)

    for c, name in enumerate(FIELD_NAMES):
        vmin, vmax = field_vmin[c], field_vmax[c]

        for t in range(rollout_len):
            # Time label in years
            time_label = f"Year {rollout_times[t]:.0f}" if t < len(rollout_times) else f"t={t}"

            # TRUE row — true state at the SAME year as the rollout step
            ax_true = fig.add_subplot(gs[c*2, t])
            im = ax_true.imshow(true_traj[t, c, layer_idx], vmin=vmin, vmax=vmax, cmap="viridis")
            ax_true.axis("off")
            if c == 0:
                ax_true.set_title(time_label, fontsize=9, pad=3)

            # ROLLOUT row
            ax_rollout = fig.add_subplot(gs[c*2 + 1, t])
            im = ax_rollout.imshow(s_rollout[t, c, layer_idx], vmin=vmin, vmax=vmax, cmap="viridis")
            ax_rollout.axis("off")

        # Row labels on left (only first column)
        ax_true_label = fig.add_subplot(gs[c*2, 0])
        ax_true_label.axis("off")
        ax_true_label.text(-0.2, 0.5, "TRUE", transform=ax_true_label.transAxes,
                          fontsize=10, fontweight='bold', ha='center', va='center', rotation=90)

        ax_rollout_label = fig.add_subplot(gs[c*2 + 1, 0])
        ax_rollout_label.axis("off")
        ax_rollout_label.text(-0.2, 0.5, "ROLLOUT", transform=ax_rollout_label.transAxes,
                             fontsize=10, fontweight='bold', ha='center', va='center', rotation=90)

        # Field name on far left spanning both rows
        ax_field = fig.add_subplot(gs[c*2 : c*2+2, 0])
        ax_field.axis("off")
        ax_field.text(-0.35, 0.5, name, transform=ax_field.transAxes,
                     fontsize=10, fontweight='bold', ha='center', va='center', rotation=90)

        # Colorbar on right for last field
        if c == n_fields - 1:
            fig.colorbar(im, ax=[fig.add_subplot(gs[c*2, -1]), fig.add_subplot(gs[c*2+1, -1])],
                        orientation='vertical', fraction=0.025, pad=0.01, label=f"{name} value")

    fig.suptitle(f"Autoregressive Rollout (6 steps) vs CMG — {run_name} (Layer {layer_idx+1}/4)",
                 fontsize=12, fontweight='bold', y=0.985)

    plt.savefig(out_dir / f"rollout_{run_name}.png", dpi=120, bbox_inches="tight")
    plt.close()


def plot_latent_space(model: WorldModel, run_dir: Path, scaler: FieldScaler, device: torch.device, out_dir: Path):
    """Visualize latent space with PCA using all runs (batched to avoid OOM)."""
    from worldmodel.data.loader import load_from_run_dir

    S_t, A_t, _, _ = load_from_run_dir(run_dir, max_steps=24)
    S_t_n = scaler.transform(S_t).astype(np.float32)

    # Process in batches to avoid OOM
    batch_size = 256
    z_list = []
    for i in range(0, len(S_t_n), batch_size):
        batch = torch.from_numpy(S_t_n[i:i+batch_size]).to(device)
        with torch.no_grad():
            z_batch = model.encode(batch).cpu().numpy()
        z_list.append(z_batch)
    z = np.vstack(z_list)

    # Color by action (STG rate)
    actions = A_t[:, 0]  # STG rate

    # PCA via SVD
    z_centered = z - z.mean(axis=0)
    u, singular_values, _ = np.linalg.svd(z_centered, full_matrices=False)
    z_2d = u[:, :2] * singular_values[:2]
    explained_variance_ratio = singular_values**2 / np.sum(singular_values**2)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], c=actions, cmap="viridis", alpha=0.7, s=30)
    plt.colorbar(scatter, label="STG Rate (normalized)")
    plt.xlabel(f"PC1 ({explained_variance_ratio[0]:.1%} var)")
    plt.ylabel(f"PC2 ({explained_variance_ratio[1]:.1%} var)")
    plt.title("Latent Space (PCA) Colored by Injection Rate", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "latent_space_pca.png", dpi=120, bbox_inches="tight")
    plt.close()


def compute_metrics(results: dict) -> dict:
    """Per-field academic metrics over all one-step predictions.

    Returns dict: field -> {RMSE, MAE, R2, NRMSE, RelL2}
    """
    s_pred = results["s_pred"]
    s_true = results["s_true"]

    metrics = {}
    for c, name in enumerate(FIELD_NAMES):
        pred = s_pred[:, c].ravel()
        true = s_true[:, c].ravel()
        err = pred - true

        rmse = np.sqrt(np.mean(err ** 2))
        mae = np.mean(np.abs(err))

        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((true - true.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        value_range = true.max() - true.min()
        nrmse = rmse / value_range if value_range > 0 else float("nan")

        rel_l2 = np.linalg.norm(err) / np.linalg.norm(true) if np.linalg.norm(true) > 0 else float("nan")

        metrics[name] = {"RMSE": rmse, "MAE": mae, "R2": r2, "NRMSE": nrmse, "RelL2": rel_l2}

    return metrics


def evaluate_all_runs(model: WorldModel, scaler: FieldScaler, run_dir: Path,
                      device: torch.device, max_steps: int = 24):
    """One-step predictions pooled over ALL runs in a directory.

    Used for held-out evaluation (e.g., a test set the model never saw).

    Returns:
        pooled: {"s_pred", "s_true"} arrays over every transition of every run
        per_run: {run_name: {field: RMSE}} per-run one-step RMSE
    """
    from worldmodel.data.loader import norm_action, subsample

    npz_files = sorted(run_dir.glob("g*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No g*.npz files found in {run_dir}")

    all_pred, all_true = [], []
    per_run: dict[str, dict] = {}

    for npz_path in npz_files:
        data = np.load(npz_path)
        states, idx = subsample(data["states"], max_steps)
        times = data["times"][idx]
        action = norm_action(data["action"])

        S_t, S_next = states[:-1], states[1:]
        dts = (times[1:] - times[:-1]) / 365.25 / 1000.0
        A_t = np.repeat(action[None, :], len(S_t), axis=0)

        S_t_n = scaler.transform(S_t.astype(np.float32)).astype(np.float32)
        S_next_n = scaler.transform(S_next.astype(np.float32)).astype(np.float32)

        s_t = torch.from_numpy(S_t_n).to(device)
        a_t = torch.from_numpy(A_t.astype(np.float32)).to(device)
        dt = torch.from_numpy(dts.astype(np.float32)).to(device).unsqueeze(-1)
        s_true = torch.from_numpy(S_next_n).to(device)

        with torch.no_grad():
            s_pred, _, _ = model(s_t, a_t, dt)

        pred_np = scaler.inverse_transform(s_pred.cpu().numpy())
        true_np = scaler.inverse_transform(s_true.cpu().numpy())

        all_pred.append(pred_np)
        all_true.append(true_np)
        per_run[npz_path.stem] = {
            name: float(np.sqrt(np.mean((pred_np[:, c] - true_np[:, c]) ** 2)))
            for c, name in enumerate(FIELD_NAMES)
        }

    pooled = {"s_pred": np.concatenate(all_pred), "s_true": np.concatenate(all_true)}
    return pooled, per_run


def print_metrics_table(metrics: dict, title: str):
    """Print a formatted metrics table to the console."""
    print(f"\n=== {title} ===")
    print(f"  {'Field':12s} {'RMSE':>12s} {'MAE':>12s} {'NRMSE':>9s} {'R2':>9s} {'RelL2':>9s}")
    for name in FIELD_NAMES:
        m = metrics[name]
        print(f"  {name:12s} {m['RMSE']:>12.4g} {m['MAE']:>12.4g} "
              f"{m['NRMSE']:>9.4f} {m['R2']:>9.4f} {m['RelL2']:>9.4f}")


def plot_error_metrics(results: dict, out_dir: Path, run_name: str):
    """Prediction error metrics — RMSE, MAE, NRMSE, R² per field (2x2 panels)."""
    metrics = compute_metrics(results)

    panels = [
        ("RMSE",  "RMSE (physical units)",        "RMSE"),
        ("MAE",   "MAE (physical units)",         "MAE"),
        ("NRMSE", "NRMSE  (RMSE / field range)",  "NRMSE (normalized)"),
        ("R2",    "R\u00b2  (variance explained)", "R\u00b2 (higher is better)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    for ax, (key, ylabel, title) in zip(axes.ravel(), panels):
        vals = [metrics[name][key] for name in FIELD_NAMES]
        bars = ax.bar(FIELD_NAMES, vals, color="steelblue", edgecolor="black")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, pad=6)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=9)

        # Value labels on bars
        span = max(vals) - min([v for v in vals if np.isfinite(v)] or [0])
        for bar, v in zip(bars, vals):
            if not np.isfinite(v):
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02 * span,
                    f"{v:.3g}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"Prediction Error Metrics (one-step, full trajectory) — {run_name}",
                 fontsize=13, fontweight="bold", y=0.99)

    plt.savefig(out_dir / f"metrics_{run_name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_time_series(results: dict, out_dir: Path, run_name: str):
    """Plot time evolution of spatial averages for True vs Rollout with years."""
    s_rollout = results["s_rollout"]
    true_traj = results["true_traj"]  # aligned by year
    rollout_times = results.get("rollout_times_years", np.arange(len(s_rollout)))
    n_fields = len(FIELD_NAMES)
    rollout_len = min(len(s_rollout), 10)

    # Both lines sampled at the SAME years (t0 ... t_rollout_len-1)
    true_means = true_traj[:rollout_len].mean(axis=(2, 3, 4))
    rollout_means = s_rollout[:rollout_len].mean(axis=(2, 3, 4))

    fig, axes = plt.subplots(n_fields, 1, figsize=(8, 1.8 * n_fields), sharex=True,
                             constrained_layout=True)
    if n_fields == 1:
        axes = [axes]

    time_years = rollout_times[:rollout_len]

    for c, name in enumerate(FIELD_NAMES):
        ax = axes[c]
        ax.plot(time_years, true_means[:, c], 'o-', label='CMG True', color='black',
                linewidth=1.5, markersize=4)
        ax.plot(time_years, rollout_means[:, c], 's--', label='World Model Rollout',
                color='#d62728', linewidth=1.5, markersize=4)
        ax.set_ylabel(f"{name} (avg)", fontsize=9)
        ax.set_title(f"{name}: Spatial Average", fontsize=10, pad=6)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Simulation Time (years)", fontsize=10)
    fig.suptitle(f"Spatial Averages Over Time — {run_name}", fontsize=11, fontweight='bold', y=0.99)

    plt.savefig(out_dir / f"timeseries_{run_name}.png", dpi=120, bbox_inches="tight")
    plt.close()


def plot_total_mass_evolution(results: dict, out_dir: Path, run_name: str):
    """Plot total mineral mass evolution (sum over all cells) with years."""
    s_rollout = results["s_rollout"]
    true_traj = results["true_traj"]  # aligned by year
    rollout_times = results.get("rollout_times_years", np.arange(len(s_rollout)))
    rollout_len = min(len(s_rollout), 10)

    mineral_names = ["Calcite", "Kaolinite", "Anorthite"]
    mineral_indices = [2, 3, 4]

    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, constrained_layout=True)

    time_years = rollout_times[:rollout_len]

    for idx, (name, c) in enumerate(zip(mineral_names, mineral_indices)):
        ax = axes[idx]
        true_mass = true_traj[:rollout_len, c].sum(axis=(1, 2, 3))
        rollout_mass = s_rollout[:rollout_len, c].sum(axis=(1, 2, 3))

        ax.plot(time_years, true_mass, 'o-', label='CMG True', color='black',
                linewidth=1.5, markersize=4)
        ax.plot(time_years, rollout_mass, 's--', label='World Model Rollout',
                color='#d62728', linewidth=1.5, markersize=4)
        ax.set_ylabel(f"Total {name} Mass", fontsize=9)
        ax.set_title(f"{name}: Total Mineral Mass", fontsize=10, pad=6)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Simulation Time (years)", fontsize=10)
    fig.suptitle(f"Mineral Mass Evolution — {run_name}", fontsize=11, fontweight='bold', y=0.99)

    plt.savefig(out_dir / f"mass_evolution_{run_name}.png", dpi=120, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Evaluate world model and generate figures")
    ap.add_argument("--ckpt", default="runs/worldmodel/checkpoints/geochem.pt", help="Checkpoint path")
    ap.add_argument("--run-dir", default="runs/train_data_5000", help="Test data directory")
    ap.add_argument("--out-dir", default="figures/worldmodel", help="Output directory for figures")
    ap.add_argument("--run-name", default="g000", help="Specific run to visualize")
    ap.add_argument("--max-steps", type=int, default=24, help="Max timesteps to evaluate")
    ap.add_argument("--all", action="store_true",
                    help="Pooled metrics over ALL runs in --run-dir (for held-out test sets)")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model from {args.ckpt}...")
    model, scaler = load_model(Path(args.ckpt), device)
    print("Model loaded.")

    # ---- Pooled mode: held-out metrics over every run in --run-dir ----
    if args.all:
        print(f"Pooled evaluation over all runs in {args.run_dir}...")
        pooled, per_run = evaluate_all_runs(model, scaler, Path(args.run_dir), device, args.max_steps)

        print(f"\n=== Per-run one-step RMSE ({len(per_run)} runs) ===")
        print(f"  {'Run':8s} " + " ".join(f"{n:>11s}" for n in FIELD_NAMES))
        for run, rmse in per_run.items():
            print(f"  {run:8s} " + " ".join(f"{rmse[n]:>11.4g}" for n in FIELD_NAMES))

        metrics = compute_metrics(pooled)
        set_name = Path(args.run_dir).name
        print_metrics_table(metrics, f"Pooled Metrics (one-step, {set_name})")

        plot_error_metrics(pooled, out_dir, set_name)
        print(f"\nPooled metrics figure saved: metrics_{set_name}.png")
        return 0

    # ---- Single-run mode: figures + metrics for one trajectory ----
    test_npz = Path(args.run_dir) / f"{args.run_name}.npz"
    if not test_npz.exists():
        print(f"NPZ file not found: {test_npz}")
        return 1

    print(f"Evaluating on {args.run_name}...")
    results = evaluate_rollout(model, scaler, test_npz, device, args.max_steps)

    # Generate figures
    print("Generating figures...")
    plot_predictions(results, out_dir, args.run_name)
    plot_rollout_comparison(results, out_dir, args.run_name)
    plot_time_series(results, out_dir, args.run_name)
    plot_total_mass_evolution(results, out_dir, args.run_name)
    plot_error_metrics(results, out_dir, args.run_name)
    # Latent space plot is the same for all runs - generate once
    latent_path = out_dir / "latent_space_pca.png"
    if not latent_path.exists():
        plot_latent_space(model, Path(args.run_dir), scaler, device, out_dir)
    else:
        print("  Latent space plot already exists, skipping")

    # Print summary
    print_metrics_table(compute_metrics(results), "Evaluation Summary (one-step, full trajectory)")

    print(f"\nFigures saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())