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
# CMG GEM writes minerals as cumulative moles per cell relative to the initial
# mineral inventory: positive = precipitation, negative = dissolution.
FIELD_UNITS = ["kPa", "fraction", "mol", "mol", "mol"]
LAYER_IDX = 2  # middle layer of the 4-layer grid, used for 2D slices


def clip_physical(states: np.ndarray) -> np.ndarray:
    """Apply the known physical bound on gas saturation.

    The network output is unconstrained, so it can produce small negative
    saturations (typically |SG| < 0.01). Gas saturation is bounded to [0, 1]
    by definition; clipping removes a non-physical artefact. All other fields
    are left exactly as the model produced them (minerals are signed changes
    and pressure is strictly positive).
    """
    clipped = np.array(states, copy=True)
    clipped[..., 1, :, :, :] = np.clip(clipped[..., 1, :, :, :], 0.0, 1.0)
    return clipped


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

        # Autoregressive rollout. Gas saturation is clipped in the saved output
        # only; the model's raw state is fed back so the dynamics are unchanged.
        rollout_steps = min(10, len(s_t))
        rollout_states = [states[0].astype(np.float32)]
        s_roll = s_t[0:1]
        for i in range(rollout_steps):
            s_next, _, _ = model(s_roll, a_t[i:i+1], dt[i:i+1])
            phys = scaler.inverse_transform(s_next.cpu().numpy())[0]
            rollout_states.append(
                clip_physical(phys).astype(np.float32)
            )
            s_roll = s_next

    # Denormalize for interpretation
    s_pred_np = clip_physical(scaler.inverse_transform(s_pred.cpu().numpy()))
    s_true_np = scaler.inverse_transform(s_true.cpu().numpy())
    s_rollout_np = np.stack(rollout_states)
    true_traj = states.astype(np.float32)  # raw CMG states (already physical units)
    # Truth at the same subsampled report times as the rollout. Using the raw
    # array directly would misalign the panels whenever subsample() skips a
    # report time (e.g. Year 3, 30, 250, 1500).
    s_rollout_true = np.concatenate(
        [states[0:1].astype(np.float32), s_true_np[:rollout_steps]], axis=0
    )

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
        "s_rollout_true": s_rollout_true,   # truth aligned with s_rollout
        "true_traj": true_traj,             # true states at years all_times_years[i]
        "all_times_years": times / 365.25,  # year of every state in true_traj
        "rmse_per_field": rmse_per_field,
        "pred_times_years": pred_times_years,  # Years for each prediction timestep
        "rollout_times_years": np.concatenate([[times[0] / 365.25], pred_times_years[:rollout_steps]]),  # Includes initial state
    }


def plot_predictions(results: dict, out_dir: Path, run_name: str):
    """Teacher-forced one-step predictions vs CMG at the first and final years."""
    s_pred = results["s_pred"]
    s_true = results["s_true"]
    pred_times = results.get("pred_times_years", np.arange(len(s_true)))
    years = [pred_times[0], pred_times[-1]]
    idx = [int(np.argmin(np.abs(pred_times - y))) for y in years]
    n_fields = len(FIELD_NAMES)
    metrics = compute_metrics(results)

    fig = plt.figure(figsize=(13, 10), constrained_layout=True)
    gs = fig.add_gridspec(n_fields, 6, width_ratios=[1, 1, 0.045, 1, 1, 0.045])

    for c, name in enumerate(FIELD_NAMES):
        for pair, t in enumerate(idx):
            col = pair * 3
            # Scale each row to the slice actually shown, so colours are readable.
            true_slice = s_true[t, c, LAYER_IDX]
            pred_slice = s_pred[t, c, LAYER_IDX]
            vmin = float(min(true_slice.min(), pred_slice.min()))
            vmax = float(max(true_slice.max(), pred_slice.max()))
            if vmax <= vmin:
                vmax = vmin + 1e-12

            ax_true = fig.add_subplot(gs[c, col])
            ax_true.imshow(true_slice, vmin=vmin, vmax=vmax, cmap="viridis")
            ax_true.set_xticks([])
            ax_true.set_yticks([])
            if c == 0:
                ax_true.set_title(f"CMG — Year {pred_times[t]:.0f}",
                                  fontsize=10, pad=6)
            if pair == 0:
                m = metrics[name]
                row_label = (f"{name}\nRMSE {_format_value(m['RMSE'])} "
                             f"{FIELD_UNITS[c]}\nRelL2 {100 * m['RelL2']:.1f}%")
                ax_true.set_ylabel(row_label, fontsize=8, fontweight="bold",
                                   labelpad=14, rotation=0, ha="right",
                                   va="center")

            ax_pred = fig.add_subplot(gs[c, col + 1])
            im = ax_pred.imshow(pred_slice, vmin=vmin, vmax=vmax,
                                cmap="viridis")
            ax_pred.set_xticks([])
            ax_pred.set_yticks([])
            if c == 0:
                ax_pred.set_title(f"Model — Year {pred_times[t]:.0f}",
                                  fontsize=10, pad=6)

            cax = fig.add_subplot(gs[c, col + 2])
            cb = fig.colorbar(im, cax=cax)
            cb.set_label(FIELD_UNITS[c], fontsize=7)
            cb.ax.tick_params(labelsize=7)

    fig.suptitle(f"One-Step Predictions vs CMG — {run_name} "
                 f"(Layer {LAYER_IDX + 1}/4)", fontsize=13, fontweight="bold")
    fig.text(0.5, -0.01,
             "Each prediction starts from the CMG state at the previous report "
             "time (teacher forcing), so this figure does not show long-horizon "
             "drift. Each year uses its own colour scale. Gas saturation is "
             "clipped to [0, 1].",
             ha="center", fontsize=8, style="italic")
    plt.savefig(out_dir / f"predictions_{run_name}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_rollout_comparison(results: dict, out_dir: Path, run_name: str):
    """Autoregressive rollout vs CMG at the same simulation years."""
    s_rollout = results["s_rollout"]
    true_roll = results.get("s_rollout_true", results["true_traj"])
    rollout_times = results.get("rollout_times_years", np.arange(len(s_rollout)))
    rollout_len = min(len(s_rollout), 6)
    n_fields = len(FIELD_NAMES)

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(
        n_fields * 2, rollout_len + 2,
        width_ratios=[0.04] + [1] * rollout_len + [0.035],
    )

    for c, name in enumerate(FIELD_NAMES):
        vmin = float(min(true_roll[:rollout_len, c].min(),
                         s_rollout[:rollout_len, c].min()))
        vmax = float(max(true_roll[:rollout_len, c].max(),
                         s_rollout[:rollout_len, c].max()))
        if vmax <= vmin:
            vmax = vmin + 1e-12

        ax_field = fig.add_subplot(gs[c * 2:c * 2 + 2, 0])
        ax_field.axis("off")
        ax_field.text(0.5, 0.5, name, transform=ax_field.transAxes,
                      rotation=90, ha="center", va="center",
                      fontsize=10, fontweight="bold")

        for t in range(rollout_len):
            ax_true = fig.add_subplot(gs[c * 2, t + 1])
            ax_true.imshow(true_roll[t, c, LAYER_IDX], vmin=vmin, vmax=vmax,
                           cmap="viridis")
            ax_true.set_xticks([])
            ax_true.set_yticks([])
            if c == 0:
                ax_true.set_title(f"Year {rollout_times[t]:.0f}",
                                  fontsize=9, pad=4)
            if t == 0:
                ax_true.set_ylabel("TRUE", fontsize=9, fontweight="bold")

            ax_roll = fig.add_subplot(gs[c * 2 + 1, t + 1])
            im = ax_roll.imshow(s_rollout[t, c, LAYER_IDX], vmin=vmin, vmax=vmax,
                                cmap="viridis")
            ax_roll.set_xticks([])
            ax_roll.set_yticks([])
            if t == 0:
                ax_roll.set_ylabel("ROLLOUT", fontsize=9, fontweight="bold")

        cax = fig.add_subplot(gs[c * 2:c * 2 + 2, rollout_len + 1])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(FIELD_UNITS[c], fontsize=7)
        cb.ax.tick_params(labelsize=7)

    fig.suptitle(f"Free Autoregressive Rollout (6 report steps) vs CMG — "
                 f"{run_name} (Layer {LAYER_IDX + 1}/4)",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, -0.01,
             "Only the Year 0 state comes from CMG; every later state is the "
             "model's own prediction fed back into the model. Gas saturation is "
             "clipped to [0, 1].",
             ha="center", fontsize=8, style="italic")
    plt.savefig(out_dir / f"rollout_{run_name}.png", dpi=130, bbox_inches="tight")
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

        pred_np = clip_physical(scaler.inverse_transform(s_pred.cpu().numpy()))
        true_np = scaler.inverse_transform(s_true.cpu().numpy())

        all_pred.append(pred_np)
        all_true.append(true_np)
        per_run[npz_path.stem] = {
            name: float(np.sqrt(np.mean((pred_np[:, c] - true_np[:, c]) ** 2)))
            for c, name in enumerate(FIELD_NAMES)
        }

    pooled = {"s_pred": np.concatenate(all_pred), "s_true": np.concatenate(all_true)}
    return pooled, per_run


def print_metrics_table(metrics: dict, title: str,
                        include_ratios: bool = True):
    """Print a formatted metrics table to the console.

    Set include_ratios=False for a single run: R² and NRMSE are ill-conditioned
    when a field (typically pressure) is nearly constant within that run.
    """
    print(f"\n=== {title} ===")
    if include_ratios:
        print(f"  {'Field':12s} {'Unit':9s} {'RMSE':>12s} {'MAE':>12s} "
              f"{'NRMSE':>9s} {'R2':>9s} {'RelL2':>9s}")
        for name, unit in zip(FIELD_NAMES, FIELD_UNITS):
            m = metrics[name]
            print(f"  {name:12s} {unit:9s} {m['RMSE']:>12.4g} "
                  f"{m['MAE']:>12.4g} {m['NRMSE']:>9.4f} "
                  f"{m['R2']:>9.4f} {m['RelL2']:>9.4f}")
    else:
        print(f"  {'Field':12s} {'Unit':9s} {'RMSE':>12s} {'MAE':>12s} "
              f"{'RelL2':>9s}")
        for name, unit in zip(FIELD_NAMES, FIELD_UNITS):
            m = metrics[name]
            print(f"  {name:12s} {unit:9s} {m['RMSE']:>12.4g} "
                  f"{m['MAE']:>12.4g} {m['RelL2']:>9.4f}")


def _format_value(value: float) -> str:
    """Compact number formatting for figure annotations."""
    if not np.isfinite(value):
        return "n/a"
    magnitude = abs(value)
    if magnitude >= 100000:
        return f"{value:.2e}"
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 10:
        return f"{value:.3g}"
    if magnitude >= 0.1:
        return f"{value:.3f}"
    return f"{value:.2e}"


def plot_error_metrics(results: dict, out_dir: Path, tag: str,
                       pooled: bool = False, title: str | None = None):
    """Error metrics per field.

    Single-run mode shows RMSE, MAE and RelL2. R² and NRMSE are shown only for
    pooled evaluation: within one run a nearly constant field (e.g. pressure)
    has tiny variance, which makes those two ratios unstable and misleading.

    RMSE and MAE panels use a log scale because the five fields have different
    units and span several orders of magnitude.
    """
    metrics = compute_metrics(results)

    if pooled:
        panels = [
            ("RMSE", "RMSE (log scale, field units)", "RMSE", "log"),
            ("MAE", "MAE (log scale, field units)", "MAE", "log"),
            ("NRMSE", "NRMSE (% of field range)", "NRMSE (lower is better)",
             "linear"),
            ("R2", "R\u00b2 (variance explained)", "R\u00b2 (higher is better)",
             "linear"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        ax_list = axes.ravel()
    else:
        panels = [
            ("RMSE", "RMSE (log scale, field units)", "RMSE", "log"),
            ("MAE", "MAE (log scale, field units)", "MAE", "log"),
            ("RelL2", "Relative L2 error (%)", "RelL2", "linear"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8),
                                 constrained_layout=True)
        ax_list = axes

    x = np.arange(len(FIELD_NAMES))
    tick_labels = [f"{name}\n({unit})"
                   for name, unit in zip(FIELD_NAMES, FIELD_UNITS)]

    for ax, (key, ylabel, panel_title, scale) in zip(ax_list, panels):
        vals = np.array([float(metrics[name][key]) for name in FIELD_NAMES])
        if key in ("RelL2", "NRMSE"):
            vals = 100.0 * vals

        ax.set_title(panel_title, fontsize=11, pad=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(x, tick_labels, fontsize=8)
        ax.grid(True, axis="y", alpha=0.3, which="both")

        if scale == "log":
            positive = vals[np.isfinite(vals) & (vals > 0)]
            floor = float(positive.min()) / 20.0 if positive.size else 1e-9
            ax.vlines(x, floor, vals, color="steelblue", linewidth=1.2)
            ax.plot(x, vals, "o", color="steelblue", markersize=8, zorder=3)
            ax.set_yscale("log")
            top = float(np.nanmax(vals))
            ax.set_ylim(floor, top * 30.0)
            for xi, value in zip(x, vals):
                if np.isfinite(value):
                    ax.annotate(_format_value(value), (xi, value),
                                xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=8)
        else:
            bars = ax.bar(x, vals, color="steelblue", edgecolor="black",
                          linewidth=0.6)
            ax.axhline(0, color="black", linewidth=0.8)
            finite = vals[np.isfinite(vals)]
            if finite.size:
                top = float(finite.max())
                bottom = float(min(0.0, finite.min()))
                ax.set_ylim(bottom - 0.08 * (top - bottom),
                            top + 0.18 * (top - bottom))
            for bar, value in zip(bars, vals):
                if not np.isfinite(value):
                    continue
                if key == "R2":
                    label = f"{value:.4f}"
                elif key in ("RelL2", "NRMSE"):
                    label = f"{value:.2f}%"
                else:
                    label = _format_value(value)
                ax.annotate(label,
                            xy=(bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)

    fig.suptitle(title or f"One-Step Error Metrics — {tag}",
                 fontsize=13, fontweight="bold")

    note = ("Pooled over every held-out run in the test set (seed 999), "
            "24 report times per run. R\u00b2 includes between-run variation."
            if pooled else
            "Teacher-forced one-step predictions. R\u00b2 and NRMSE are not "
            "shown per run because a nearly constant field makes them unstable; "
            "see the pooled test-set figure.")
    fig.text(0.5, -0.03, note, ha="center", fontsize=8, style="italic")

    plt.savefig(out_dir / f"metrics_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_time_series(results: dict, out_dir: Path, run_name: str):
    """Spatial averages: CMG vs one-step predictions across the full horizon."""
    s_pred = results["s_pred"]
    s_true = results["s_true"]
    pred_times = results["pred_times_years"]
    mask = pred_times > 0
    years = pred_times[mask]
    n_fields = len(FIELD_NAMES)

    true_means = s_true.mean(axis=(2, 3, 4))[mask]
    pred_means = s_pred.mean(axis=(2, 3, 4))[mask]

    fig, axes = plt.subplots(n_fields, 1, figsize=(9, 9.5), sharex=True,
                             constrained_layout=True)
    if n_fields == 1:
        axes = [axes]

    for c, name in enumerate(FIELD_NAMES):
        ax = axes[c]
        ax.plot(years, true_means[:, c], 'o-', label='CMG (true)',
                color='black', linewidth=1.5, markersize=4)
        ax.plot(years, pred_means[:, c], 's--',
                label='World Model (one-step)', color='#d62728',
                linewidth=1.5, markersize=4)
        ax.set_ylabel(f"{name} mean ({FIELD_UNITS[c]})", fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        ax.tick_params(labelsize=8)
        ax.set_xlim(years[0] * 0.8, years[-1] * 1.2)

    axes[-1].set_xlabel("Simulation Time (years, log scale)", fontsize=10)
    axes[-1].set_xscale('log')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               frameon=False, fontsize=9)
    fig.suptitle(f"Spatial Averages — Full Simulation Horizon — {run_name}",
                 fontsize=11, fontweight='bold')

    plt.savefig(out_dir / f"timeseries_{run_name}.png", dpi=130,
                bbox_inches="tight")
    plt.close()


def plot_total_mass_evolution(results: dict, out_dir: Path, run_name: str):
    """Cumulative mineral precipitation/dissolution: CMG vs one-step predictions.

    CMG writes minerals as cumulative moles per cell relative to the initial
    inventory. The grid sum is therefore a signed change, not an absolute mass:
    positive = precipitation, negative = dissolution.
    """
    s_pred = results["s_pred"]
    s_true = results["s_true"]
    pred_times = results["pred_times_years"]
    mask = pred_times > 0
    years = pred_times[mask]

    mineral_names = ["Calcite", "Kaolinite", "Anorthite"]
    mineral_indices = [2, 3, 4]

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True,
                             constrained_layout=True)

    for idx, (name, c) in enumerate(zip(mineral_names, mineral_indices)):
        ax = axes[idx]
        true_change = s_true[:, c].sum(axis=(1, 2, 3))[mask]
        pred_change = s_pred[:, c].sum(axis=(1, 2, 3))[mask]

        ax.plot(years, true_change, 'o-', label='CMG (true)', color='black',
                linewidth=1.5, markersize=4)
        ax.plot(years, pred_change, 's--',
                label='World Model (one-step)', color='#d62728',
                linewidth=1.5, markersize=4)
        ax.axhline(0.0, color="grey", linewidth=0.8)
        ax.set_ylabel(f"{name} change (mol)", fontsize=9)
        ax.set_title(f"{name}: precipitation (+) / dissolution (-)",
                     fontsize=10, pad=6)
        ax.grid(True, alpha=0.3, which='both')
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    axes[-1].set_xlabel("Simulation Time (years, log scale)", fontsize=10)
    axes[-1].set_xscale('log')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               frameon=False, fontsize=9)
    fig.suptitle(f"Cumulative Mineral Precipitation/Dissolution — "
                 f"Full Horizon — {run_name}",
                 fontsize=11, fontweight='bold')

    plt.savefig(out_dir / f"mass_evolution_{run_name}.png", dpi=130,
                bbox_inches="tight")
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

        plot_error_metrics(
            pooled, out_dir, set_name, pooled=True,
            title=f"Pooled One-Step Error Metrics — {len(per_run)} held-out runs",
        )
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
    print_metrics_table(
        compute_metrics(results),
        "Evaluation Summary (teacher-forced one-step)",
        include_ratios=False,
    )
    print("  R2 and NRMSE are omitted for a single run: pressure is nearly "
          "constant there,\n  so those ratios are unstable. Use the pooled "
          "test-set table for R2/NRMSE.")

    print(f"\nFigures saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())