# CMG-Python World Model

A PyTorch-based world model surrogate for CMG GEM reservoir simulations with geochemistry (CO₂ sequestration).

## Overview

This project builds a **learned simulator** that predicts the evolution of 3D reservoir state fields (pressure, gas saturation, cumulative mineral precipitation/dissolution) given injection actions. It replaces expensive CMG GEM runs (~70s each) with a neural network that runs in milliseconds.

**Pipeline 1** → Generate training data by running CMG GEM with varied actions (Latin hypercube sampling)
**Pipeline 2** → Train world model (Encoder → Transition → Decoder) on simulation outputs

## Key Results

| Metric | Value |
|--------|-------|
| Training runs | 64 (g000–g063) |
| Steps per run | 28 report times (24 used in evaluation) |
| Fields predicted | 5 (PRES, SG, Calcite, Kaolinite, Anorthite) |
| Grid resolution | 4×9×9 (Z,Y,X) |
| Model parameters | 1.4M |
| Validation MSE | 0.025 (normalized) |
| Held-out test R² (one-step) | 0.984 – 0.9995 |
| Held-out test NRMSE (one-step) | 0.5% – 3.6% |
| Inference speed | ~0.2 s per 3000-year rollout (~350× faster than a ~70 s CMG run) |

## Architecture

```
State (B, 5, 4, 9, 9) → Encoder (3D CNN) → Latent z (B, 64)
                                                          ↓
Action (B, 3) ───────────────────────────────────────────→ Transition (MLP) → z_next
                                                          ↓
                                                  Decoder (3D ConvTranspose)
                                                          ↓
                                              State_next (B, 5, 4, 9, 9)
```

- **Continuous-time dynamics**: `z_{t+1} = z_t + f(z_t, a_t) * dt`
- **Auto-adaptive encoder/decoder**: Works with any 3D grid size
- **Multi-objective loss**: Next-step prediction + autoencoder reconstruction

## Quick Start

### Prerequisites
- Python 3.10+
- CMG GEM 2021.10 (for data generation only)
- NVIDIA GPU recommended (CPU works)

### Installation
```bash
pip install -r requirements.txt
```

### Environment Setup (for Pipeline 1)
```bash
# Windows
set CMG_HOME=C:\Program Files\CMG
set CMG_VERSION=2021.10

# Linux/Mac
export CMG_HOME=/opt/CMG
export CMG_VERSION=2021.10
```

## Usage

### Pipeline 1: Generate Training Data
```bash
# Run 8 CMG simulations with Latin hypercube sampling
python scripts/generate_training_data.py --n 8 --seed 42 --horizon 5000

# Outputs:
#   runs/geo_5000/gXXX.dat      - Generated decks
#   runs/geo_5000/gXXX/         - CMG run directories
#   runs/geo_5000/gXXX.npz      - Extracted states/times/actions
#   runs/geo_5000/manifest.json - Run metadata
```

### Pipeline 2: Train World Model
```bash
# Train on generated data
python scripts/train_surrogate.py --run-dir runs/geo_5000 --epochs 50

# Outputs:
#   runs/worldmodel/checkpoints/geochem.pt   - Best model
#   runs/worldmodel/checkpoints/geochem.json - Model metadata
#   runs/worldmodel/geochem_scaler.json      - Normalization params
```

### Datasets

| Directory | Seed | Runs | Role |
|-----------|------|------|------|
| `runs/train_data_5000/` | (unrecorded) | 64 | Training + validation (model selection) |
| `runs/eval_5000/` | `123` | 8 | Held out — source for evaluation figures |
| `runs/test_5000/` | `999` | 10 | Held out — final test metrics |

The evaluation and test sets were generated with distinct seeds and were **never seen during training**, so all reported figures and metrics reflect generalization, not memorization.

### Evaluate & Visualize
```bash
# Per-run figures from the held-out evaluation set (seed 123)
python scripts/evaluate_model.py --ckpt runs/worldmodel/checkpoints/geochem.pt --run-dir runs/eval_5000 --run-name g000

# Outputs in figures/worldmodel/:
#   predictions_g000.png    - one-step slices at Year 1 and Year 3000, with error labels
#   rollout_g000.png        - early free rollout (6 report steps) vs CMG
#   timeseries_g000.png     - spatial averages over Years 1-3000 (one-step)
#   mass_evolution_g000.png - cumulative mineral precipitation/dissolution over years
#   metrics_g000.png        - per-run RMSE, MAE and RelL2
#   latent_space_pca.png    - latent space colored by injection rate

# Pooled metrics over the entire held-out test set (seed 999)
python scripts/evaluate_model.py --ckpt runs/worldmodel/checkpoints/geochem.pt --run-dir runs/test_5000 --all
```

### What the Metrics Mean

Two evaluations are reported, and they answer different questions:

- **One-step (teacher-forced):** the model starts from the true CMG state at every report time and predicts the next report time. This measures the learned time step, not long-horizon drift.
- **Free rollout:** only the Year 0 state comes from CMG; every later state is the model's own prediction fed back into the model. This is the realistic use case, but errors compound over 3000 years.

Pooled one-step metrics on the 10 held-out test runs (seed 999):

| Field | RMSE | MAE | NRMSE | R² |
|-------|------|-----|-------|-----|
| PRES (kPa) | 1,542 | 703 | 3.60% | 0.9863 |
| SG (fraction) | 0.00647 | 0.00101 | 0.79% | 0.9845 |
| Calcite (mol) | 1.76e5 | 6.15e4 | 0.50% | 0.9913 |
| Kaolinite (mol) | 2.58e4 | 1.71e4 | 0.55% | 0.9995 |
| Anorthite (mol) | 2.56e4 | 1.70e4 | 0.55% | 0.9995 |

Pooled R² is high partly because it includes differences between runs (different pressure levels). Per-run one-step RelL2 is a better check of within-run skill: PRES 1.4-5.7%, SG 5.4-21%, Calcite 4.5-14%, Kaolinite/Anorthite 1.4-3.2%.

Free rollout is harder. Across the same 10 runs, median NRMSE is 13.9% (PRES), 2.8% (SG), 3.3% (Calcite) and 1.7% (Kaolinite); pressure R² ranges from -19 to 0.96. The model is therefore a fast screening surrogate, not a replacement for a full CMG simulation over the whole 3000-year horizon.

Gas saturation is clipped to its physical [0, 1] range in saved output and figures; the autoregressive dynamics use the raw model state, so the validated rollout behaviour is unchanged. Minerals are cumulative **moles per cell relative to the initial inventory** (positive = precipitation, negative = dissolution), not kg/m3.

The full held-out report, including the per-run free-rollout audit and figure guide, is in [`docs/RESULTS.md`](docs/RESULTS.md).

### Predict a New Action
```bash
# Give the model an action it has never simulated
python scripts/predict_actions.py --stg 800000 --bhp 35000 --shutin 2018

# Outputs:
#   runs/predictions/<name>.npz                        - predicted 3000-year trajectory (CMG data format)
#   figures/worldmodel/prediction_fields_<name>.png    - 2D field slices at selected years
#   figures/worldmodel/prediction_timeseries_<name>.png - spatial averages, years 1-3000
#   figures/worldmodel/prediction_mass_<name>.png      - cumulative mineral change, years 1-3000

# Validate a free rollout against a held-out CMG run
python scripts/predict_actions.py --stg 1018082 --bhp 35872 --shutin 2024 \
    --compare-with runs/test_5000/g004.npz

# Extra outputs:
#   comparison_timeseries_g004.png - CMG vs predicted spatial averages
#   comparison_mass_g004.png       - CMG vs predicted cumulative mineral change
#   comparison_fields_g004.png     - CMG vs predicted 2D slices
```

Actions must stay inside the sampled envelope: STG 2.0e5-1.5e6 m3/day, BHP 15000-60000 kPa, shut-in 2010-2025. The rollout is **free** (predictions are fed back, no CMG data after year 0), so errors compound over the 3000-year horizon - the `--compare-with` option quantifies this. The one-step table above is not a free-rollout metric.

#### Batch predictions from a CSV

```bash
# Columns: name (optional), stg, bhp, shutin
python scripts/predict_actions.py --actions-csv examples/actions_example.csv

# Outputs:
#   runs/predictions/<name>.npz              - one trajectory per action
#   figures/worldmodel/batch_mass_<csv>.png  - mineral-change curves, one line per action
#   console table                            - final-year cumulative mineral change per action
```

Invalid rows are skipped with the reason printed; valid rows still run. Auto-generated names are used when the `name` column is absent.

### Run Tests
```bash
pytest tests/ -v
```

## Project Structure

```
├── config/              # Paths & environment config
├── deck/                # CMG deck builder (template-aware)
├── simulator/           # CMG GEM runner interface
├── results/             # HDF5 (.sr3) parser
├── worldmodel/          # Core ML package
│   ├── architecture/    # Encoder, Decoder, Transition, WorldModel
│   ├── data/            # Dataset, Scaler, DataLoaders
│   └── training/        # Loss, Loop, Checkpoint
├── scripts/             # Executable pipelines
│   ├── generate_training_data.py
│   ├── train_surrogate.py
│   ├── evaluate_model.py
│   ├── predict_actions.py
│   └── verify_no_leakage.py
├── tests/               # Unit & integration tests
├── runs/                # Generated data & checkpoints (gitignored)
├── figures/             # Output visualizations (gitignored)
└── models/              # Template decks & generated decks
```

## Model Details

### Input/Output
- **State**: 5 channels × 4×9×9 grid (PRES, SG, 3 cumulative mineral changes)
- **Action**: 3D vector [STG_rate, BHP, shutin_year] normalized to [-1, 1]
- **Time step**: dt in 1000-year units

### Normalization
Per-channel mean/std computed on training data, saved as JSON.

### Loss Function
```
L = L_pred + 0.5 * L_recon
L_pred = MSE(s_next_pred, s_next_true)
L_recon = MSE(dec(enc(s_t)), s_t) + MSE(dec(enc(s_next)), s_next)
```

## Reproducibility

All random seeds fixed (1234). Manifest tracks every run with:
- Action parameters (STG, BHP, shutin_year)
- Wall time, exit code, errors
- Final cumulative mineral changes

## Security Notes

- `torch.load(weights_only=True)` used for checkpoint loading
- Path traversal protection in deck writer
- Regex timeouts prevent ReDoS

## License

Academic research project — University of Mines and Technology (UMaT), Level 400.

## Citation

If you use this work, please cite:
```
@misc{cmg_world_model_2026,
  title={World Model Surrogate for CMG GEM Geochemical Simulations},
  authors={GROUP MEMBERS},
  year={2026},
  institution={UMaT}
}
```
