# CMG-Python World Model

A PyTorch-based world model surrogate for CMG GEM reservoir simulations with geochemistry (CO₂ sequestration).

## Overview

This project builds a **learned simulator** that predicts the evolution of 3D reservoir state fields (pressure, gas saturation, mineral concentrations) given injection actions. It replaces expensive CMG GEM runs (~70s each) with a neural network that runs in milliseconds.

**Pipeline 1** → Generate training data by running CMG GEM with varied actions (Latin hypercube sampling)
**Pipeline 2** → Train world model (Encoder → Transition → Decoder) on simulation outputs

## Key Results

| Metric | Value |
|--------|-------|
| Training runs | 64 (g000–g063) |
| Steps per run | 28 timesteps (subsampled) |
| Fields predicted | 5 (PRES, SG, Calcite, Kaolinite, Anorthite) |
| Grid resolution | 4×9×9 (Z,Y,X) |
| Model parameters | 1.4M |
| Validation MSE | 0.025 (normalized) |
| Inference speed | ~1000× faster than CMG |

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
#   predictions_g000.png   - One-step predictions vs ground truth (with error maps)
#   rollout_g000.png       - 6-step autoregressive rollout vs true
#   timeseries_g000.png    - Spatial averages over simulation years
#   mass_evolution_g000.png - Total mineral mass (CO2 trapping) over years
#   metrics_g000.png       - RMSE, MAE, NRMSE, R² per field
#   latent_space_pca.png   - Latent space colored by injection rate

# Pooled metrics over the entire held-out test set (seed 999)
python scripts/evaluate_model.py --ckpt runs/worldmodel/checkpoints/geochem.pt --run-dir runs/test_5000 --all
```

### Predict a New Action
```bash
# Give the model an action it has never simulated
python scripts/predict_actions.py --stg 800000 --bhp 35000 --shutin 2018

# Outputs:
#   runs/predictions/<name>.npz                        - predicted 3000-year trajectory (CMG data format)
#   figures/worldmodel/prediction_fields_<name>.png    - 2D field slices at selected years
#   figures/worldmodel/prediction_timeseries_<name>.png - spatial averages, years 1-3000
#   figures/worldmodel/prediction_mass_<name>.png      - total mineral mass, years 1-3000

# Validate a free rollout against a held-out CMG run
python scripts/predict_actions.py --stg 1018082 --bhp 35872 --shutin 2024 \
    --compare-with runs/test_5000/g004.npz

# Extra outputs:
#   comparison_timeseries_g004.png - CMG vs predicted spatial averages
#   comparison_mass_g004.png       - CMG vs predicted mineral mass
#   comparison_fields_g004.png     - CMG vs predicted 2D slices
```

Actions must stay inside the sampled envelope: STG 2.0e5-1.5e6 m3/day, BHP 15000-60000 kPa, shut-in 2010-2025. The rollout is **free** (predictions are fed back, no CMG data after year 0), so errors compound over the 3000-year horizon - the `--compare-with` option quantifies this. The one-step metrics above are not free-rollout metrics.

#### Batch predictions from a CSV

```bash
# Columns: name (optional), stg, bhp, shutin
python scripts/predict_actions.py --actions-csv examples/actions_example.csv

# Outputs:
#   runs/predictions/<name>.npz              - one trajectory per action
#   figures/worldmodel/batch_mass_<csv>.png  - mineral mass curves, one line per action
#   console table                            - final-year mineral mass per action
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
- **State**: 5 channels × 4×9×9 grid (PRES, SG, 3 minerals)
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
- Final mineral masses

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
