# Held-Out Evaluation Results

This document reports the final evaluation of the trained world model. It is
written so that the numbers, figures, and limitations can be checked
independently.

Checkpoint: `runs/worldmodel/checkpoints/geochem.pt` (1.4M parameters, latent
size 64, best validation MSE 0.0252 on normalized fields).

## 1. Data Split

| Directory | Seed | Runs | Role |
|-----------|------|------|------|
| `runs/train_data_5000/` | not recorded | 64 | Training and validation |
| `runs/eval_5000/` | 123 | 8 | Held-out evaluation figures |
| `runs/test_5000/` | 999 | 10 | Final held-out metrics |

Neither held-out set was used for training, early stopping, or model selection.
`scripts/verify_no_leakage.py` checks action separation, state uniqueness,
parameter sanity, and timeline consistency.

Each run contains 28 CMG report times from Year 0 to Year 3000. Evaluation uses
24 of them (`--max-steps 24`), which omits Years 3, 30, 250, and 1500. All
x-axes are in simulation years, not timestep indices.

The state has five fields on a 4 x 9 x 9 grid (Z, Y, X):

| Index | Field | Unit | Meaning |
|-------|-------|------|---------|
| 0 | PRES | kPa | Reservoir pressure |
| 1 | SG | fraction | Gas saturation, bounded to [0, 1] |
| 2 | Calcite | mol | Cumulative change relative to initial inventory |
| 3 | Kaolinite | mol | Cumulative change relative to initial inventory |
| 4 | Anorthite | mol | Cumulative change relative to initial inventory |

For the three minerals, positive means precipitation and negative means
dissolution. They are **not** absolute masses and not kg/m3. A grid sum is a
signed mole change, so it can be negative.

## 2. Two Evaluation Modes

### Teacher-forced one-step

At every report time the model receives the true CMG state and predicts the
next report time. This measures the learned transition over one report interval.
It is the correct way to compare against the numerical simulator, but it hides
error accumulation.

### Free autoregressive rollout

Only the Year 0 state comes from CMG. Every later state is the model's own
prediction fed back into the model. This is the realistic use case, but errors
compound over 3000 years. One-step and free-rollout numbers must never be
mixed.

Gas saturation is clipped to [0, 1] in saved output, figures, and metrics
because the network output is unconstrained and otherwise produces small
negative saturations (about 30% of cells, minimum about -0.011). Clipping is
applied to the saved output only; the raw model state is fed back during a
rollout, so the validated autoregressive dynamics are unchanged. All other
fields are reported exactly as the model produced them.

## 3. Pooled One-Step Results

Pooled over all 10 held-out test runs (seed 999), 24 report times per run:

| Field | RMSE | MAE | NRMSE | R² |
|-------|------|-----|-------|-----|
| PRES (kPa) | 1,542 | 703.2 | 3.60% | 0.9863 |
| SG (fraction) | 0.006468 | 0.001014 | 0.79% | 0.9845 |
| Calcite (mol) | 1.76e5 | 6.15e4 | 0.50% | 0.9913 |
| Kaolinite (mol) | 2.58e4 | 1.71e4 | 0.55% | 0.9995 |
| Anorthite (mol) | 2.56e4 | 1.70e4 | 0.55% | 0.9995 |

NRMSE = RMSE divided by the range of the true field (max minus min). R² is the
fraction of variance explained.

Per-run one-step RMSE stays in a narrow band:

| Field | Per-run RMSE range |
|-------|--------------------|
| PRES | 454 - 3,190 kPa |
| SG | 0.0020 - 0.0147 |
| Calcite | 8.4e4 - 2.4e5 mol |
| Kaolinite | 1.9e4 - 3.8e4 mol |
| Anorthite | 1.9e4 - 3.8e4 mol |

Two cautions about interpretation:

1. Pooled R² includes differences between runs, especially different pressure
   levels. A high pooled R² therefore does not mean the model tracks every
   pressure trajectory equally well. The per-run relative L2 error printed by
   the script is a better within-run check: PRES 1.45-5.67%, SG 5.42-20.96%,
   Calcite 4.46-13.75%, Kaolinite/Anorthite 1.36-3.23%.
2. Per-run R² and NRMSE are unstable for a nearly constant field. In `g000`
   the true pressure range is only 666 kPa, and one-step R² is -97 even though
   relative L2 error is about 3%. This is why per-run figures show RMSE, MAE,
   and relative L2 rather than R² and NRMSE.

## 4. Free-Rollout Results

The same 10 test runs, rolled out freely from Year 0:

| Field | Median NRMSE | R² range | Median R² |
|-------|--------------|----------|-----------|
| PRES | 13.9% | -19.03 to 0.962 | 0.619 |
| SG | 2.76% | 0.160 to 0.959 | 0.795 |
| Calcite | 3.29% | -0.054 to 0.994 | 0.841 |
| Kaolinite | 1.70% | 0.884 to 0.999 | 0.995 |
| Anorthite | 1.70% | 0.884 to 0.999 | 0.995 |

Pressure is the weak field. In the worst run the pressure R² is -19.03 and
NRMSE is 85.5%; in the best run R² is 0.962 and NRMSE is 3.85%. The full
per-run pressure audit is in the appendix.

### Why some runs fail

The pattern follows the injection action, not random noise:

- `g001` has the lowest BHP (15,775 kPa) and therefore the largest pressure
  driving force. Its one-step pressure RMSE is only 738 kPa, among the lowest
  in the test set, yet the free rollout gives R² -19.03 and NRMSE 85.5%. Small
  one-step biases accumulate into a large pressure offset over 3000 years.
- `g003` combines the highest STG (1.42e6 m3/day) with a mid BHP (31,008 kPa)
  and gives R² -0.78 / NRMSE 26.3%.
- `g009` has the lowest STG (301,247 m3/day) and gives R² 0.095 / NRMSE 19.0%.
- `g002`, `g004`, `g005`, and `g008` are much better (R² 0.83-0.96), but they
  must not be presented alone. The `g004` comparison figures are a favorable
  example, not the expected accuracy.

Conclusion: the model is a fast screening surrogate. It is not a certified
replacement for CMG GEM over the full 3000-year horizon. Any new action should
be checked with a small number of CMG runs before its prediction is trusted.

## 5. Figures

All figures are in `figures/worldmodel/`. The commands that generate them are
in Section 6.

| Figure | What it shows |
|--------|---------------|
| `predictions_g000.png`, `predictions_g002.png`, `predictions_g005.png` | Teacher-forced one-step slices at Year 1 and Year 3000, with per-field RMSE and relative L2. |
| `rollout_g000.png`, `rollout_g002.png`, `rollout_g005.png` | Free rollout over the first six report steps (Years 0, 1, 2, 4, 5, 10) against CMG truth at the same years. |
| `timeseries_g000.png`, `timeseries_g002.png`, `timeseries_g005.png` | Spatial averages over the full horizon, one-step predictions vs CMG, log time axis in years. |
| `mass_evolution_g000.png`, `mass_evolution_g002.png`, `mass_evolution_g005.png` | Signed cumulative mineral change in moles, full horizon. Positive = precipitation, negative = dissolution. |
| `metrics_g000.png`, `metrics_g002.png`, `metrics_g005.png` | Per-run one-step RMSE, MAE, and relative L2. |
| `metrics_test_5000.png` | Pooled one-step RMSE, MAE, NRMSE, and R² over the 10 test runs. |
| `prediction_*_pred_vs_g004.png` | Free rollout for the `g004` action (no comparison truth). |
| `comparison_*_g004.png` | Free rollout vs CMG for `g004`; the most favorable test case. |
| `batch_mass_actions_example.png` | Three example actions from `examples/actions_example.csv`, cumulative mineral change only. |
| `latent_space_pca.png` | PCA of the learned latent space colored by injection rate; descriptive, not an accuracy metric. |

Reading notes:

- `predictions_*` uses a separate colour scale for each report year. A uniform
  true pressure field can therefore look noisy next to a prediction that is
  still within a few hundred kPa. Use the printed RMSE, not the colour, to
  judge that panel.
- `rollout_*` uses one shared colour scale per field across all six years, so
  early and late states are directly comparable.
- The Year 0 panel in every rollout figure is CMG truth, because it is the
  initial condition. Every later panel is model output.

## 6. Reproduce

```bash
# 1. Unit tests (7 tests)
python -m pytest tests/ -q

# 2. Per-run figures (seed 123)
python scripts/evaluate_model.py --run-dir runs/eval_5000 --run-name g000
python scripts/evaluate_model.py --run-dir runs/eval_5000 --run-name g002
python scripts/evaluate_model.py --run-dir runs/eval_5000 --run-name g005

# 3. Pooled held-out metrics (seed 999)
python scripts/evaluate_model.py --run-dir runs/test_5000 --all

# 4. Free rollout against a known test run (g004)
python scripts/predict_actions.py --stg 1018082 --bhp 35872 --shutin 2024 \
    --compare-with runs/test_5000/g004.npz

# 5. Batch predictions from CSV
python scripts/predict_actions.py --actions-csv examples/actions_example.csv
```

On CPU, each per-run evaluation takes a few seconds and a 3000-year free
rollout takes about 0.2 s. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
and `MKL_NUM_THREADS=1` on shared machines to avoid thread oversubscription.

## 7. Limitations

1. **One-step is not long-horizon accuracy.** The headline pooled table is
   teacher-forced. Free rollout degrades sharply, especially for pressure.
2. **Small test set.** Ten held-out runs from one geology, one well layout, and
   one action envelope. Results may not transfer to other reservoirs.
3. **Action envelope.** STG 2.0e5-1.5e6 m3/day, BHP 15,000-60,000 kPa,
   shut-in 2010-2025. Predictions outside this range are extrapolation.
4. **No physical constraints in the network.** Gas saturation is clipped to
   [0, 1] as a post-processing step. Pressure positivity and mineral
   conservation are not enforced by the architecture.
5. **Minerals are signed cumulative moles per cell**, relative to the initial
   inventory. They are not mass, concentration, or volume.
6. **Coarse grid.** 4 x 9 x 9 cells. The model cannot resolve sub-cell
   heterogeneity.
7. **Free rollout is not mass-conservative** and can drift in ways the training
   loss does not penalize.

## Appendix: Per-Run Free-Rollout Pressure Audit

| Run | STG (m3/day) | BHP (kPa) | Shut-in | PRES R² | PRES NRMSE |
|-----|--------------|-----------|---------|---------|------------|
| g000 | 478,432 | 58,045 | 2011 | 0.270 | 21.5% |
| g001 | 614,801 | 15,775 | 2021 | -19.030 | 85.5% |
| g002 | 1,297,697 | 48,448 | 2013 | 0.962 | 3.9% |
| g003 | 1,418,029 | 31,008 | 2014 | -0.780 | 26.3% |
| g004 | 1,018,082 | 35,872 | 2024 | 0.830 | 8.1% |
| g005 | 1,130,628 | 37,686 | 2020 | 0.871 | 7.1% |
| g006 | 427,544 | 54,022 | 2015 | 0.514 | 17.6% |
| g007 | 887,545 | 26,751 | 2017 | 0.723 | 10.3% |
| g008 | 786,681 | 45,279 | 2018 | 0.948 | 4.6% |
| g009 | 301,247 | 20,270 | 2022 | 0.095 | 19.0% |

Shut-in years are taken from `runs/test_5000/manifest.json`.
