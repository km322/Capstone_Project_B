# Model comparison

All models were evaluated on the same cleaned Parquet table and seed-0 split: 13,886 training cases, 1,984 calibration cases, and 3,968 held-out validation cases. The same six features, arcsinh-transformed three targets, bad-case filter, and validation metrics were used. The 90% prediction intervals were calibrated from the calibration split. Hyperparameters are fixed in `run_comparison.py`; validation was not used to select them.

Run from `task5/`:

```bash
python jaden/models/run_comparison.py
```

## Validation RMSE (arcsinh scale)

| Model | Q_e | Q_i | Gamma_e | 90% coverage, Q_e / Q_i / Gamma_e |
|---|---:|---:|---:|---|
| CVAE ensemble | **0.0598** | **0.1056** | **0.0527** | 89.6% / 91.9% / 90.3% |
| Radial mixture of experts | 0.1923 | 0.2334 | 0.1887 | 89.5% / 89.7% / 88.9% |
| Approximate local GP | 0.2052 | 0.2747 | **0.1766** | 89.6% / 89.2% / 88.8% |
| Quantile gradient boosting | 0.2134 | 0.2876 | 0.2255 | 98.6% / 98.7% / 99.2% |
| Per-radius polynomial ridge | 0.2606 | 0.3137 | 0.2387 | 90.1% / 89.2% / 89.0% |

The CVAE remains the strongest overall model and has roughly 2–4x lower RMSE than the new alternatives across these outputs. The GP has the best non-CVAE `Gamma_e` RMSE. The boosted quantile intervals are substantially over-wide after calibration. Full per-output metrics are in `all_models_validation_metrics.csv`; split details and method notes are in `comparison_info.json`. Each model directory contains its own validation metrics, predictions, and fitted artifact.

These are validation comparisons on the original discharge's database rows. Intermediate-radius and second-discharge test cases were unavailable in this folder and are not included.
