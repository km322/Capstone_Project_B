# Conditional VAE ensemble surrogate

## Idea
Train several conditional variational autoencoders on the six Task 5 features and the three requested fluxes. Decode the conditional latent distribution to capture nonlinear, potentially multimodal flux responses; use disagreement across independently seeded models as an epistemic uncertainty signal.

## Task 5 design
- Inputs: `RLTS_e`, `RLTS_i`, `RLNS_e`, `TAUS_i`, `XNUE`, and `r_over_a` (the varied inputs correspond to the assignment's `RLTS_1`, `RLTS_2`, `RLNS_1`, `TAUS_2`, and radius).
- Outputs: `Q_e`, `Q_i`, and `Gamma_e`; exclude invalid cases such as negative heat fluxes.
- Split into train/validation sets, calibrate a 90% prediction interval using held-out residuals, and report empirical coverage overall and by radius.
- Evaluate unseen intermediate-radius test cases and the second discharge without training on test cases.

## Why it is interesting
It directly tests whether a conditional generative model captures the broad, skewed flux distributions in each radial cloud, while the ensemble can expose uncertain regions between radial clouds.

## Reproducing this model
`run_experiment.py` runs Ketan's CVAE architecture, ensemble training and calibration code from `task5/ketan/surrogate.py` on Jaden's Parquet data, without changing Ketan's source. It follows the same train/calibration/validation split, drops cases with negative heat fluxes, and compares against the linear, polynomial-ridge and per-radius polynomial-ridge baselines.

```bash
python jaden/models/01_cvae_ensemble/run_experiment.py
```

Results are written to `results/`: `validation_metrics.csv`, `validation_predictions.csv`, `ensemble.pt`, and `run_info.json`. Use `--max-epochs`, `--patience`, `--members`, or `--seed` to change the training run. The current run used Ketan's defaults (10 members; width 128, depth 3, latent size 8; seed 0).

## Initial validation result
Using the shared 70/10/20 split, 162 negative-heat-flux cases were removed; 13,886 rows trained the model, 1,984 calibrated its interval widths, and 3,968 formed the held-out validation set. The CVAE achieved arcsinh RMSEs of **0.0598 / 0.1056 / 0.0527** and 90% coverages of **89.6% / 91.9% / 90.3%** for `Q_e` / `Q_i` / `Gamma_e`. For comparison, the per-radius polynomial ridge RMSEs were 0.2606 / 0.3137 / 0.2387. This is validation-only; the varied intermediate-radius TGLF cases and other discharge datasets are not present in this folder to evaluate here.
