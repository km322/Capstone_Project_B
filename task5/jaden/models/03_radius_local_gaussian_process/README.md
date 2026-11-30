# Radius-local Gaussian process

## Idea
Fit a Gaussian-process regression model per output, using a smooth kernel over standardized varied inputs and a separate radial localization strategy (one model per radial cloud or a radius-dependent kernel). GP posterior variance supplies a native uncertainty estimate.

## Task 5 design
- Features: `RLTS_e`, `RLTS_i`, `RLNS_e`, `TAUS_i`, `XNUE`, `r_over_a`; targets: `Q_e`, `Q_i`, `Gamma_e`.
- Use a log transform for positive heat fluxes where helpful; keep `Gamma_e` signed.
- Validate both predictive RMSE and 90% interval coverage. Calibrate intervals against validation residuals, especially for radii between training clouds.
- For scalability, compare exact GP on a representative subset with sparse/inducing-point GP on the full training split.

## Why it is interesting
The posterior variance is an explicit measure of distance from observed cases, making this a strong diagnostic for the sparse radial coverage and the assignment's “where is the data too thin?” question.

## Trained result
The common experiment runner uses a scalable RBF Gaussian-process approximation: 384 Nyström kernel features with a Bayesian-ridge posterior and calibration-set scaling. On validation the RMSE was 0.2052 / 0.2747 / 0.1766 for `Q_e` / `Q_i` / `Gamma_e`; coverage was 89.6% / 89.2% / 88.8%. Per-output metrics, predictions and fitted approximation are in `results/`.
