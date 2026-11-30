# Per-radius polynomial ridge baseline

## Idea
Train a separate regularized polynomial regression for each output at each sampled radius. Include pairwise and selected higher-order feature interactions, with ridge regularization selected by validation. For intermediate radii, interpolate neighboring radial models.

## Task 5 design
- Use the five varied inputs (`RLTS_e`, `RLTS_i`, `RLNS_e`, `TAUS_i`, `XNUE`) within each radius; use `r_over_a` to select/interpolate the radial model.
- Predict `Q_e`, `Q_i`, and `Gamma_e`; filter invalid negative heat-flux rows.
- Estimate error bars from held-out residual quantiles by radius and output, and check calibration on validation data.
- Track train/validation/test error across growing training subsets as a compact learning-curve baseline.

## Why it is interesting
It is interpretable, inexpensive, and emphasizes how much performance comes from fitting the radial clouds separately versus learning a globally smooth surrogate.

## Trained result
Run with `python jaden/models/run_comparison.py` from `task5/`. It uses Ketan's per-radius polynomial ridge implementation on the common seed-0 split. Validation RMSE was 0.2606 / 0.3137 / 0.2387 for `Q_e` / `Q_i` / `Gamma_e`, with coverage close to 90% per output. This reproduces the existing `poly_ridge_per_radius` baseline; both result labels are retained in the combined comparison for clarity.
