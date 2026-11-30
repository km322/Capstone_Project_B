# Gradient-boosted quantile ensemble

## Idea
Fit boosted-tree models independently for each flux, including lower, median, and upper conditional quantiles (for example, 5th/50th/95th percentiles). Trees naturally capture thresholds and interactions among the varied plasma inputs without requiring feature scaling.

## Task 5 design
- Use `RLTS_e`, `RLTS_i`, `RLNS_e`, `TAUS_i`, `XNUE`, and `r_over_a` as features; predict `Q_e`, `Q_i`, and `Gamma_e`.
- Select tree depth and learning rate on validation data; compare with the constant-mean baseline.
- Check nominal 90% interval coverage and interval width overall, at each radius, and near input-range edges. Apply conformal widening on validation residuals if needed.
- Use the same frozen model for the unseen-radius and second-discharge evaluations.

## Why it is interesting
Quantile predictions provide asymmetric, input-dependent error bars and can handle nonlinear interactions that a simple polynomial misses.

## Trained result
Run from `task5/` with `python jaden/models/run_comparison.py`. This model's validation RMSE was 0.2134 / 0.2876 / 0.2255 for `Q_e` / `Q_i` / `Gamma_e`. Its conformalized intervals covered 98.6–99.2%, so they are conservative (wider than needed for the 90% target). Per-output metrics, predictions and fitted model are in `results/`.
