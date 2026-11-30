# Radial mixture-of-experts surrogate

## Idea
Use a gating model based on radius to blend several local experts, with each expert specializing in a radial region and learning nonlinear dependence on the five varied inputs. Train the gate and experts jointly or fit soft radial memberships followed by expert regressors.

## Task 5 design
- Features: `RLTS_e`, `RLTS_i`, `RLNS_e`, `TAUS_i`, `XNUE`, `r_over_a`; outputs: `Q_e`, `Q_i`, and `Gamma_e`.
- Compare a smooth learned gate with fixed core/mid-radius/edge experts. Use ensemble or between-expert disagreement plus validation conformal calibration for error bars.
- Report errors and coverage by radius, particularly at the core/edge and at radii absent from training.
- Reuse the model for the second discharge, then identify whether out-of-range varied inputs or discharge-level profile changes drive failures.

## Why it is interesting
It separates different radial transport regimes instead of forcing one global function to explain all radii, while retaining smooth blending between neighboring regimes.

## Trained result
Run with `python jaden/models/run_comparison.py` from `task5/`. The implementation blends three radius-local boosted-tree experts with smooth Gaussian gates. Validation RMSE was 0.1923 / 0.2334 / 0.1887 for `Q_e` / `Q_i` / `Gamma_e`; 90% coverage was 89.5% / 89.7% / 88.9%. Per-output metrics, predictions and fitted experts are in `results/`.
