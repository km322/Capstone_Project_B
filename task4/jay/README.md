# Tasks 5–7: DIII-D TGLF surrogate with error bars

Files
- `task5_7_surrogate.ipynb`: Parts A, B, C in one notebook
- `surrogate_lib.py`: loaders, baseline, NN-ensemble surrogate, metrics (keep it next to the notebook)
- `make_synth.py`: FAKE data in the same layout, only for checking that the notebook runs

## Before you run
1. Combine all team members' Task 4 cases into one CSV with columns
   `RLTS_1, RLTS_2, RLNS_1, TAUS_2, XNUE, RMIN_LOC, Q_LOC, Q_PRIME_LOC, Q_e, Q_i, Gamma_e`
   (the same columns your Task 1/2 table builder makes). Name it `team_database.csv`.
2. Varied test set (Part A): run your Task 4 script on `d3d_profile_test/` with a NEW seed and a NEW
   output folder, 20+ cases per radius, and build the same kind of table -> `d3d_profile_test_varied.csv`.
   Never add these to the training data.
3. Part C (Nov 23): make wider-range cases -> `db_wide.csv`; and cases with q and shear also varied
   (optional block in the template, see tools/README.txt) -> `db_wide_qs.csv`.
   The notebook skips any file that doesn't exist yet, so you can run Part A now.
4. Edit the paths cell at the top (`DATA = ...`).

## Check the answers file once
`load_profile_dir` reads every `input.tglf` under the folder and the `*answers*` file. It accepts a header
like `r/a Q_e Q_i Gamma_e`. If the file has no header it ASSUMES the column order r/a, Q_e, Q_i, Gamma_e
and prints a warning, so open `d3d_profile_test_answers.dat` and check the order.

## Method in one paragraph
Targets: log10 Q_e, log10 Q_i, Gamma_e. Split 70/15/15 (train / validation / internal test).
Baseline: degree-2 polynomial ridge, constant error bar = validation RMS residual.
Surrogate: 8 MLPs, each on a bootstrap resample; sigma^2 = ensemble variance + noise^2, scaled by one
factor per output chosen on validation so the rms z-score is 1 there. Error bars are "honest" if about 68%
of true values fall within ±1σ and 95% within ±2σ on data not used for that scaling.
