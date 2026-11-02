Task 3 notebook: task3_surrogate_uncertainty.ipynb

What it does, step by step:
1. Loads the Task 2 scan table, applies the same row filtering and seed-42 train/validation/test split, and recreates the Task 2 features.
2. Trains 10 seeded copies of the selected Task 2 MLP: (64, 64) tanh layers, alpha=0.001, scaled inputs/targets, and log1p-transformed heat fluxes.
3. Uses ensemble prediction spread as uncertainty and calibrates per-target 90% intervals from validation residuals.
4. Evaluates test-set interval coverage, error versus uncertainty, and uncertainty across input regions.
5. Reads all nine out-of-range scans from the supplied archive, predicts their fluxes, and compares errors and uncertainty against test results.
6. Samples 10,000 DIII-D input sets within the stated error bars, predicts flux distributions, and compares them with the 300 supplied TGLF runs.
7. Runs one-input-at-a-time and uniform-10%-uncertainty analyses, compares the central-input prediction with the stated DIII-D reference fluxes, and records runtime.

Task 3 archives are read directly from data/datasets/Task3_TGLF_Uncertainty/; manual extraction is not required. Generated tables, plots, and run summary are saved in task3/jaden/outputs/.
