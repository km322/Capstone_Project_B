# Capstone Project B: Learning the Saturation Rule

DSC 180A capstone, project 1B.

## What the project is about

Tokamak plasmas lose heat and particles through turbulence. The most accurate way to predict that transport is a gyrokinetic simulation (CGYRO), which is expensive. TGLF is a fast quasilinear model: it solves for the linear unstable modes and then applies a *saturation rule*, a fitted formula that turns linear growth rates into predicted fluxes. The coefficients in that rule were fitted to a database of nonlinear CGYRO simulations.

Our goal is to improve TGLF's saturation rule using CGYRO data:

1. Build a clean dataset of CGYRO fluxes and matching TGLF outputs.
2. Reproduce the existing "SAT" fit with a simple regression.
3. Try neural-network approaches to fit the saturation coefficients.

In Quarter 1 we built the groundwork: tables of TGLF inputs and fluxes (Task 1), neural-network surrogates that reproduce TGLF's fluxes on a 5000-case scan (Task 2), and calibrated error bars for those surrogates (Task 3). The Quarter 1 report is in `report/`.

## Data

We use the SAT3 starter database: 43 tokamak plasma cases, each with linear and nonlinear CGYRO simulations plus a matching TGLF run using saturation rule SAT2. It is built on the open SAT3 CGYRO dataset by Dudding et al. (Zenodo record 14505760), with the TGLF runs added by our mentors Jeff Candy and Emily Belli (General Atomics). SAT2 is the older rule; SAT3 is the newer rule that this CGYRO data was originally built to calibrate.

All four archives used below (`SAT3_dataset.tar.gz`, `scan_db.tar`, `scan_db_outside.tar.gz`, `data_d3d.tar.gz`) were provided by our mentors Jeff Candy and Emily Belli (General Atomics) and are shared through the course Google Drive for DSC 180A section D10; if you do not have access, ask the mentors for it. The raw CGYRO part of SAT3 is also public on Zenodo (see References).

Download `SAT3_dataset.tar.gz` (about 170 MB, about 400 MB unpacked). Then, from the repo root:

```bash
mkdir -p data
mv ~/Downloads/SAT3_dataset.tar.gz data/
cd data
tar -xzf SAT3_dataset.tar.gz
```

This gives:

```
data/SAT3_dataset/
├── data/<case>/          43 case folders, e.g. a_D, a_H, b_T, g_D
│   ├── linear/0 .. 38/   linear CGYRO runs, one per wavenumber
│   ├── nonlinear/        nonlinear CGYRO run (the "truth")
│   └── tglf_sat2/        TGLF run for the same plasma (used in Task 1)
├── info/                 dataset notes and the SAT3 paper
└── tools/                scripts used to build the database (not needed)
```

Case names are `<letter>_<isotope>`. The letter is one point in a parameter scan around a reference case; the isotope is the main ion species: H, D, or T.

Task 2 also uses `scan_db.tar` (about 460 MB, about 700 MB unpacked): 5000 TGLF runs that start from the same reference case but change every input at random. Unpack it into `data/`:

```bash
cd data
tar -xf scan_db.tar
```

This gives `data/scan_db/data/r0001 .. r5000/tglf_sat2/` (same two files as SAT3) and `data/scan_db/samples.csv` (the random values drawn for each case).

Task 3 also uses `scan_db_outside.tar.gz` and `data_d3d.tar.gz`. Unpack both into `data/`:

```bash
cd data
tar -xzf scan_db_outside.tar.gz
tar -xzf data_d3d.tar.gz
```

This gives `data/scan_db_outside/ood_<input>/data/r01 .. r30/tglf_sat2/` (9 sets of 30 cases, each with one input outside the scan_db range), `data/data_d3d/d3d_db/tglf_sat2/` (a DIII-D reference case) and `data/data_d3d/d3d_uq/` (300 TGLF runs within that case's input error bars, plus `samples.csv`).

`data/` is listed in `.gitignore`, so the dataset is never committed. Do not edit the raw files; work on copies.

## Repository layout

Work is grouped by task, then by person.

```
README.md
requirements.txt
data/                                    raw data (gitignored)
report/                                  Quarter 1 report (LaTeX, course template): report.tex, reference.bib, figure/, style/
task1/                                   Task 1: build and explore the SAT3 table
  ketan/introduction_to_data.ipynb         notebook, writes sat3_tglf_table.csv
  jaden/task1_sat3_database.ipynb          notebook, with outputs/ and jaden_sat3_tglf_table.csv
task2/                                   Task 2: surrogate models for the 5000-case scan
  ketan/task2_vae_surrogate.ipynb          VAE surrogate, writes scan_db_tglf_table.csv
  jaden/task2_tglf_surrogate.ipynb         MLP surrogate and baselines, results in outputs/
  jaden/benchmark_30_models.py             benchmark of 30 regression models, results in outputs/model_benchmark/
  jay/                                     Jay's Tasks 1 and 2: TGLF_tasks_1_2.ipynb, load_sat3.py, plot_sat3.py, train_surrogate.py, results/
task3/                                   Task 3: uncertainty for the surrogate
  ketan/task3_uncertainty.ipynb            ensemble of conditional VAEs with calibrated 90% error bars
  ketan/investigations/vae_vs_cvae.ipynb   additional investigation: Task 2 VAE vs conditional VAE
  jaden/task3_surrogate_uncertainty.ipynb  ensemble of 10 MLPs with calibrated 90% error bars, results in outputs/
  jaden/Task3_Final_Results.ipynb          summary of jaden/outputs/
  task3_uncertainty.ipynb, .py             Jay's Gaussian-process surrogate with 90% error bars
papers/                                  papers we build on
presentation/                            Week 5 check-in slides
```

## Setup

Python 3.12 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
jupyter lab
```

`xgboost` is only needed for `task2/jaden/`. Jaden's committed outputs were produced with Python 3.13 (numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, xgboost 3.4.1; see `task2/jaden/outputs/run_summary.json`).

## Reproducing the results

Unpack the data as above, then run the tasks in order: Task 1, Task 2 (writes the table Task 3 reads), Task 3. A notebook can be run headless with `jupyter nbconvert --to notebook --execute --inplace <notebook>`.

- **Ketan** (`task*/ketan/`): run each notebook from its own folder; they read the data from `../../data/` (`../../../data/` in `investigations/`). Order: `task1/ketan/introduction_to_data.ipynb`, `task2/ketan/task2_vae_surrogate.ipynb`, `task3/ketan/task3_uncertainty.ipynb`, `task3/ketan/investigations/vae_vs_cvae.ipynb`. Training the 10 CVAEs takes about 2 to 3 minutes on a laptop CPU.
- **Jaden** (`task*/jaden/`): the notebooks find the repo root themselves. `task1/jaden/task1_sat3_database.ipynb` reads `data/SAT3_dataset/` (or unpacks `data/SAT3_dataset.tar.gz`). `task2/jaden/task2_tglf_surrogate.ipynb` and `python task2/jaden/benchmark_30_models.py` read `task2/jaden/scan_db_tglf_table.csv`. `task3/jaden/task3_surrogate_uncertainty.ipynb` reads the Task 3 archives from `data/datasets/Task3_TGLF_Uncertainty/` (`scan_db_outside.tar.gz`, `data_d3d.tar.gz`, kept packed), then `Task3_Final_Results.ipynb` summarizes `task3/jaden/outputs/`.
- **Jay** (`task2/jay/`, `task3/task3_uncertainty.*`): from `task2/jay/`,

  ```bash
  python load_sat3.py ../../data/SAT3_dataset/data
  python plot_sat3.py
  python train_surrogate.py --scan ../../data/scan_db/data --sat3 ../../data/SAT3_dataset/data --out results
  ```

  then, from `task3/`, `python task3_uncertainty.py --table ../task2/jay/results/scan_table.csv --out results_task3`. `TGLF_tasks_1_2.ipynb` expects `SAT3_dataset/` and `scan_db/` in the folder it is run from.

Teammates use different random splits (Ketan seed 0 on all 5000 runs; Jaden and Jay seed 42 on the 4996 runs with non-negative Q_i), so their test numbers are not on identical test sets.

## Task 1

Build one table with one row per case: TGLF inputs from `input.tglf.gen` and TGLF fluxes from `out.tglf.gbflux`, then explore it. Deliverables:

- `sat3_tglf_table.csv`: 43 rows, readable column names, a quality-flag column
- a loading script or notebook
- a table of which parameter each letter changes, summary plots, and a short paragraph on what surprised us

`out.tglf.gbflux` holds four blocks per species, in the order of the `tglf.log` header: particle flux Gamma, energy flux Q, toroidal momentum flux Pi, and energy exchange S. The columns named `Pi_e` and `Pi_i` in the Task 1 tables hold the fourth block, so they are the energy exchange S, not the momentum flux.

## Task 2

Build a surrogate that predicts the TGLF fluxes Q_i, Q_e and Gamma_e from the plasma inputs of `scan_db`, compare it with simple baselines (mean and linear regression), report accuracy, speed and a learning curve, and test it on the 43 SAT3 cases. `task2/ketan/` uses a variational autoencoder; `task2/jaden/` and `task2/jay/` use multilayer perceptrons, and `task2/jaden/benchmark_30_models.py` compares 30 model types.

## Task 3

Give the Task 2 surrogate an error bar for every prediction, check on the test set that the 90% intervals hold 90% of TGLF values, test it on `scan_db_outside` (inputs beyond the training ranges), and propagate the input error bars of a DIII-D case through the surrogate (forward UQ), comparing with 300 TGLF runs. `task3/ketan/` trains 10 conditional VAEs (CVAEs) and scales their combined spread on the validation set; its appendix lists 13 TGLF runs (by case number) that break the trend while their neighbours follow it, for a physicist to check. `task3/ketan/investigations/vae_vs_cvae.ipynb` explains why it uses CVAEs instead of the Task 2 VAE, and where the VAE ensemble is still better. Both read `task2/ketan/scan_db_tglf_table.csv`, so run the Task 2 notebook first. `task3/jaden/` uses an ensemble of 10 MLPs and `task3/task3_uncertainty.*` (Jay) a Gaussian process.

## References

- H. G. Dudding et al., SAT3 CGYRO dataset, Zenodo record 14505760 (2024). https://zenodo.org/records/14505760
- H. G. Dudding et al., "A new quasilinear saturation rule for tokamak turbulence with application to the isotope scaling of transport," Nuclear Fusion 62, 096005 (2022). https://doi.org/10.1088/1741-4326/ac7a4d
- O. Meneghini et al., "Self-consistent core-pedestal transport simulations with neural network accelerated models," Nuclear Fusion 57, 086034 (2017). https://doi.org/10.1088/1741-4326/aa7776
- K. L. van de Plassche et al., "Fast modeling of turbulent transport in fusion plasmas using neural networks," Physics of Plasmas 27, 022310 (2020). https://doi.org/10.1063/1.5134126
- Y. Cao et al., "TGLF-WINN: data-efficient deep learning surrogate for turbulent transport modeling in fusion," Nuclear Fusion 66, 076031 (2026). https://doi.org/10.1088/1741-4326/ae72a6
- L. Zanisi et al., "Efficient training sets for surrogate models of tokamak turbulence with active deep ensembles," Nuclear Fusion 64, 036022 (2024). https://doi.org/10.1088/1741-4326/ad240d
