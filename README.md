# Capstone Project B: Learning the Saturation Rule

DSC 180A capstone, project 1B.

## What the project is about

Tokamak plasmas lose heat and particles through turbulence. The most accurate way to predict that transport is a gyrokinetic simulation (CGYRO), which is expensive. TGLF is a fast quasilinear model: it solves for the linear unstable modes and then applies a *saturation rule*, a fitted formula that turns linear growth rates into predicted fluxes. The coefficients in that rule were fitted to a database of nonlinear CGYRO simulations.

Our goal is to improve TGLF's saturation rule using CGYRO data:

1. Build a clean dataset of CGYRO fluxes and matching TGLF outputs.
2. Reproduce the existing "SAT" fit with a simple regression.
3. Try neural-network approaches to fit the saturation coefficients.

In Quarter 1 we built the groundwork: tables of TGLF inputs and fluxes (Task 1), neural-network surrogates that reproduce TGLF's fluxes on a 5000-case scan (Task 2), and calibrated error bars for those surrogates (Task 3). The Quarter 1 final submission (code, `run.py` build script and report) is in `q1_final/`; see `q1_final/README.md`. Quick check: `cd q1_final && pip install -r requirements.txt && python run.py test`. The Quarter 2 proposal is in `q2_proj/`.

## Data

We use the SAT3 starter database: 43 tokamak plasma cases, each with linear and nonlinear CGYRO simulations plus a matching TGLF run using saturation rule SAT2. It is built on the open SAT3 CGYRO dataset by Dudding et al. (Zenodo record 14505760), with the TGLF runs added by our mentors Jeff Candy and Emily Belli (General Atomics). SAT2 is the older rule; SAT3 is the newer rule that this CGYRO data was originally built to calibrate.

All five archives used below (`SAT3_dataset.tar.gz`, `scan_db.tar`, `scan_db_outside.tar.gz`, `data_d3d.tar.gz`, `task4_d3d.tar`) were provided by our mentors Jeff Candy and Emily Belli (General Atomics) and are shared through the course Google Drive for DSC 180A section D10; if you do not have access, ask the mentors for it. The raw CGYRO part of SAT3 is also public on Zenodo (see References).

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

Task 4 also uses `task4_d3d.tar`. Unpack it into `data/`:

```bash
cd data
tar -xf task4_d3d.tar
```

This gives `data/task4_d3d/d3d_profile/r020 .. r080/tglf_sat2/input.tglf` (DIII-D shot 128913 at 13 radii, plus `d3d_profile_answers.dat`) and `data/task4_d3d/tools/` (helper scripts). Task 4 runs TGLF itself; the case folders it makes (`d3d_mydb_<seed>/`) also live there.

## Repository layout

Work is grouped by task, then by person.

```
README.md
requirements.txt
data/                                    raw data (gitignored)
database/                                group_b_tglf_database.csv: every Group B TGLF run (75,928), one row each, in Team A's column layout plus set, discharge, f_q, f_s, isotope, SHEAR
                                         make_tglf1m.py, run_tglf1m.py, run_tglf1m.sh: the 1M TGLF run for a general surrogate (plan and results in database/tglf1m/, gitignored)
report/                                  Quarter 1 checkpoint report (LaTeX, course template): report.tex, reference.bib, figure/, style/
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
task4/                                   Task 4: build a DIII-D TGLF database
  ketan/make_cases.py                      makes every TGLF case: 3000 with the shared recipe (seed 200184100), plus the NBASIS study
  ketan/task4_d3d_database.ipynb           checks the profile, collects the database, writes d3d_db_table.csv, trains the CVAE on it plus the 300 NBASIS 4 / 2 cases
  ketan/investigations/nbasis_effect.ipynb additional investigation: how much the fluxes change between scan_db's NBASIS 4 / 2 and DIII-D's 12 / 12
task5/ketan/                             Task 5 (Part A): surrogate.py (shared code), task5_surrogate.ipynb, results/ (trained ensemble, predictions)
task6/ketan/                             Task 6 (Part B): task6_learning_curve.ipynb, learning.py, results/ (cached sweeps)
task7/ketan/                             Task 7 (Part C): task7_second_discharge.ipynb, results/
task7/jay/                               Task 7 (Part C), Jay: task7_second_discharge_jay.ipynb, results/ (ladder.csv feeds the Q1 report's Task 5 table)
papers/                                  papers we build on
presentation/                            Week 5 check-in slides; Capstone_1B_Task4_5.key/.pdf (Tasks 4 and 5, built by task4_5/make_figures.py and build_keynote.py)
```

## Setup

Python 3.12 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
jupyter lab
```

`xgboost` is only needed for `task2/jaden/`. Jaden's committed outputs were produced with Python 3.13 (numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, xgboost 3.4.1; see `task2/jaden/outputs/run_summary.json`).

### Running TGLF locally (Task 4)

Task 4 needs a TGLF build. On macOS (Apple silicon) this mirrors the course DataHub recipe with conda-forge compilers:

```bash
conda create -n gacode -c conda-forge gfortran clang clangxx make curl python fftw openblas mpich
git clone https://github.com/gafusion/gacode.git ~/github/gacode
cat > ~/github/gacode.setup <<'EOS'
export GACODE_PLATFORM=CI_CPU
export GACODE_ROOT=$HOME/github/gacode
. $GACODE_ROOT/shared/bin/gacode_setup
source $GACODE_ROOT/platform/env/env.${GACODE_PLATFORM}
EOS
conda activate gacode && source ~/github/gacode.setup
cd $GACODE_ROOT/tglf && make        # serial; make -j fails on Fortran module order
```

Then, from `data/task4_d3d/` (with the `gacode` env active and `gacode.setup` sourced):

```bash
python tools/run_tglf_parallel.py d3d_profile -nproc 13
python ../../task4/ketan/make_cases.py
python tools/run_tglf_parallel.py d3d_mydb_200184100/data -nproc 16
for s in nbasis_study/*; do python tools/run_tglf_parallel.py $s -nproc 16; done
```

One TGLF run takes about 20 s on one core; the 3000 cases take about 75 minutes on an 18-core M5 Pro (16 at a time).

## Reproducing the results

Unpack the data as above, then run the tasks in order: Task 1, Task 2 (writes the table Task 3 reads), Task 3. A notebook can be run headless with `jupyter nbconvert --to notebook --execute --inplace <notebook>`.

- **Ketan** (`task*/ketan/`): run each notebook from its own folder; they read the data from `../../data/` (`../../../data/` in `investigations/`). Order: `task1/ketan/introduction_to_data.ipynb`, `task2/ketan/task2_vae_surrogate.ipynb`, `task3/ketan/task3_uncertainty.ipynb`, `task3/ketan/investigations/vae_vs_cvae.ipynb`, then `task4/ketan/task4_d3d_database.ipynb` (after the TGLF runs above). Training the 10 CVAEs takes about 2 to 3 minutes on a laptop CPU.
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

## Task 4

Run TGLF on DIII-D shot 128913 at 13 radii and check it against the given answers, then build a database of TGLF runs around that plasma: at each radius, the temperature and density gradients are scaled by 0.6 to 1.4, T_i/T_e by 0.75 to 1.25 and the collision frequency by 0.5 to 2, with everything else kept. Each member uses their own seed; tables are combined into one team database. `task4/ketan/` makes 3000 cases and also trains the Task 3 CVAE ensemble on them plus 300 cases rerun with scan_db's basis functions (features: the five varied inputs, r/a, and NBASIS_MAX / NBASIS_MIN). `task4/ketan/investigations/nbasis_effect.ipynb` shows that scan_db's NBASIS 4 / 2 cuts the core fluxes about 5 times compared with the DIII-D inputs' 12 / 12. A further 10,000 cases (`task4/ketan/d3d_macmini_200184100/`, c03001 - c13000) were run overnight on a Mac mini with the same recipe, continuing the same random stream (seed 200184100, draws 3001 - 13000); its `cases.csv` lists every factor, and the rows are in the team table.

## Tasks 5-7

Turn the team's DIII-D database (`task4/team_d3d_db_table.csv`) into a surrogate for Q_e, Q_i and Gamma_e with an error bar on every prediction (Part A), find how many TGLF runs are enough (Part B), and test it on a second DIII-D discharge (Part C). All three notebooks use all 20,000 cases of the team table. `task5/ketan/` trains a 10-CVAE ensemble (Task 4 settings) with calibrated 90% bars and compares it with linear and polynomial baselines; it is scored on a held-out validation set, on Team A's table (`task4/team_a_d3d_database.csv`), on the varied test set (1,200 new runs at the 12 test radii) and on the 12 radii in `data/d3d_profile_test/`. `task6/ketan/` makes the learning curve (checked by forecasting the full-size error from N ≤ 7,000), measures TGLF's own spread from NBASIS 12 vs 16 pairs, sweeps network size, training length and patience, and maps the error by radius and input; `learning.py` trains, and its runs are cached in `results/`. `task7/ketan/` compares the second discharge's inputs with the database, predicts its fluxes against the TGLF answers, and retrains on wider ranges, then with q and shear, then with the general set's shape inputs; its ensembles and predictions go to `results/` (gitignored). The extra cases (varied test set, second discharge, wider ranges, q and shear, NBASIS checks and the 40,000-case general set that varies 18 TGLF inputs at once over a box spanning both discharges) were made by `task5/ketan/make_test_cases.py`, run on the Mac mini with `zsh task5/ketan/run_test_cases.sh`, and are read from `database/group_b_tglf_database.csv` by its `set` column.

Run the notebooks in order (Task 5 first; Tasks 6 and 7 import `task5/ketan/surrogate.py` and Task 7 loads its trained ensemble) with the Anaconda Python, since Homebrew's `jupyter` kernel has no numpy:

```bash
/opt/homebrew/anaconda3/bin/python -m nbconvert --to notebook --execute --inplace task5_surrogate.ipynb
```

The slides are rebuilt with `python presentation/task4_5/make_figures.py` and `python presentation/task4_5/build_keynote.py` (needs Keynote).

## References

- H. G. Dudding et al., SAT3 CGYRO dataset, Zenodo record 14505760 (2024). https://zenodo.org/records/14505760
- H. G. Dudding et al., "A new quasilinear saturation rule for tokamak turbulence with application to the isotope scaling of transport," Nuclear Fusion 62, 096005 (2022). https://doi.org/10.1088/1741-4326/ac7a4d
- O. Meneghini et al., "Self-consistent core-pedestal transport simulations with neural network accelerated models," Nuclear Fusion 57, 086034 (2017). https://doi.org/10.1088/1741-4326/aa7776
- K. L. van de Plassche et al., "Fast modeling of turbulent transport in fusion plasmas using neural networks," Physics of Plasmas 27, 022310 (2020). https://doi.org/10.1063/1.5134126
- Y. Cao et al., "TGLF-WINN: data-efficient deep learning surrogate for turbulent transport modeling in fusion," Nuclear Fusion 66, 076031 (2026). https://doi.org/10.1088/1741-4326/ae72a6
- L. Zanisi et al., "Efficient training sets for surrogate models of tokamak turbulence with active deep ensembles," Nuclear Fusion 64, 036022 (2024). https://doi.org/10.1088/1741-4326/ad240d
