# Machine-Learning Surrogates for Fusion Plasma Turbulence: DSC 180A Quarter 1 Project

**Authors:** Ketan Mittal, Jaden Goelkel, Jay Manjrekar
**Mentors:** Igor Sfiligoi (SDSC), Jeff Candy and Emily Belli (General Atomics)

Tokamak plasmas lose heat and particles through turbulence. The quasilinear model **TGLF** predicts these losses in about a third of a second per case. That is still too slow for transport solvers, which call it thousands of times, and far too slow for real-time control. This project trains neural-network **surrogates** of TGLF and gives them **calibrated 90% error bars**. It then tests how well they hold up away from their training data:

| Task | Question | Code |
|---|---|---|
| 1 | Parse the SAT3 database (43 cases) into a checked table | `src/tasks/task1.py` |
| 2 | How well do surrogates reproduce TGLF on a 5,000-run scan? | `src/tasks/task2.py` |
| 3 | Do their error bars hold inside and outside the training range? | `src/tasks/task3.py` |
| 4 | Build our own 20,000-run TGLF database for DIII-D discharge 128913 | `src/tasks/task4.py`, `src/tglf/` |
| 5 | Surrogate with error bars for that discharge, against 5 baselines | `src/tasks/task5.py` |
| 6 | How much data does it need, and is it already below TGLF's own numerical spread? | `src/tasks/task6.py` |
| 7 | Does it transfer to a second discharge (193870)? | `src/tasks/task7.py` |

The report is `report/report.pdf`, built from `report/report.tex` with the course LaTeX template.

## Quick start

```bash
git clone https://github.com/km322/Capstone_Project_B.git
cd Capstone_Project_B/q1_final
conda env create -f environment.yml && conda activate tglf-q1   # or: pip install -r requirements.txt (Python >= 3.12)
python run.py test        # whole pipeline on the committed sample, about 1 minute
# put the data in data/archives/ (next section), then:
python run.py all         # data + Tasks 1-7, writes results/<task>/
python run.py report      # copies tables/figures into report/ and builds report/report.pdf
```

## Getting the data

The build needs eight files. Put them all in `q1_final/data/archives/`. The `data/` folder is gitignored and never committed.

| File | Size | Source | Used by |
|---|---|---|---|
| `SAT3_dataset.tar.gz` | 158 MB | mentors (course Google Drive, DSC 180A section D10) | Task 1, 2 |
| `scan_db.tar.gz` (or `scan_db.tar`) | 120 MB | mentors | Task 2, 3, 4 |
| `scan_db_outside.tar.gz` | 7 MB | mentors | Task 3 |
| `data_d3d.tar.gz` | 9 MB | mentors | Task 3 |
| `task4_d3d.tar.gz` (or `task4_d3d.tar`) | <1 MB | mentors | Task 4 (answers check) |
| `team_d3d_db_table.csv` | 7 MB | this repository: `task4/team_d3d_db_table.csv` | Task 4–7 |
| `team_a_d3d_database.csv` | 2 MB | this repository: `task4/team_a_d3d_database.csv` (Team A's runs, shared with us) | Task 5 |
| `group_b_tglf_database.csv` | 37 MB | this repository: `database/group_b_tglf_database.csv` | Task 4–7 |

The mentors' archives come from the course Google Drive. If you do not have access, ask the mentors. The CGYRO half of the SAT3 database is also public on [Zenodo (record 14505760)](https://zenodo.org/records/14505760). The three CSV files are TGLF runs we made ourselves (Task 4, and `src/tglf/`). They are committed at the repository root, so inside a clone of this repository you can skip copying them. `config/data.json` lists both places to look for each file, and the first one found is used.

`python run.py data` unpacks the archives into `data/raw/`. It then writes one table per dataset to `data/processed/`, with one row per TGLF run, species columns as `_e`/`_i`, and the fluxes in gyro-Bohm units:

```
data/processed/
  scan_db.csv              5,000 runs, 11 varied inputs (training scan)
  sat3.csv                 43 SAT3 cases, TGLF-SAT2 side
  scan_db_outside.csv      9 sets x 30 runs, one input beyond the scan range (column `set`)
  d3d_ref.csv, d3d_uq.csv  DIII-D-like reference case and its 300 uncertainty runs
  d3d_profile_answers.csv  mentors' TGLF fluxes at the 13 radii of discharge 128913
  team_d3d.csv             our 20,000 runs for 128913 (Task 4)
  team_a_d3d.csv           Team A's 3,884 runs for 128913
  group_b_database.csv     75,928 runs: our Task 4 runs plus the Task 5-7 test sets
```

## Reproducing the results

All commands run from `q1_final/`. Each target writes CSV tables, LaTeX tables and figures (PDF + PNG) to `results/<task>/`.

| Command | Produces | CPU time (12-core laptop) |
|---|---|---|
| `python run.py data` | `data/processed/*.csv` | 40 s |
| `python run.py task1` | SAT3 table, checks, figure | seconds |
| `python run.py task2` | 7 surrogates, test + SAT3 scores, learning curve, speed | 1 min |
| `python run.py task3` | 10-CVAE ensemble, coverage, out-of-range, DIII-D-like uncertainty | 2 min |
| `python run.py task4` | database summary, answers check, share inside the scan range | seconds |
| `python run.py task5` | 10-CVAE ensemble + 5 baselines for 128913, `ensemble.pt` | 10 min |
| `python run.py task6` | learning curve, power-law fits, TGLF NBASIS spread | 16 min |
| `python run.py task7` | second discharge, ladder of 3 retrained ensembles (needs Task 5) | 29 min |
| `python run.py all` | everything above, in order | about 1 hour |
| `python run.py test` | every target on `test/testdata/` (tiny models; checks the code runs) | about 1 min |
| `python run.py report` | `report/report.pdf` (needs `latexmk` + XeLaTeX, or upload `report/` to Overleaf) | 30 s |
| `python run.py clean` | removes `results/`, `data/processed/`, `test/results/` and `test/testdata/processed/` | |

Every setting lives in `config/params.json`: the network size, the training options, the number of ensemble members, the learning-curve sizes and the Task 7 ladder. Change a setting there, not in the code. All randomness is seeded: the splits use seed 0, and CVAE member *i* uses seed *i*. Rerunning a target on the same machine reproduces its numbers. On a different CPU or PyTorch build, the networks' results can differ in the third decimal.

The notebooks in `notebooks/` show each task's tables and figures from `results/`, with no analysis code of their own. To rebuild them after `run.py all`:

```bash
python notebooks/make_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

## Results

These are the numbers `python run.py all` produced for the report. RMSE is on the arcsinh scale. Coverage is the share of TGLF values inside the 90% error bar. Fluxes are listed as Q_i / Q_e / Γ_e.

| Result | Value |
|---|---|
| Task 2: test R² (arcsinh), single VAE / tanh MLP / linear | 0.960 / 0.957 / 0.964 · 0.963 / 0.962 / 0.965 · 0.877 / 0.865 / 0.848 |
| Task 3: CVAE ensemble, test RMSE / coverage | 0.228 / 0.188 / 0.208 · 86% / 86% / 86% |
| Task 3: coverage with one input out of range | 62% to 92% (9 sets) |
| Task 4: our TGLF vs the mentors' answers (13 radii) | identical to every printed digit |
| Task 4: runs inside the Task 2 training range | 17.4% |
| Task 5: CVAE ensemble, validation RMSE / coverage | 0.106 / 0.060 / 0.053 · 92% / 90% / 90% |
| Task 5: best baseline (radial mixture of experts), validation RMSE | 0.233 / 0.192 / 0.189 |
| Task 5: varied runs at 12 new radii, RMSE / coverage | 0.157 / 0.077 / 0.069 · 80% / 81% / 85% |
| Task 6: validation RMSE at 250 → 13,886 training runs | 0.300 / 0.229 / 0.186 → 0.109 / 0.063 / 0.057 |
| Task 6: TGLF against itself (NBASIS 16 vs 12), RMSE | 0.253 / 0.177 / 0.115 |
| Task 7: second discharge, Task 5 model → + shape inputs, RMSE | 0.82 / 0.54 / 0.24 → 0.21 / 0.11 / 0.04 |
| Task 7: coverage on 520 varied runs, Task 5 model → + shape inputs | 42% / 50% / 64% → 87% / 91% / 85% |

The report's Task 1–3 sections use each author's original notebooks. Appendix "Reproducing the Results" compares those numbers with this pipeline's.

## Repository layout

```
q1_final/
  run.py                 build script (targets above)
  config/                data.json (where the data is), params.json (every setting)
  environment.yml        conda environment; requirements.txt for pip
  src/
    config.py            loads the config, resolves paths
    data/                tglf_io.py (TGLF file readers), make_dataset.py (run.py data), load.py (table loaders)
    features/            features.py: model inputs, arcsinh targets, splits
    models/              cvae.py (VAE, CVAE, ensemble with conformal bars), baselines.py (6 point models + 4 Task 5 baselines)
    eval/                metrics.py: RMSE, R2, coverage, conformal quantile
    viz/                 plots.py: report figures (one palette, checked for colour-vision deficiency)
    tasks/               task1.py ... task7.py, one run(cfg) per task
    tglf/                optional: scripts that generated our TGLF runs (needs GACODE; see src/tglf/README.md)
  notebooks/             one display notebook per task
  test/                  test-config.json, make_testdata.py and the committed sample in testdata/
  jay_tests/             Jay's standalone MLP and GP runs on the common seed-0 split (not called by run.py); gp_outputs/ holds the report's GP numbers
  report/                report.tex, reference.bib, style/ (course template), figure/, table/
  data/, results/        made by the build (gitignored)
```

## Regenerating the TGLF data (optional)

The build starts from the TGLF tables, so you do not need TGLF to reproduce the results. Regenerating the runs does need a GACODE build. On macOS (Apple silicon), with conda-forge compilers:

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

Then follow `src/tglf/README.md`. One run takes about 20 s on one core, and the 20,000 Task 4 runs took several hours on 16 cores.

## References

- H. G. Dudding et al., "A new quasilinear saturation rule for tokamak turbulence with application to the isotope scaling of transport," *Nuclear Fusion* 62, 096005 (2022). https://doi.org/10.1088/1741-4326/ac7a4d
- O. Meneghini et al., "Self-consistent core-pedestal transport simulations with neural network accelerated models," *Nuclear Fusion* 57, 086034 (2017). https://doi.org/10.1088/1741-4326/aa7776
- K. L. van de Plassche et al., "Fast modeling of turbulent transport in fusion plasmas using neural networks," *Physics of Plasmas* 27, 022310 (2020). https://doi.org/10.1063/1.5134126
- Y. Cao et al., "TGLF-WINN: data-efficient deep learning surrogate for turbulent transport modeling in fusion," *Nuclear Fusion* 66, 076031 (2026). https://doi.org/10.1088/1741-4326/ae72a6
- L. Zanisi et al., "Efficient training sets for surrogate models of tokamak turbulence with active deep ensembles," *Nuclear Fusion* 64, 036022 (2024). https://doi.org/10.1088/1741-4326/ad240d
- SAT3 CGYRO dataset, Zenodo record 14505760 (2024). https://zenodo.org/records/14505760
