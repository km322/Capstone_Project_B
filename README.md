# Capstone Project B: Learning the Saturation Rule

DSC 180A capstone, project 1B. This is a first-day skeleton and will grow as the quarter goes on.

## What the project is about

Tokamak plasmas lose heat and particles through turbulence. The most accurate way to predict that transport is a gyrokinetic simulation (CGYRO), which is expensive. TGLF is a fast quasilinear model: it solves for the linear unstable modes and then applies a *saturation rule*, a fitted formula that turns linear growth rates into predicted fluxes. The coefficients in that rule were fitted to a database of nonlinear CGYRO simulations.

Our goal is to improve TGLF's saturation rule using CGYRO data:

1. Build a clean dataset of CGYRO fluxes and matching TGLF outputs.
2. Reproduce the existing "SAT" fit with a simple regression.
3. Try neural-network approaches to fit the saturation coefficients.

## Data

We use the SAT3 starter database: 43 tokamak plasma cases, each with linear and nonlinear CGYRO simulations plus a matching TGLF run using saturation rule SAT2. It is built on the open SAT3 CGYRO dataset by Dudding et al. (Zenodo record 14505760), with the TGLF runs added by the course staff. SAT2 is the older rule; SAT3 is the newer rule that this CGYRO data was originally built to calibrate.

Download `SAT3_dataset.tar.gz` (about 170 MB, about 400 MB unpacked) from the course Google Drive. Then, from the repo root:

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

`data/` is listed in `.gitignore`, so the dataset is never committed. Do not edit the raw files; work on copies.

## Repository layout

```
README.md
notebooks/introduction_to_data.ipynb   Task 1 notebook (section headers only for now)
data/                                  raw data (gitignored)
```

## Setup

Python 3 with numpy, pandas, matplotlib, and jupyter:

```bash
pip install numpy pandas matplotlib jupyter
jupyter lab notebooks/introduction_to_data.ipynb
```

## Task 1 (current)

Build one table with one row per case: TGLF inputs from `input.tglf.gen` and TGLF fluxes from `out.tglf.gbflux`, then explore it. Deliverables:

- `sat3_tglf_table.csv`: 43 rows, readable column names, a quality-flag column
- a loading script or notebook
- a table of which parameter each letter changes, summary plots, and a short paragraph on what surprised us

## References

- H. G. Dudding et al., SAT3 CGYRO dataset, Zenodo record 14505760 (2024). https://zenodo.org/records/14505760
- H. G. Dudding et al., "A new quasilinear saturation rule for tokamak turbulence with application to the isotope scaling of transport," Nuclear Fusion 62, 096005 (2022). https://doi.org/10.1088/1741-4326/ac7a4d
