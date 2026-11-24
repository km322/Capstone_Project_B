# TGLF data generation (optional)

These scripts made the TGLF runs that `data/processed/team_d3d.csv` and `group_b_database.csv` hold. **You do not need them to reproduce the results.** The build starts from those tables. Running them needs a GACODE build with TGLF on your `PATH` (see the top-level README, "Regenerating the TGLF data"). One run takes about 20 s on one core at NBASIS 12/12.

| Script | What it does | Writes |
|---|---|---|
| `make_cases.py` | Task 4: 3,000 DIII-D 128913 cases (seed 200184100), each multiplying the profile at one of 13 radii by random factors. Run it from inside `data/raw/task4_d3d/` because it imports the mentors' `tools/d3d_profile.py`. | `d3d_mydb_<seed>/data/cNNNN/tglf_sat2/input.tglf` |
| `make_test_cases.py` | The Task 5–7 test sets: `test_varied`, `second`, `second_varied`, `wide`, `wide_qs`, `general`, `nbasis_check` and `answers_check`. It needs the Task 5–7 brief's `d3d_profile_test/` and `d3d_profile_second/` folders in `data/raw/`. | `data/tglf_runs/<set>/cases.csv` and the input files |
| `run_tglf.py` | Runs TGLF on those sets. It is crash-safe and resumable. | `data/tglf_runs/<set>/d3d_db_table.csv` |
| `make_tglf1m.py`, `run_tglf1m.py`, `run_tglf1m.sh` | The quarter-2 campaign: 1,000,000 Latin-hypercube runs over 24 inputs (seed 200184200), in 100 chunks. | `data/tglf1m/plan/`, `data/tglf1m/results/` |

The per-set tables were merged into `group_b_database.csv`, the team's consolidated database. The repository commits that file, so the build reads it directly.
