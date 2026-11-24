"""`python run.py data`: unpack the mentors' archives into data/raw/ and write one CSV per dataset to data/processed/.

Processed tables (one row per TGLF run, species columns as _e / _i):
  scan_db.csv            5,000-run training scan (Task 2, 3)
  sat3.csv               43 SAT3 cases, TGLF-SAT2 side (Task 1, 2)
  scan_db_outside.csv    9 x 30 out-of-range runs, column `set` (Task 3)
  d3d_ref.csv, d3d_uq.csv  DIII-D-like reference case and its 300 uncertainty runs (Task 3)
  d3d_profile_answers.csv  the mentors' TGLF fluxes at the 13 radii of discharge 128913 (Task 4 check)
  team_d3d.csv, team_a_d3d.csv, group_b_database.csv  our DIII-D databases, copied as they are (Task 4-7)
"""

import shutil
import tarfile

import pandas as pd

from .tglf_io import load_case_table

ARCHIVES = ["SAT3_dataset", "scan_db", "scan_db_outside", "data_d3d", "task4_d3d"]
OOD_SETS = ["ood_RLTS_1", "ood_RLTS_2", "ood_RLN", "ood_TAUS_2", "ood_XNUE", "ood_Q_LOC", "ood_KAPPA_LOC", "ood_DRMAJDX_LOC",
            "ood_RMIN_LOC"]
TABLES = {"team_d3d": "team_d3d.csv", "team_a_d3d": "team_a_d3d.csv", "group_b_database": "group_b_database.csv"}


def unpack(cfg):
    """Extract every archive that is not unpacked yet (tarfile's 'data' filter refuses unsafe paths)."""
    cfg.raw.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        if (cfg.raw / name).is_dir():
            print(f"  {name}: already unpacked")
            continue
        archive = cfg.archive(name)
        if not archive.is_file():
            print(f"  {name}: archive not found ({archive}); see README 'Getting the data'")
            continue
        print(f"  {name}: unpacking {archive.name}")
        with tarfile.open(archive) as tar:
            tar.extractall(cfg.raw, filter="data")


def read_answers(path):
    """The flux table of a *_answers.dat file (radius, r/a, Q_e, Q_i, Gamma_e)."""
    rows = [line.split() for line in open(path) if line.strip() and not line.startswith("#")]
    t = pd.DataFrame([r for r in rows if len(r) == 5], columns=["radius", "r_over_a", "Q_e", "Q_i", "Gamma_e"])
    return t.set_index("radius").astype(float)


def build_tables(cfg):
    """Parse the unpacked run folders into data/processed/*.csv and copy the team databases."""
    out, raw = cfg.processed, cfg.raw
    out.mkdir(parents=True, exist_ok=True)
    jobs = {
        "scan_db.csv": lambda: load_case_table(raw / "scan_db" / "data"),
        "sat3.csv": lambda: load_case_table(raw / "SAT3_dataset" / "data").assign(letter=lambda t: t.index.str.split("_").str[0]),
        "scan_db_outside.csv": lambda: pd.concat([load_case_table(raw / "scan_db_outside" / s / "data").assign(set=s) for s in OOD_SETS]),
        "d3d_ref.csv": lambda: load_case_table(raw / "data_d3d"),
        "d3d_uq.csv": lambda: load_case_table(raw / "data_d3d" / "d3d_uq" / "data"),
        "d3d_profile_answers.csv": lambda: read_answers(next((raw / "task4_d3d" / "d3d_profile").glob("*answers.dat"))),
    }
    for name, make in jobs.items():
        try:
            table = make()
        except (FileNotFoundError, StopIteration) as error:
            print(f"  {name}: skipped, input missing ({error})")
            continue
        table.to_csv(out / name)
        print(f"  {name}: {len(table)} rows")
    for key, name in TABLES.items():
        source = cfg.table(key)
        if source.is_file():
            shutil.copyfile(source, out / name)
            print(f"  {name}: copied from {source.name}")
        else:
            print(f"  {name}: not found ({source}); see README 'Getting the data'")


def main(cfg):
    unpack(cfg)
    build_tables(cfg)
