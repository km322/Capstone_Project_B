"""Loaders for the processed tables (data/processed/*.csv). Every function takes the build's Config."""

import pandas as pd

from .tglf_io import add_shear, species_names


def _read(cfg, name, **kwargs):
    path = cfg.processed / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `python run.py data` first (README 'Getting the data').")
    return pd.read_csv(path, **kwargs)


def load_scan_db(cfg):
    return _read(cfg, "scan_db.csv", index_col="case")


def load_sat3(cfg):
    return _read(cfg, "sat3.csv", index_col="case")


def load_ood(cfg):
    return _read(cfg, "scan_db_outside.csv", index_col="case")


def load_d3d_uq(cfg):
    """The DIII-D-like reference case (one row) and its 300 TGLF uncertainty runs."""
    return _read(cfg, "d3d_ref.csv", index_col="case"), _read(cfg, "d3d_uq.csv", index_col="case")


def load_team(cfg):
    """Our Task 4 database for discharge 128913 (Ketan 13,000 + Jaden 7,000 runs), indexed by member_case."""
    t = _read(cfg, "team_d3d.csv")
    t.index = t["member"] + "_" + t["case"]
    t.index.name = "case_id"
    return t


def load_team_a(cfg):
    """Team A's database for the same discharge, species columns renamed to _e / _i."""
    t = _read(cfg, "team_a_d3d.csv", index_col="case_id")
    return add_shear(t.rename(columns=species_names(t.columns)))


def load_database(cfg):
    """The whole Group B database (75,928 runs over 10 sets), species as _e / _i."""
    t = _read(cfg, "group_b_database.csv", low_memory=False).set_index("case_id")
    return add_shear(t.rename(columns=species_names(t.columns)))


def load_set(cfg, name, database=None):
    """One set of the Group B database: task4, general, wide, wide_qs, test_varied, second, second_varied, answers_check, ..."""
    t = load_database(cfg) if database is None else database
    return t[t["set"] == name].copy()


def load_radii(cfg, database=None):
    """Our TGLF at the mentors' radii (set answers_check): the 13 training radii of 128913, the 12 test radii between
    them, and the 13 radii of the second discharge 193870 (set second); indexed by radius name."""
    db = load_database(cfg) if database is None else database
    check = load_set(cfg, "answers_check", db).set_index("radius")
    training = check[check.index.str.len() == 4]
    test = check[check.index.str.len() == 5]
    second = load_set(cfg, "second", db).set_index("radius")
    for t in (training, test, second):
        t.insert(0, "radius", t.index)
    return training, test, second
