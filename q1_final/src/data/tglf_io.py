"""Readers for TGLF input and output files, and the case-folder -> table parser used for every dataset.

TGLF writes out.tglf.gbflux as four blocks of NS values each, in the order particle flux Gamma, energy flux Q,
momentum flux Pi and energy exchange S (verified against the printed summary for all 43 SAT3 cases). Earlier team
tables labelled the fourth block "Pi"; here every block keeps its real name.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

SCALAR_PARAMS = ["NS", "XNUE", "RMIN_LOC", "KAPPA_LOC", "Q_LOC", "Q_PRIME_LOC", "DRMAJDX_LOC"]
SPECIES_PARAMS = ["MASS", "ZS", "TAUS", "AS", "RLTS", "RLNS"]
ION_NAMES = {0.5: "H", 1.0: "D", 1.5: "T"}
FLUX_BLOCKS = ["Gamma", "Q", "Pi", "S"]


def read_input_gen(path):
    """input.tglf.gen: one 'value NAME' pair per line; numbers become floats."""
    params = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        value, name = line.split()[:2]
        try:
            params[name] = float(value)
        except ValueError:
            params[name] = value
    return params


def read_input_tglf(path):
    """input.tglf: every 'KEY = value' line; numbers become floats."""
    params = {}
    for line in Path(path).read_text().splitlines():
        if " = " not in line:
            continue
        key, value = (s.strip() for s in line.split(" = ", 1))
        try:
            params[key] = float(value)
        except ValueError:
            params[key] = value
    return params


def read_gbflux(path, ns):
    """out.tglf.gbflux as a dict of block name -> array of NS species values."""
    values = np.loadtxt(path).ravel()
    if len(values) != 4 * ns:
        raise ValueError(f"{path}: expected {4 * ns} values, found {len(values)}")
    return {name: values[i * ns:(i + 1) * ns] for i, name in enumerate(FLUX_BLOCKS)}


def add_shear(t):
    """Magnetic shear s from Q_PRIME_LOC = s * (q / r)^2."""
    t["SHEAR"] = t["Q_PRIME_LOC"] * (t["RMIN_LOC"] / t["Q_LOC"]) ** 2
    return t


def species_names(columns):
    """Rename TGLF species keys from _1 / _2 to _e / _i."""
    return {c: c[:-2] + {"_1": "_e", "_2": "_i"}[c[-2:]] for c in columns if c[-2:] in ("_1", "_2")}


def read_case(folder):
    """One TGLF run folder (containing input.tglf.gen and out.tglf.gbflux) as a flat dict, species as _e / _i."""
    folder = Path(folder)
    params = read_input_gen(folder / "input.tglf.gen")
    ns = int(params["NS"])
    flux = read_gbflux(folder / "out.tglf.gbflux", ns)
    row = {name: params[name] for name in SCALAR_PARAMS}
    for s, label in [(1, "e"), (2, "i")]:
        for name in SPECIES_PARAMS:
            row[f"{name}_{label}"] = params[f"{name}_{s}"]
        for block in FLUX_BLOCKS:
            row[f"{block}_{label}"] = flux[block][s - 1]
    row["isotope"] = ION_NAMES.get(params["MASS_2"], "ion")
    return row


def load_case_table(data_dir, subfolder="tglf_sat2"):
    """Every <case>/<subfolder>/ run under data_dir as one table, indexed by case name, with SHEAR added."""
    data_dir = Path(data_dir)
    rows, problems = {}, []
    for case in sorted(os.listdir(data_dir)):
        folder = data_dir / case / subfolder
        if not folder.is_dir():
            continue
        try:
            rows[case] = read_case(folder)
        except (OSError, ValueError, KeyError) as error:
            problems.append(f"{case}: {error}")
    if problems:
        print(f"  skipped {len(problems)} unreadable cases under {data_dir}: {problems[:3]}")
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "case"
    return add_shear(table)
