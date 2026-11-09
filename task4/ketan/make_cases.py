#!/usr/bin/env python
"""
Make every TGLF case for Ketan's Task 4, starting from tools/make_db_template.py.

Run from inside the unpacked task4_d3d folder:
    python ../../task4/ketan/make_cases.py

1. The DIII-D database: 3000 cases with the shared recipe, in d3d_mydb_<SEED>/data/cNNNN/tglf_sat2/input.tglf,
   plus d3d_mydb_<SEED>/cases.csv (radius, the five factors, and the new values as written).
2. The basis-function study: copies with only NBASIS_MAX and NBASIS_MIN changed, in nbasis_study/<setting>/<case>/:
     sweep_nXX     the 13 DIII-D radii with NBASIS_MAX = NBASIS_MIN = XX (2, 4, 6, 8, 12, 16)
     scan_profile  the 13 DIII-D radii with the scan_db setting (NBASIS_MAX = 4, NBASIS_MIN = 2)
     scan_db       every 10th database case with the scan_db setting
Only input.tglf files are written; TGLF outputs already in those folders are left alone.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "tools")
from d3d_profile import Profile, read_values, set_values

N_CASES = 3000
SEED = 200184100
OUT = Path(f"d3d_mydb_{SEED}")
VARIED = ["RLTS_1", "RLTS_2", "RLNS_1", "RLNS_2", "TAUS_2", "XNUE"]
STUDY = Path("nbasis_study")
SWEEP = [2, 4, 6, 8, 12, 16]
SCAN_SETTING = {"NBASIS_MAX": 4, "NBASIS_MIN": 2}


def write_input(folder, text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input.tglf").write_text(text)


prof = Profile("d3d_profile")
rng = np.random.default_rng(SEED)
rows, database = [], {}

for k in range(N_CASES):
    i = k % len(prof.names)
    radius, r_over_a = prof.names[i], prof.r[i]
    text = prof.base_input(r_over_a)
    base = prof.base_values(r_over_a)

    f = {
        "f_Te": rng.uniform(0.6, 1.4),
        "f_Ti": rng.uniform(0.6, 1.4),
        "f_n": rng.uniform(0.6, 1.4),
        "f_tau": rng.uniform(0.75, 1.25),
        "f_nu": 10 ** rng.uniform(np.log10(0.5), np.log10(2.0)),
    }
    new = {
        "RLTS_1": f["f_Te"] * base["RLTS_1"],
        "RLTS_2": f["f_Ti"] * base["RLTS_2"],
        "RLNS_1": f["f_n"] * base["RLNS_1"],
        "RLNS_2": f["f_n"] * base["RLNS_1"],
        "TAUS_2": f["f_tau"] * base["TAUS_2"],
        "XNUE": f["f_nu"] * base["XNUE"],
    }
    text = set_values(text, new)

    case = f"c{k + 1:04d}"
    write_input(OUT / "data" / case / "tglf_sat2", text)
    database[case] = text
    written = read_values(text)
    rows.append({"case": case, "radius": radius, "r_over_a": r_over_a, **f, **{name: written[name] for name in VARIED}})

pd.DataFrame(rows).to_csv(OUT / "cases.csv", index=False)
print(f"database: {N_CASES} cases in {OUT / 'data'}")

profile = dict(zip(prof.names, prof.texts))
every_10th = {case: database[case] for case in list(database)[9::10]}
jobs = [(f"sweep_n{n:02d}", profile, {"NBASIS_MAX": n, "NBASIS_MIN": n}) for n in SWEEP]
jobs += [("scan_profile", profile, SCAN_SETTING), ("scan_db", every_10th, SCAN_SETTING)]
for setting, cases, values in jobs:
    for case, text in cases.items():
        write_input(STUDY / setting / case / "tglf_sat2", set_values(text, values))
    print(f"{STUDY / setting}: {len(cases)} cases")
