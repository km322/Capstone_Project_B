#!/usr/bin/env python
"""Rebuild the small committed sample in test/testdata/ from the full data (run `python run.py data` first).

    python test/make_testdata.py

raw/     a few TGLF run folders of every mentor dataset (only input.tglf.gen and out.tglf.gbflux), so `run.py test`
         exercises the parser
tables/  random rows of the three team databases (every small set whole), so every task runs in seconds
"""

import shutil
from pathlib import Path

import pandas as pd

Q1 = Path(__file__).resolve().parents[1]
RAW, PROCESSED = Q1 / "data" / "raw", Q1 / "data" / "processed"
OUT = Q1 / "test" / "testdata"
FILES = ["input.tglf.gen", "out.tglf.gbflux"]
SEED = 0


def copy_cases(src, dst, n):
    for case in sorted(p for p in src.iterdir() if (p / "tglf_sat2").is_dir())[:n]:
        (dst / case.name / "tglf_sat2").mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copyfile(case / "tglf_sat2" / f, dst / case.name / "tglf_sat2" / f)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    raw = OUT / "raw"
    copy_cases(RAW / "scan_db" / "data", raw / "scan_db" / "data", 400)
    copy_cases(RAW / "SAT3_dataset" / "data", raw / "SAT3_dataset" / "data", 43)
    for ood in sorted((RAW / "scan_db_outside").iterdir()):
        if ood.is_dir():
            copy_cases(ood / "data", raw / "scan_db_outside" / ood.name / "data", 6)
    copy_cases(RAW / "data_d3d", raw / "data_d3d", 1)
    copy_cases(RAW / "data_d3d" / "d3d_uq" / "data", raw / "data_d3d" / "d3d_uq" / "data", 40)
    profile = raw / "task4_d3d" / "d3d_profile"
    profile.mkdir(parents=True)
    shutil.copyfile(RAW / "task4_d3d" / "d3d_profile" / "d3d_profile_answers.dat", profile / "d3d_profile_answers.dat")

    tables = OUT / "tables"
    tables.mkdir(parents=True)
    team = pd.read_csv(PROCESSED / "team_d3d.csv")
    team.groupby("radius", group_keys=False).sample(120, random_state=SEED).to_csv(tables / "team_d3d.csv", index=False)
    pd.read_csv(PROCESSED / "team_a_d3d.csv").sample(200, random_state=SEED).to_csv(tables / "team_a_d3d.csv", index=False)
    db = pd.read_csv(PROCESSED / "group_b_database.csv", low_memory=False)
    keep = [db[db["set"].isin(["answers_check", "second", "nbasis_check"])]]
    keep += [db[db["set"] == s].sample(min(300, (db["set"] == s).sum()), random_state=SEED)
             for s in ["test_varied", "second_varied", "wide", "wide_qs", "general"]]
    pd.concat(keep).to_csv(tables / "group_b_database.csv", index=False)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"wrote {OUT} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
