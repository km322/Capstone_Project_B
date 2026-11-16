#!/usr/bin/env python
"""
Make the TGLF cases that Tasks 5-7 still need, for a Mac mini run.

    python task5/ketan/make_test_cases.py

Writes task5/ketan/mac_mini_tests/<set>/data/cNNNN/tglf_sat2/input.tglf and <set>/cases.csv (both gitignored);
run_tglf.py runs them. Needs only numpy and pandas, so it runs in the gacode env.

    test_varied   Part A: the brief's varied test set. Each of the 12 test radii in d3d_profile_test with the
                  Task 4 recipe and ranges, new seed. Never train on these.
    second        Part C: the second discharge's 13 radii exactly as given (its TGLF answers).
    answers_check The 13 profile radii and 12 test radii exactly as given, to check this TGLF against both
                  answer files (cases c0001 - c0013 and c0014 - c0025).
    second_varied Part C: the Task 4 recipe around the second discharge's own 13 radii (a varied test set for it).
    nbasis_check  Part B: the same Task 4-recipe inputs at NBASIS 12 / 12 and at 16 / 16 (cases c0001 - c0390
                  and c0391 - c0780), to measure how much TGLF's own numerical settings move the fluxes here.
    nbasis_default  Part B: nbasis_check's c0001 - c0390 inputs again at TGLF's default NBASIS 4 / 2 (same case
                  numbers), to measure how much the default resolution moves the fluxes against 12 / 12.
    wide          Part C: the 13 database radii with ranges widened to cover the second discharge.
    wide_qs       Part C: as wide, and q and shear varied too (Q_PRIME_LOC = s * (q / r)^2).

Sizes are options (see --help). Raising one keeps every existing case and only appends new ones.
Every case is checked before anything is written. Inputs that already exist are left alone (rerunning is safe),
but the script stops if one differs from what the recipe gives.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
PROFILE_DIR = DATA / "task4_d3d" / "d3d_profile"
TEST_DIR = DATA / "d3d_profile_test"
SECOND_DIR = DATA / "d3d_profile_second"
OUT = Path(__file__).resolve().parent / "mac_mini_tests"
NBASIS_CHECK = [(16, 16)]
NBASIS_DEFAULT = (4, 2)
SEEDS = {"test_varied": 200184101, "wide": 200184102, "wide_qs": 200184103, "second_varied": 200184104, "nbasis_check": 200184105}
RECIPE = {"f_Te": (0.6, 1.4), "f_Ti": (0.6, 1.4), "f_n": (0.6, 1.4), "f_tau": (0.75, 1.25), "f_nu": (0.5, 2.0)}
WIDE = {"f_Te": (0.4, 1.4), "f_Ti": (0.5, 1.4), "f_n": (0.03, 1.4), "f_tau": (0.75, 1.4), "f_nu": (0.5, 3.0)}
QS = {"f_q": (0.6, 1.2), "f_s": (0.4, 2.5)}
LOG_UNIFORM = {"f_nu", "f_n", "f_s"}
CHANGED = {"RLTS_1", "RLTS_2", "RLNS_1", "RLNS_2", "TAUS_2", "XNUE", "Q_LOC", "Q_PRIME_LOC"}


def base_inputs(folder):
    """{radius name: input.tglf text} for every rXXX folder."""
    return {r.name: (r / "tglf_sat2" / "input.tglf").read_text() for r in sorted(Path(folder).glob("r*")) if r.is_dir()}


def set_values(text, values):
    """input.tglf text with the 'KEY = value' lines of the given keys replaced."""
    lines, seen = text.splitlines(), set()
    for i, line in enumerate(lines):
        key = line.split(" = ", 1)[0].strip()
        if " = " in line and key in values:
            lines[i] = f"{key} = {values[key]:.6g}"
            seen.add(key)
    if seen != set(values):
        raise SystemExit(f"not in input.tglf: {sorted(set(values) - seen)}")
    return "\n".join(lines) + "\n"


def parse(text):
    """Every numeric 'KEY = value' line of input.tglf text."""
    values = {}
    for line in text.splitlines():
        if " = " in line:
            key, value = (part.strip() for part in line.split(" = ", 1))
            try:
                values[key] = float(value)
            except ValueError:
                pass
    return values


def draw(rng, ranges):
    """One factor per range, uniform or uniform in log10."""
    return {k: 10 ** rng.uniform(np.log10(lo), np.log10(hi)) if k in LOG_UNIFORM else rng.uniform(lo, hi)
            for k, (lo, hi) in ranges.items()}


def shear(v):
    return v["Q_PRIME_LOC"] * (v["RMIN_LOC"] / v["Q_LOC"]) ** 2


def vary(text, f):
    """Apply the factors to one base input, Task 4 recipe plus q and shear when given."""
    b = parse(text)
    new = {"RLTS_1": f["f_Te"] * b["RLTS_1"], "RLTS_2": f["f_Ti"] * b["RLTS_2"], "RLNS_1": f["f_n"] * b["RLNS_1"],
           "RLNS_2": f["f_n"] * b["RLNS_1"], "TAUS_2": f["f_tau"] * b["TAUS_2"], "XNUE": f["f_nu"] * b["XNUE"]}
    if "f_q" in f:
        q, s = f["f_q"] * b["Q_LOC"], f["f_s"] * shear(b)
        new.update({"Q_LOC": q, "Q_PRIME_LOC": s * (q / b["RMIN_LOC"]) ** 2})
    return set_values(text, new)


def check(text, base_text, f, ranges, nbasis=(12, 12)):
    """Raise if a case changed anything outside the recipe or breaks a physical limit."""
    new, ref = parse(text), parse(base_text)
    changed = {k for k in ref if new[k] != ref[k]} - {"NBASIS_MAX", "NBASIS_MIN"}
    problems = []
    if new.keys() != ref.keys() or not changed <= CHANGED:
        problems.append(f"unexpected inputs changed: {sorted(changed - CHANGED)}")
    if not all(lo <= f[k] <= hi for k, (lo, hi) in ranges.items()):
        problems.append("factor out of range")
    if new["RLNS_1"] != new["RLNS_2"]:
        problems.append("not quasineutral")
    if not all(new[k] > 0 for k in ["RLTS_1", "RLTS_2", "RLNS_1", "TAUS_2", "XNUE", "Q_LOC", "Q_PRIME_LOC"]):
        problems.append("non-positive input")
    if "f_s" in f and not np.isclose(shear(new), f["f_s"] * shear(ref), rtol=1e-4):
        problems.append("shear not as drawn")
    if (new["NBASIS_MAX"], new["NBASIS_MIN"]) != nbasis:
        problems.append(f"NBASIS is not {nbasis[0]} / {nbasis[1]}")
    if problems:
        raise SystemExit("recipe check failed: " + "; ".join(problems))


def make_set(name, bases, n_per_radius, ranges):
    """Cases going through the radii in turn, n_per_radius at each; factors all 1 when ranges is empty."""
    rng = np.random.default_rng(SEEDS.get(name, 0))
    names = list(bases)
    cases, rows = {}, []
    for k in range(n_per_radius * len(names)):
        radius = names[k % len(names)]
        f = {**{key: 1.0 for key in RECIPE}, **draw(rng, ranges)}
        text = vary(bases[radius], f) if ranges else bases[radius]
        if ranges:
            check(text, bases[radius], f, ranges)
        case = f"c{k + 1:04d}"
        cases[case] = text
        v = parse(text)
        rows.append({"case": case, "radius": radius, "r_over_a": v["RMIN_LOC"], **f,
                     **{key: v[key] for key in sorted(CHANGED)}, "SHEAR": shear(v)})
    return cases, pd.DataFrame(rows)


def make_nbasis_set(bases, n_per_radius):
    """Task 4-recipe cases at NBASIS 12 / 12, then the same inputs again at each setting in NBASIS_CHECK."""
    cases, table = make_set("nbasis_check", bases, n_per_radius, RECIPE)
    n, first = len(cases), list(cases.values())
    tables = [table.assign(NBASIS_MAX=12, NBASIS_MIN=12)]
    for j, (nmax, nmin) in enumerate(NBASIS_CHECK, 1):
        names = [f"c{j * n + k + 1:04d}" for k in range(n)]
        for k, (name, text) in enumerate(zip(names, first)):
            again = set_values(text, {"NBASIS_MAX": nmax, "NBASIS_MIN": nmin})
            check(again, bases[table.loc[k, "radius"]], table.loc[k, list(RECIPE)].to_dict(), RECIPE, (nmax, nmin))
            cases[name] = again
        tables.append(table.assign(NBASIS_MAX=nmax, NBASIS_MIN=nmin, case=names))
    return cases, pd.concat(tables, ignore_index=True)


def make_default_set(bases, n_per_radius):
    """nbasis_check's NBASIS 12 / 12 inputs with only NBASIS changed to TGLF's default, same case numbers."""
    cases, table = make_set("nbasis_check", bases, n_per_radius, RECIPE)
    nmax, nmin = NBASIS_DEFAULT
    for k, (name, text) in enumerate(list(cases.items())):
        cases[name] = set_values(text, {"NBASIS_MAX": nmax, "NBASIS_MIN": nmin})
        check(cases[name], bases[table.loc[k, "radius"]], table.loc[k, list(RECIPE)].to_dict(), RECIPE, NBASIS_DEFAULT)
    return cases, table.assign(NBASIS_MAX=nmax, NBASIS_MIN=nmin)


def write_set(name, cases, table):
    folder = OUT / name
    written = kept = 0
    for case, text in cases.items():
        path = folder / "data" / case / "tglf_sat2" / "input.tglf"
        if path.is_file():
            if path.read_text() != text:
                raise SystemExit(f"{path} exists and differs from the recipe; not overwriting it")
            kept += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written += 1
    table.to_csv(folder / "cases.csv", index=False)
    print(f"{name:12s} {len(cases):5d} cases at {table['radius'].nunique()} radii: {written} written, {kept} already there")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-test", type=int, default=100, help="cases per test radius (default 100, brief: 20+)")
    ap.add_argument("--n-second", type=int, default=40, help="cases per second-discharge radius, second_varied (default 40)")
    ap.add_argument("--n-nbasis", type=int, default=30, help="input sets per radius for nbasis_check, each run at 12 / 12 and 16 / 16, and again at 4 / 2 in nbasis_default (default 30)")
    ap.add_argument("--n-wide", type=int, default=400, help="cases per database radius, wide set (default 400)")
    ap.add_argument("--n-qs", type=int, default=600, help="cases per database radius, wide + q and shear set (default 600)")
    args = ap.parse_args()
    missing = [str(d) for d in (PROFILE_DIR, TEST_DIR, SECOND_DIR) if not any(d.glob("r*/tglf_sat2/input.tglf"))]
    if missing:
        raise SystemExit("no rXXX/tglf_sat2/input.tglf in: " + ", ".join(missing) + "\nunpack task4_d3d.tar, d3d_profile_test.tar and "
                         "d3d_profile_193870.tar into data/ first")
    OUT.mkdir(exist_ok=True)
    profile = base_inputs(PROFILE_DIR)
    second = base_inputs(SECOND_DIR)
    sets = {
        "second": lambda: make_set("second", second, 1, {}),
        "test_varied": lambda: make_set("test_varied", base_inputs(TEST_DIR), args.n_test, RECIPE),
        "second_varied": lambda: make_set("second_varied", second, args.n_second, RECIPE),
        "nbasis_check": lambda: make_nbasis_set(profile, args.n_nbasis),
        "nbasis_default": lambda: make_default_set(profile, args.n_nbasis),
        "wide": lambda: make_set("wide", profile, args.n_wide, WIDE),
        "wide_qs": lambda: make_set("wide_qs", profile, args.n_qs, {**WIDE, **QS}),
        "answers_check": lambda: make_set("answers_check", {**profile, **base_inputs(TEST_DIR)}, 1, {}),
    }
    total = 0
    for name, make in sets.items():
        cases, table = make()
        write_set(name, cases, table)
        total += len(cases)
    print(f"{total} cases in {OUT}")


if __name__ == "__main__":
    main()
