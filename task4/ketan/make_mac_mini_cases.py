#!/usr/bin/env python
"""
Make the 10,000 extra DIII-D TGLF cases for the overnight Mac mini run.

    python task4/ketan/make_mac_mini_cases.py

Same recipe and seed as make_cases.py (seed 200184100). The random stream is continued:
make_cases.py used draws 1 - 3000, these are draws 3001 - 13000, so no case repeats an
existing one. NBASIS_MAX = NBASIS_MIN = 12, as in the team database and every answers file
(an earlier run at NBASIS 24 is kept in d3d_macmini_200184100_n24/ as a resolution check).

Writes task4/ketan/d3d_macmini_200184100/data/cNNNNN/tglf_sat2/input.tglf and cases.csv
(same layout as task4/jaden/d3d_mydb_<seed>/; the data/ case folders are gitignored).
Every case is checked before anything is written. Inputs that already exist are left alone
(rerunning is safe), but the script stops if one differs from what the recipe gives.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TASK4 = REPO / "data" / "task4_d3d"
sys.path.insert(0, str(TASK4 / "tools"))
from d3d_profile import Profile, read_values, set_values

SEED = 200184100
N_DONE = 3000
N_NEW = 10000
NBASIS = 12
OUT = REPO / "task4" / "ketan" / f"d3d_macmini_{SEED}"
VARIED = ["RLTS_1", "RLTS_2", "RLNS_1", "RLNS_2", "TAUS_2", "XNUE"]
FACTOR_RANGES = {"f_Te": (0.6, 1.4), "f_Ti": (0.6, 1.4), "f_n": (0.6, 1.4), "f_tau": (0.75, 1.25), "f_nu": (0.5, 2.0)}


def draw_factors(rng):
    """The five random factors of one case, in the same order as make_cases.py."""
    return {
        "f_Te": rng.uniform(0.6, 1.4),
        "f_Ti": rng.uniform(0.6, 1.4),
        "f_n": rng.uniform(0.6, 1.4),
        "f_tau": rng.uniform(0.75, 1.25),
        "f_nu": 10 ** rng.uniform(np.log10(0.5), np.log10(2.0)),
    }


def check_case(text, base_text, f):
    """Raise if a case breaks the recipe or a physical limit."""
    new, ref = read_values(text), read_values(base_text)
    changed = {k for k in ref if new[k] != ref[k]}
    problems = []
    if new.keys() != ref.keys() or not changed <= set(VARIED) | {"NBASIS_MAX", "NBASIS_MIN"}:
        problems.append(f"unexpected inputs changed: {sorted(changed - set(VARIED))}")
    if not all(lo <= f[k] <= hi for k, (lo, hi) in FACTOR_RANGES.items()):
        problems.append("factor out of range")
    if new["RLNS_1"] != new["RLNS_2"] or new["AS_2"] * new["ZS_2"] != new["AS_1"]:
        problems.append("not quasineutral")
    if not (new["TAUS_2"] > 0 and new["XNUE"] > 0 and new["RLTS_1"] > 0 and new["RLTS_2"] > 0 and new["RLNS_1"] > 0):
        problems.append("non-positive temperature ratio, collision frequency or gradient")
    if new["NBASIS_MAX"] != NBASIS or new["NBASIS_MIN"] != NBASIS:
        problems.append("wrong NBASIS")
    if problems:
        raise SystemExit("recipe check failed: " + "; ".join(problems))


def main():
    prof = Profile(TASK4 / "d3d_profile")
    rng = np.random.default_rng(SEED)
    draws = [draw_factors(rng) for _ in range(N_DONE + N_NEW)]

    old = TASK4 / f"d3d_mydb_{SEED}" / "cases.csv"
    if old.is_file():
        done = pd.read_csv(old)
        if not np.allclose(done[list(FACTOR_RANGES)].to_numpy(), pd.DataFrame(draws[:N_DONE]).to_numpy()):
            raise SystemExit(f"draws 1 - {N_DONE} do not match {old}; the random stream is not the one make_cases.py used")
        print(f"draws 1 - {N_DONE} match {old.relative_to(REPO)}")

    rows, texts = [], {}
    for k in range(N_DONE, N_DONE + N_NEW):
        i = k % len(prof.names)
        radius, r_over_a = prof.names[i], prof.r[i]
        base_text = prof.base_input(r_over_a)
        base = prof.base_values(r_over_a)
        f = draws[k]
        new = {
            "RLTS_1": f["f_Te"] * base["RLTS_1"],
            "RLTS_2": f["f_Ti"] * base["RLTS_2"],
            "RLNS_1": f["f_n"] * base["RLNS_1"],
            "RLNS_2": f["f_n"] * base["RLNS_1"],
            "TAUS_2": f["f_tau"] * base["TAUS_2"],
            "XNUE": f["f_nu"] * base["XNUE"],
            "NBASIS_MAX": NBASIS,
            "NBASIS_MIN": NBASIS,
        }
        text = set_values(base_text, new)
        check_case(text, base_text, f)
        case = f"c{k + 1:05d}"
        texts[case] = text
        written = read_values(text)
        rows.append({"case": case, "radius": radius, "r_over_a": r_over_a, **f, **{name: written[name] for name in VARIED}})

    written, kept = 0, 0
    for case, text in texts.items():
        path = OUT / "data" / case / "tglf_sat2" / "input.tglf"
        if path.is_file():
            if path.read_text() != text:
                raise SystemExit(f"{path} exists and differs from the recipe; not overwriting it")
            kept += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written += 1
    pd.DataFrame(rows).to_csv(OUT / "cases.csv", index=False)
    per_radius = pd.DataFrame(rows)["radius"].value_counts()
    print(f"{N_NEW} cases (c{N_DONE + 1:05d} - c{N_DONE + N_NEW:05d}) pass the checks, NBASIS {NBASIS}, "
          f"{per_radius.min()} to {per_radius.max()} per radius: {written} written, {kept} already there")
    print(f"in {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
