#!/usr/bin/env python
"""
Make the inputs of the 1M TGLF campaign: 1,000,000 TGLF runs for a general TGLF surrogate.

    python database/make_tglf1m.py               # write and check all 100 plan chunks
    python database/make_tglf1m.py --chunks 1    # only chunk 0 (10,000 runs)
    python database/make_tglf1m.py --first-chunk 100    # the held-out chunks: validation 100 - 124, test 125 - 149 (cases c1000001 on)
    python database/make_tglf1m.py --coverage    # also check that every input we have run before lies inside WIDE
    python database/make_tglf1m.py --replan      # rewrite the plans of chunks WIDEN_FROM on that have no results yet
    python database/make_tglf1m.py --first-chunk 200    # the gap chunks 200 - 219 (cases c2000001 on), only in WIDE - BOX

Every run draws all of its inputs at once, TGLF's resolution and model switches included, so a surrogate can learn how
each one moves the fluxes. The plan is cut into chunks of 10,000 runs, and each chunk is its own Latin hypercube
(seed SEED, chunk), so every chunk, and any set of finished chunks, covers the whole box evenly.

Chunks WIDEN_FROM on draw from WIDE, which is BOX with S_KAPPA_LOC, S_DELTA_LOC and XNUE widened so the 2-species
CGYRO runs we were given (data/ns2.jsonl: the shaped F90h and Z90h scans, the collisional Kumar_PI3 runs) fall inside;
earlier chunks keep BOX, so their plans and results stay as they are. The GAP_CHUNKS chunks from GAP_FIRST fill the part
of WIDE that BOX leaves out (S_KAPPA_LOC above 0.6, S_DELTA_LOC above 1 or XNUE above 3), which the BOX chunks never
reached, so the whole of WIDE ends up covered about evenly: each is a Latin hypercube over WIDE with only its runs in
that part kept. The held-out chunks (VAL_CHUNKS from VAL_FIRST for validation, then TEST_CHUNKS from TEST_FIRST for
test) are new Latin hypercubes over all of WIDE, never to be used for training; split_of(k) names a chunk's split.

    plasma and geometry  BOX or WIDE: uniform, or log-uniform for the inputs in LOG; SHEAR sets Q_PRIME_LOC = s (q / r)^2
    species              NS = 2 (electrons, main ion) or 3 (plus a light impurity, ZS_3 = MASS_3 = Z from 4 to 10);
                         AS_2 and AS_3 follow from ZEFF and quasineutrality, RLNS_1 from the ion density gradients;
                         all ions share one temperature (TAUS, RLTS); NS = 3 runs have ZEFF 1.05 - 3 (an impurity
                         density of at least 5.6e-4 n_e), NS = 2 runs ZEFF = 1
    rotation             VPAR and VPAR_SHEAR the same for every species (as TGYRO sets them); VEXB_SHEAR drawn on its own
    pressure gradient    P_PRIME_LOC from BETAE and the gradients, as TGYRO computes it
    resolution           NBASIS 4 / 2 (TGLF's default) or 12 / 12 (half each; the mentors ruled out other settings);
                         NXGRID 32 as in every input we were given, NKY left at TGLF's default 12 (no source says
                         other values make TGLF more accurate)
    model                SAT_RULE 2 or 3; USE_BPAR F or T
    fixed                every other input, as in the DIII-D inputs we were given (FIXED)

Writes database/tglf1m/plan/chunk_NNN.csv (gitignored): one row per run with every input that varies. Every row is
checked before anything is written (box, quasineutrality, Zeff, nested flux surfaces, the input.tglf text reading back
the same values). A chunk that already exists is left alone, but the script stops if it differs from the design, unless
--replan is given and the chunk is WIDEN_FROM or later and has no results or failed runs in RESULTS yet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
PLAN = REPO / "database" / "tglf1m" / "plan"
RESULTS = REPO / "database" / "tglf1m" / "results"
SEED = 200184200
N_RUNS = 1_000_000
CHUNK = 10_000

BOX = {
    "RMIN_LOC": (0.1, 0.9), "RMAJ_LOC": (2.5, 4.5), "Q_LOC": (0.9, 6.0), "SHEAR": (-0.5, 5.5),
    "KAPPA_LOC": (1.0, 2.1), "S_KAPPA_LOC": (-0.1, 0.6), "DELTA_LOC": (-0.6, 0.6), "S_DELTA_LOC": (-1.0, 1.0),
    "ZETA_LOC": (-0.15, 0.15), "S_ZETA_LOC": (-0.3, 0.3), "DRMAJDX_LOC": (-0.6, 0.05),
    "RLTS_1": (0.0, 9.0), "RLTS_2": (0.0, 8.0), "RLNS_2": (-0.5, 4.0), "RLNS_3": (-2.0, 5.0),
    "TAUS_2": (0.3, 3.0), "XNUE": (1e-3, 3.0), "BETAE": (1e-4, 1e-2), "MASS_2": (0.5, 1.5),
    "ZEFF": (1.05, 3.0), "ZS_3": (4.0, 10.0),
    "VPAR_1": (-0.3, 0.5), "VPAR_SHEAR_1": (-1.0, 2.0), "VEXB_SHEAR": (-0.2, 0.5),
}
WIDEN_FROM = 42
WIDE = {**BOX, "S_KAPPA_LOC": (-0.1, 0.75), "S_DELTA_LOC": (-1.0, 1.3), "XNUE": (1e-3, 10.0)}
GAP_FIRST = 200
GAP_CHUNKS = 20
VAL_FIRST = 100
VAL_CHUNKS = 25
TEST_FIRST = 125
TEST_CHUNKS = 25
LOG = {"Q_LOC", "TAUS_2", "XNUE", "BETAE"}
GEOMETRY = ["KAPPA_LOC", "S_KAPPA_LOC", "DELTA_LOC", "S_DELTA_LOC", "ZETA_LOC", "S_ZETA_LOC", "DRMAJDX_LOC"]
P_NS3 = 0.5
NBASIS = [(4, 2), (12, 12)]
SAT_RULE = [2, 3]
USE_BPAR = ["F", "T"]
SWITCHES = ["ns", "nbasis", "sat_rule", "use_bpar"]

FIXED = {"USE_TRANSPORT_MODEL": "T", "GEOMETRY_FLAG": "1", "USE_BPER": "T", "KYGRID_MODEL": "1", "ADIABATIC_ELEC": "F",
         "NXGRID": "32", "USE_MHD_RULE": "F", "ZS_1": "-1", "MASS_1": "0.0002724486", "TAUS_1": "1.0", "AS_1": "1.0", "ZS_2": "1",
         "ZMAJ_LOC": "0.0", "KX0_LOC": "0.0", "THETA_TRAPPED": "0.7"}
TEMPLATE = DATA / "task4_d3d" / "d3d_profile" / "r050" / "tglf_sat2" / "input.tglf"
SPECIES_KEYS = ["ZS", "MASS", "RLNS", "RLTS", "TAUS", "AS", "VPAR", "VPAR_SHEAR"]
KEYS = (["USE_TRANSPORT_MODEL", "NS", "GEOMETRY_FLAG", "USE_BPER", "USE_BPAR", "KYGRID_MODEL", "SAT_RULE",
         "ADIABATIC_ELEC", "BETAE", "XNUE", "ZEFF", "NBASIS_MAX", "NBASIS_MIN", "NXGRID", "USE_MHD_RULE"]
        + [f"{k}_{s}" for s in (1, 2, 3) for k in SPECIES_KEYS]
        + ["RMIN_LOC", "RMAJ_LOC", "ZMAJ_LOC", "KX0_LOC", "Q_LOC", "Q_PRIME_LOC", "KAPPA_LOC", "S_KAPPA_LOC",
           "DELTA_LOC", "S_DELTA_LOC", "ZETA_LOC", "S_ZETA_LOC", "DRMAJDX_LOC", "P_PRIME_LOC", "THETA_TRAPPED",
           "VEXB_SHEAR"])
INTEGER = {"NS", "SAT_RULE", "NBASIS_MAX", "NBASIS_MIN"}
VARIED = [k for k in KEYS if k not in FIXED]
PLAN_COLUMNS = ["case"] + VARIED + ["SHEAR"]


def latin_hypercube(rng, n, d):
    """n points in [0, 1)^d with exactly one point in each of n equal slices of every axis."""
    return (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n


def box_of(k):
    """The box chunk k draws from: BOX before WIDEN_FROM, WIDE from it on."""
    return WIDE if k >= WIDEN_FROM else BOX


def is_gap(k):
    return GAP_FIRST <= k < GAP_FIRST + GAP_CHUNKS


def split_of(k):
    """The split chunk k belongs to: validation, test, or train (the 1M and the gap chunks)."""
    if VAL_FIRST <= k < VAL_FIRST + VAL_CHUNKS:
        return "validation"
    if TEST_FIRST <= k < TEST_FIRST + TEST_CHUNKS:
        return "test"
    return "train"


def in_gap(t):
    """True for the runs in WIDE that BOX leaves out."""
    return np.logical_or.reduce([t[key] > BOX[key][1] for key in WIDE if WIDE[key] != BOX[key]])


def scale(key, u, box):
    lo, hi = box[key]
    return lo * (hi / lo) ** u if key in LOG else lo + (hi - lo) * u


def round6(values):
    """Each value as it reads back from input.tglf, which keeps 6 significant digits."""
    return np.array([float(f"{v:.6g}") for v in values])


def miller_jacobian_min(t):
    """Smallest Miller Jacobian dR/dr dZ/dtheta - dR/dtheta dZ/dr over theta, divided by kappa r (TGLF's Miller shape,
    squareness included); it must stay > 0 for nested flux surfaces."""
    th = np.linspace(0, 2 * np.pi, 721)[None, :]
    col = {k: t[k].to_numpy()[:, None] for k in GEOMETRY}
    x = np.arcsin(col["DELTA_LOC"])
    a, b = th + x * np.sin(th), th + col["ZETA_LOC"] * np.sin(2 * th)
    dr_dr = col["DRMAJDX_LOC"] + np.cos(a) - np.sin(a) * np.sin(th) * col["S_DELTA_LOC"] / np.cos(x)
    dz_dr = (1 + col["S_KAPPA_LOC"]) * np.sin(b) + col["S_ZETA_LOC"] * np.cos(b) * np.sin(2 * th)
    jac = dr_dr * np.cos(b) * (1 + 2 * col["ZETA_LOC"] * np.cos(2 * th)) + np.sin(a) * (1 + x * np.cos(th)) * dz_dr
    return jac.min(axis=1)


def p_prime(t):
    """P_PRIME_LOC = (q a^2 / r B^2) dp/dr = -(q / (r/a)) (BETAE / 8 pi) sum_s AS_s TAUS_s (RLNS_s + RLTS_s)."""
    total = 1.0 * (t["RLNS_1"] + t["RLTS_1"])
    for s in (2, 3):
        total = total + (t[f"AS_{s}"] * t[f"TAUS_{s}"] * (t[f"RLNS_{s}"] + t[f"RLTS_{s}"])).fillna(0.0)
    return -(t["Q_LOC"] / t["RMIN_LOC"]) * t["BETAE"] / (8 * np.pi) * total


def draw_chunk(k):
    """The 10,000 runs of chunk k, every value rounded to what input.tglf keeps."""
    rng = np.random.default_rng([SEED, k])
    box = box_of(k)
    names = list(box) + SWITCHES
    gap = is_gap(k)
    u = pd.DataFrame(latin_hypercube(rng, 4 * CHUNK if gap else CHUNK, len(names)), columns=names)
    t = pd.DataFrame({key: round6(scale(key, u[key], box)) for key in box})
    if gap:
        keep = np.flatnonzero(in_gap(t))[:CHUNK]
        if len(keep) < CHUNK:
            raise SystemExit(f"chunk {k}: only {len(keep)} draws in the gap")
        u, t = u.iloc[keep].reset_index(drop=True), t.iloc[keep].reset_index(drop=True)

    bad = (miller_jacobian_min(t) <= 0) | (gap & ~in_gap(t))
    redrawn = int(bad.sum())
    while bad.any():
        for key in GEOMETRY:
            t.loc[bad, key] = round6(scale(key, rng.random(int(bad.sum())), box))
        bad = (miller_jacobian_min(t) <= 0) | (gap & ~in_gap(t))

    t["NS"] = np.where(u["ns"] < P_NS3, 3, 2)
    pick = np.array(NBASIS)[np.floor(u["nbasis"] * len(NBASIS)).astype(int)]
    t["NBASIS_MAX"], t["NBASIS_MIN"] = pick[:, 0], pick[:, 1]
    for key, column, choices in [("SAT_RULE", "sat_rule", SAT_RULE), ("USE_BPAR", "use_bpar", USE_BPAR)]:
        t[key] = np.array(choices)[np.floor(u[column] * len(choices)).astype(int)]

    three = t["NS"] == 3
    z = t["ZS_3"]
    t["ZEFF"] = np.where(three, t["ZEFF"], 1.0)
    t["AS_3"] = np.where(three, round6((t["ZEFF"] - 1) / (z * (z - 1))), np.nan)
    t["AS_2"] = np.where(three, round6(1 - z * t["AS_3"]), 1.0)
    t["RLNS_1"] = round6(t["AS_2"] * t["RLNS_2"] + (z * t["AS_3"] * t["RLNS_3"]).fillna(0.0))
    for key in ["ZS_3", "RLNS_3"]:
        t[key] = t[key].where(three)
    t["MASS_3"], t["TAUS_3"], t["RLTS_3"] = t["ZS_3"], t["TAUS_2"].where(three), t["RLTS_2"].where(three)
    for s in (2, 3):
        t[f"VPAR_{s}"] = t["VPAR_1"].where(three | (s == 2))
        t[f"VPAR_SHEAR_{s}"] = t["VPAR_SHEAR_1"].where(three | (s == 2))
    t["Q_PRIME_LOC"] = round6(t["SHEAR"] * (t["Q_LOC"] / t["RMIN_LOC"]) ** 2)
    t["P_PRIME_LOC"] = round6(p_prime(t))
    t.insert(0, "case", [f"c{k * CHUNK + i + 1:07d}" for i in range(CHUNK)])
    return t[PLAN_COLUMNS], redrawn


def value_text(key, value):
    if isinstance(value, str):
        return value
    return str(int(value)) if key in INTEGER else f"{value:.6g}"


def input_text(row):
    """The input.tglf of one plan row: FIXED and the row's values, in KEYS order (no species 3 when NS = 2)."""
    lines = []
    for key in KEYS:
        if key.endswith("_3") and row["NS"] == 2:
            continue
        lines.append(f"{key} = {value_text(key, FIXED[key] if key in FIXED else row[key])}")
    return "\n".join(lines) + "\n"


def read_input_text(text):
    values = {}
    for line in text.splitlines():
        key, value = (part.strip() for part in line.split(" = ", 1))
        try:
            values[key] = float(value)
        except ValueError:
            values[key] = value
    return values


def check_chunk(t, box, gap=False):
    """Raise if any run breaks the design (box: the chunk's BOX or WIDE; gap: every run must be in WIDE - BOX);
    returns the number of runs checked."""
    problems = []
    if gap and not in_gap(t).all():
        problems.append(f"{int((~in_gap(t)).sum())} runs of a gap chunk are inside BOX")
    three = t["NS"] == 3
    for key, (lo, hi) in box.items():
        v, tol = t[key][three] if key in ("ZEFF", "ZS_3", "RLNS_3") else t[key], 1e-5 * (abs(lo) + abs(hi))
        if ((v < lo - tol) | (v > hi + tol)).any():
            problems.append(f"{key} outside {lo} - {hi}")
    charge = t["AS_2"] + (t["ZS_3"] * t["AS_3"]).fillna(0)
    zeff = t["AS_2"] + (t["ZS_3"] ** 2 * t["AS_3"]).fillna(0)
    gradient = t["AS_2"] * t["RLNS_2"] + (t["ZS_3"] * t["AS_3"] * t["RLNS_3"]).fillna(0)
    third = t[[c for c in t if c.endswith("_3")]].notna().any(axis=1)
    impurity_differs = ((t["MASS_3"] != t["ZS_3"]) | (t["TAUS_3"] != t["TAUS_2"]) | (t["RLTS_3"] != t["RLTS_2"])
                        | (t["VPAR_3"] != t["VPAR_1"]) | (t["VPAR_SHEAR_3"] != t["VPAR_SHEAR_1"]))
    q_prime = t["SHEAR"] * (t["Q_LOC"] / t["RMIN_LOC"]) ** 2
    bad_nbasis = ~pd.Series(list(zip(t["NBASIS_MAX"], t["NBASIS_MIN"])), index=t.index).isin(NBASIS)
    checks = {
        "not quasineutral": (charge - 1).abs() > 1e-5,
        "density gradients not quasineutral": (gradient - t["RLNS_1"]).abs() > 1e-4,
        "ZEFF does not match the species": (zeff - t["ZEFF"]).abs() > 1e-4,
        "a density is not positive": (t["AS_2"] <= 0) | (three & ~(t["AS_3"] > 0)),
        "NS = 2 run has a third species or ZEFF != 1": ~three & (third | (t["ZEFF"] != 1) | (t["AS_2"] != 1)),
        "impurity mass, temperature or flow differs": three & impurity_differs,
        "ion flow differs from electrons": (t["VPAR_2"] != t["VPAR_1"]) | (t["VPAR_SHEAR_2"] != t["VPAR_SHEAR_1"]),
        "Q_PRIME_LOC != s (q / r)^2": ~np.isclose(t["Q_PRIME_LOC"], q_prime, rtol=1e-5, atol=1e-9),
        "P_PRIME_LOC != the TGYRO formula": ~np.isclose(t["P_PRIME_LOC"], p_prime(t), rtol=1e-5, atol=1e-12),
        "flux surfaces not nested": miller_jacobian_min(t) <= 0,
        "bad NBASIS": bad_nbasis,
        "bad switch": ~t["SAT_RULE"].isin(SAT_RULE) | ~t["USE_BPAR"].isin(USE_BPAR),
    }
    problems += [f"{name}: {int(bad.sum())} runs" for name, bad in checks.items() if bad.any()]
    for _, row in t.iterrows():
        back = read_input_text(input_text(row))
        for key in VARIED:
            if key.endswith("_3") and row["NS"] == 2:
                continue
            if back[key] != row[key]:
                problems.append(f"{row['case']}: {key} reads back as {back[key]}, not {row[key]}")
                break
        if len(problems) > 20:
            break
    if problems:
        raise SystemExit("plan check failed: " + "; ".join(problems))
    return len(t)


def check_fixed():
    """FIXED must be exactly the values of the DIII-D input we were given (skipped if data/ is not here)."""
    if TEMPLATE.is_file():
        given = dict(line.split(" = ", 1) for line in TEMPLATE.read_text().splitlines() if " = " in line)
        differ = {k: (v, given.get(k)) for k, v in FIXED.items() if given.get(k) != v}
        if differ:
            raise SystemExit(f"FIXED differs from {TEMPLATE}: {differ}")


def same_plan(a, b):
    if list(a.columns) != list(b.columns) or len(a) != len(b) or not (a["case"] == b["case"]).all():
        return False
    for col in a.columns[1:]:
        x, y = a[col], b[col]
        if not (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)):
            if not (x.fillna("") == y.fillna("")).all():
                return False
        elif not np.allclose(x, y, rtol=1e-12, atol=0, equal_nan=True):
            return False
    return True


def started(k):
    """True if RESULTS has finished or failed runs of chunk k."""
    return any((RESULTS / f"chunk_{k:03d}{end}").is_file() for end in (".csv", "_failed.csv", "_spectra.npz"))


def write_plan(path, t):
    tmp = path.with_name(path.name + ".tmp")
    t.to_csv(tmp, index=False)
    tmp.replace(path)


def coverage():
    """Every input we have run before (both DIII-D discharges, the SAT3 CGYRO cases, database/) against WIDE."""
    anchors = []
    for folder in [DATA / "task4_d3d" / "d3d_profile", DATA / "d3d_profile_test", DATA / "d3d_profile_second"]:
        anchors += [read_input_text("\n".join(line for line in p.read_text().splitlines() if " = " in line))
                    for p in sorted(folder.glob("*/tglf_sat2/input.tglf"))]
    for p in sorted((DATA / "SAT3_dataset" / "data").glob("*/tglf_sat2/input.tglf.gen")):
        anchors.append(read_input_text("\n".join(f"{name} = {value}" for value, name in
                                                 (line.split() for line in p.read_text().splitlines() if line.strip()))))
    old = pd.DataFrame(anchors)
    db = REPO / "database" / "group_b_tglf_database.csv"
    if db.is_file():
        old = pd.concat([old, pd.read_csv(db, low_memory=False)], ignore_index=True)
    old["SHEAR"] = old["Q_PRIME_LOC"] * (old["RMIN_LOC"] / old["Q_LOC"]) ** 2
    rows = []
    for key, (lo, hi) in WIDE.items():
        if key in ("ZS_3", "RLNS_3") or key not in old:
            continue
        v = old[key].fillna(0.0) if key in ("ZETA_LOC", "S_ZETA_LOC", "VPAR_1", "VPAR_SHEAR_1") else old[key]
        inside = (v >= lo - 1e-9) & (v <= hi + 1e-9) | ((v == 1.0) if key == "ZEFF" else False)
        outside = int((~inside).sum())
        rows.append({"input": key, "box": f"{lo:g} to {hi:g}", "runs so far": f"{v.min():.4g} to {v.max():.4g}", "outside": outside})
    table = pd.DataFrame(rows)
    print(f"coverage: {len(old)} earlier inputs (38 DIII-D radii, 43 SAT3 CGYRO cases, database/) against WIDE")
    print(table.to_string(index=False))
    return int(table["outside"].sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=int,
                    help=f"chunks to make (default {N_RUNS // CHUNK}, {GAP_CHUNKS} from --first-chunk {GAP_FIRST}, "
                         f"{VAL_CHUNKS + TEST_CHUNKS} from --first-chunk {VAL_FIRST})")
    ap.add_argument("--first-chunk", type=int, default=0,
                    help=f"number of the first chunk (default 0; {VAL_FIRST} for validation and test; {GAP_FIRST} for the gap chunks)")
    ap.add_argument("--coverage", action="store_true", help="also check every earlier input against WIDE (needs data/)")
    ap.add_argument("--replan", action="store_true",
                    help=f"rewrite a differing plan of chunk {WIDEN_FROM} or later if RESULTS has nothing for it yet")
    args = ap.parse_args()

    check_fixed()
    PLAN.mkdir(parents=True, exist_ok=True)
    written = kept = replanned = redrawn = 0
    parts = []
    first = args.first_chunk
    if args.chunks is None:
        args.chunks = {GAP_FIRST: GAP_CHUNKS, VAL_FIRST: VAL_CHUNKS + TEST_CHUNKS}.get(first, N_RUNS // CHUNK)
    if not 0 <= first <= 1000 - args.chunks:
        raise SystemExit("chunks are numbered 0 - 999")
    for k in range(first, first + args.chunks):
        t, r = draw_chunk(k)
        check_chunk(t, box_of(k), is_gap(k))
        redrawn += r
        path = PLAN / f"chunk_{k:03d}.csv"
        if path.is_file():
            if same_plan(pd.read_csv(path), t):
                kept += 1
            elif args.replan and k >= WIDEN_FROM and not started(k):
                write_plan(path, t)
                replanned += 1
            else:
                raise SystemExit(f"{path} exists and differs from the design; not overwriting it"
                                 + (" (it has results)" if args.replan and k >= WIDEN_FROM else ""))
        else:
            write_plan(path, t)
            written += 1
        parts.append(t[["NS", "NBASIS_MAX", "NBASIS_MIN", "SAT_RULE", "USE_BPAR"]])
        if (k + 1 - first) % 10 == 0 or k + 1 == first + args.chunks:
            print(f"chunks {first} - {k}: {(k + 1 - first) * CHUNK} runs checked")

    s = pd.concat(parts, ignore_index=True)
    nbasis = s.NBASIS_MAX.astype(str) + " / " + s.NBASIS_MIN.astype(str)
    cost = ((s.NBASIS_MAX / 12.0) ** 3).mean()
    print(f"{len(s)} runs in {args.chunks} chunks ({written} written, {replanned} replanned, {kept} already there) in {PLAN.relative_to(REPO)}; "
          f"{redrawn} geometries redrawn for non-nested flux surfaces")
    print("NS 3:", f"{(s.NS == 3).mean():.1%}", "| NBASIS:", pd.Series(nbasis).value_counts(normalize=True).round(3).to_dict(),
          "| SAT_RULE 3:", f"{(s.SAT_RULE == 3).mean():.1%}", "| USE_BPAR T:", f"{(s.USE_BPAR == 'T').mean():.1%}")
    print(f"mean (NBASIS_MAX / 12)^3 = {cost:.2f}: about {cost:.2f} x the time of a 12 / 12 run before the NS = 3 and "
          "USE_BPAR costs, which the pilot measures")
    if args.coverage and coverage():
        print("ZEFF 1 - 1.05 is left out on purpose: NS = 2 runs have ZEFF = 1 and NS = 3 runs keep an impurity "
              "density of at least 5.6e-4 n_e")


if __name__ == "__main__":
    main()
