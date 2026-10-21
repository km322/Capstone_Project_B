"""SAT3 Task 1 loader: parse TGLF SAT2 inputs/outputs into one table per case.

Usage:  python load_sat3.py path/to/SAT3_dataset/data
Writes: sat3_tglf_table.csv, letter_table.csv, all_varying_params.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "SAT3_dataset/data")

GLOBAL = ["NS", "XNUE", "RMIN_LOC", "DRMAJDX_LOC", "KAPPA_LOC", "Q_LOC", "Q_PRIME_LOC"]
PER_SPECIES = ["MASS", "ZS", "TAUS", "AS", "RLTS", "RLNS"]
FLUX_BLOCKS = ["Gamma", "Q", None, "Pi"]  # block 3 is skipped
ION_BY_MASS = {0.5: "H", 1.0: "D", 1.5: "T"}


def to_num(s):
    """Float if possible (handles Fortran 1.0D-3), else the raw string."""
    try:
        return float(s.replace("D", "E").replace("d", "e"))
    except ValueError:
        return s


def read_gen(path):
    """input.tglf.gen: one 'value NAME' pair per line."""
    params = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        a, b = parts[0], parts[-1]
        if isinstance(to_num(a), float):
            params[b.upper()] = to_num(a)
        elif isinstance(to_num(b), float):
            params[a.upper()] = to_num(b)
        else:
            params[b.upper()] = a
    return params


def species_type(zs, mass):
    if zs < 0:
        return "electron"
    nearest = min(ION_BY_MASS, key=lambda m: abs(m - mass))
    return ION_BY_MASS[nearest]


def parse_case(case_dir):
    row = {"case": case_dir.name}
    letter, _, iso = case_dir.name.partition("_")
    row["letter"], row["isotope_label"] = letter, iso
    issues = []

    tdir = case_dir / "tglf_sat2"
    gen_f, flux_f = tdir / "input.tglf.gen", tdir / "out.tglf.gbflux"
    for f in (gen_f, flux_f):
        if not f.exists():
            issues.append(f"missing {f.name}")
    if issues:
        return row, {}, issues

    gen = read_gen(gen_f)
    ns = int(gen["NS"])
    for k in GLOBAL:
        if k not in gen:
            issues.append(f"missing param {k}")
        row[k] = gen.get(k, np.nan)

    types = {}
    for i in range(1, ns + 1):
        for k in PER_SPECIES:
            key = f"{k}_{i}"
            if key not in gen:
                issues.append(f"missing param {key}")
            row[key] = gen.get(key, np.nan)
        types[i] = species_type(row[f"ZS_{i}"], row[f"MASS_{i}"])
        row[f"species_type_{i}"] = types[i]

    # sanity check: folder letter2 should match the ion mass in the file
    ion_types = [t for t in types.values() if t != "electron"]
    if iso and iso not in ion_types:
        issues.append(f"isotope label {iso} != ion mass {ion_types}")

    flux = np.array(flux_f.read_text().split(), dtype=float)
    if flux.size != 4 * ns:
        issues.append(f"gbflux has {flux.size} numbers, expected {4 * ns}")
        return row, gen, issues

    for name, block in zip(FLUX_BLOCKS, flux.reshape(4, ns)):
        if name is None:
            continue
        for i, v in enumerate(block, start=1):
            row[f"{name}_{i}"] = v
        # convenience totals: all ions vs electrons
        row[f"{name}_i"] = sum(v for i, v in enumerate(block, 1) if types[i] != "electron")
        row[f"{name}_e"] = sum(v for i, v in enumerate(block, 1) if types[i] == "electron")

    return row, gen, issues


def main():
    case_dirs = sorted(d for d in DATA.iterdir() if d.is_dir())
    rows, gens, problems = [], {}, {}
    for d in case_dirs:
        try:
            row, gen, issues = parse_case(d)
        except Exception as e:  # report, don't skip silently
            row, gen, issues = {"case": d.name}, {}, [f"parse error: {e!r}"]
        rows.append(row)
        gens[d.name] = gen
        if issues:
            problems[d.name] = issues
            row["parse_issues"] = "; ".join(issues)

    df = pd.DataFrame(rows)
    print(f"Parsed {len(df)} case folders from {DATA}")
    if problems:
        print("\nPROBLEM CASES:")
        for c, iss in problems.items():
            print(f"  {c}: {'; '.join(iss)}")
    else:
        print("No missing files or parse errors.")

    # ---- Step 2a: which of ALL gen parameters vary across cases? ----
    allgen = pd.DataFrame(gens).T.apply(pd.to_numeric, errors="coerce")
    varying = [c for c in allgen.columns if allgen[c].nunique(dropna=True) > 1]
    Path("all_varying_params.txt").write_text("\n".join(varying) + "\n")
    print(f"\n{len(varying)} input.tglf.gen params vary across cases: {varying}")

    # ---- Step 2b: case -> what it changes vs the most common value ----
    ns_max = int(df["NS"].max())
    input_cols = GLOBAL[1:] + [
        f"{k}_{i}" for i in range(1, ns_max + 1) for k in PER_SPECIES if k != "MASS"
    ]
    input_cols = [c for c in input_cols if c in df.columns]
    ref = df[input_cols].mode().iloc[0]
    changes = []
    for _, r in df.iterrows():
        if r[input_cols].isna().all():
            changes.append({"case": r["case"], "letter": r["letter"], "changes": "(no data)"})
            continue
        diffs = []
        for c in input_cols:
            if pd.isna(r[c]) or np.isclose(r[c], ref[c], rtol=1e-6):
                continue
            pct = f" ({(r[c] - ref[c]) / ref[c]:+.0%})" if ref[c] != 0 else ""
            diffs.append(f"{c}: {ref[c]:.4g} -> {r[c]:.4g}{pct}")
        changes.append({"case": r["case"], "letter": r["letter"],
                        "changes": "; ".join(diffs) or "(reference)"})
    letter_tab = pd.DataFrame(changes)
    letter_tab.to_csv("letter_table.csv", index=False)
    print("\nCase -> changed parameters (vs. mode):")
    print(letter_tab.to_string(index=False))

    # ---- Step 4: quality flags ----
    flags = [[] for _ in range(len(df))]
    num_cols = df.select_dtypes("number").columns
    for j, r in df.iterrows():
        if "parse_issues" in df.columns and isinstance(r.get("parse_issues"), str):
            flags[j].append("parse")
        elif r[num_cols].isna().any():
            flags[j].append("NaN")
        for q in ("Q_i", "Q_e"):
            if q in r and r[q] <= 0:
                flags[j].append(f"{q}<=0")
    for q in ("Q_i", "Q_e"):  # robust outlier test in log space
        if q not in df:
            continue
        lq = np.log10(df[q].where(df[q] > 0))
        mad = (lq - lq.median()).abs().median()
        if mad > 0:
            z = 0.6745 * (lq - lq.median()) / mad
            for j in df.index[z.abs() > 3.5]:
                flags[j].append(f"{q} outlier")
    df["quality_flag"] = ["ok" if not f else "; ".join(f) for f in flags]

    df.to_csv("sat3_tglf_table.csv", index=False)
    print(f"\nWrote sat3_tglf_table.csv ({len(df)} rows, {df.shape[1]} cols)")
    print(df["quality_flag"].value_counts().to_string())


if __name__ == "__main__":
    main()
