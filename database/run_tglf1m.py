#!/usr/bin/env python
"""
Run TGLF on the 1M campaign made by make_tglf1m.py, crash-safe, keeping no case folders.

    python database/run_tglf1m.py                     # chunks 0 - 99, gap 200 - 219, validation 100 - 124, test 125 - 149 (usually by run_tglf1m.sh)
    python database/run_tglf1m.py --max-runs 400      # a pilot: stop after 400 TGLF runs
    python database/run_tglf1m.py -nproc 4            # fewer at once (at most 80 percent of the cores)
    python database/run_tglf1m.py --first-chunk 100   # only the held-out chunks: validation 100 - 124, then test 125 - 149
    python database/run_tglf1m.py --first-chunk 200   # the gap runs: plan chunks 200 - 219
    python database/run_tglf1m.py --status            # runs done, failures and run time by setting, time left
    python database/run_tglf1m.py --export all.csv    # one CSV: database/group_b_tglf_database.csv plus every run here

Each run gets a scratch folder outside the results (input.tglf from the plan row), is run with `tglf -e`, read back and
deleted. A run counts only if TGLF's own record of its inputs (input.tglf.gen) matches the plan and out.tglf.gbflux is
complete. Results of plan chunk k go to <out>/chunk_kkk.csv (one row per run: the shared database's columns, then the
new inputs, the other fluxes and the run time) and <out>/chunk_kkk_spectra.npz (per-ky growth rates, frequencies and
fluxes; its set column is tglf1m for training, tglf1m_validation or tglf1m_test for the held-out chunks), rewritten through a temporary file every SAVE_EVERY runs or SAVE_SECONDS, so a crash loses at most that. Runs
that fail ATTEMPTS times go to <out>/chunk_kkk_failed.csv and are skipped on later runs unless --retry-failed.
"""
import argparse
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from make_tglf1m import CHUNK, GAP_FIRST, N_RUNS, PLAN, REPO, SEED, TEST_CHUNKS, TEST_FIRST, VAL_CHUNKS, VAL_FIRST, \
    VARIED, input_text, is_gap, split_of

OUT = REPO / "database" / "tglf1m" / "results"
DATABASE = REPO / "database" / "group_b_tglf_database.csv"
SCRATCH = Path(tempfile.gettempdir()) / "tglf1m_scratch"
DNAME = "tglf_sat2"
SAVE_EVERY = 500
SAVE_SECONDS = 300
LOG_EVERY = 200
ATTEMPTS = 2
CPU_SHARE = 0.8
KY_MAX = 64

INFO = ["case_id", "contributor", "seed", "case", "source_file", "radius", "r_over_a", "varied_inputs_source",
        "fixed_inputs_source", "f_Te", "f_Ti", "f_n", "f_tau", "f_nu"]
INPUTS = ["NS", "GEOMETRY_FLAG", "KYGRID_MODEL", "SAT_RULE", "BETAE", "XNUE", "ZEFF", "NBASIS_MAX", "NBASIS_MIN", "NXGRID",
          "ZS_1", "MASS_1", "RLNS_1", "RLTS_1", "TAUS_1", "AS_1", "VPAR_1", "VPAR_SHEAR_1",
          "ZS_2", "MASS_2", "RLNS_2", "RLTS_2", "TAUS_2", "AS_2", "VPAR_2", "VPAR_SHEAR_2",
          "RMIN_LOC", "RMAJ_LOC", "ZMAJ_LOC", "KX0_LOC", "Q_LOC", "Q_PRIME_LOC", "KAPPA_LOC", "S_KAPPA_LOC", "DELTA_LOC",
          "S_DELTA_LOC", "ZETA_LOC", "S_ZETA_LOC", "DRMAJDX_LOC", "P_PRIME_LOC", "THETA_TRAPPED", "VEXB_SHEAR"]
DATABASE_COLUMNS = INFO + INPUTS + ["Q_e", "Q_i", "Gamma_e", "positive_heat_fluxes",
                                    "set", "discharge", "f_q", "f_s", "isotope", "SHEAR"]
NEW_INPUTS = ["USE_BPER", "USE_BPAR", "NKY", "ZS_3", "MASS_3", "RLNS_3", "RLTS_3", "TAUS_3", "AS_3", "VPAR_3", "VPAR_SHEAR_3"]
SPECIES = ["e", "i", "imp"]
NEW_OUTPUTS = ["Gamma_i", "Gamma_imp", "Q_imp", "Pi_e", "Pi_i", "Pi_imp", "S_e", "S_i", "S_imp", "runtime_s"]
COLUMNS = DATABASE_COLUMNS + NEW_INPUTS + NEW_OUTPUTS

running = set()
running_lock = threading.Lock()
stopping = threading.Event()


def log(message):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}", flush=True)


def kill_group(proc):
    """Stop a TGLF run and everything it started; a run that has just ended is fine (macOS may answer EPERM)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def read_gen(path):
    """input.tglf.gen (the inputs as TGLF read them) -> {NAME: value}."""
    params = {}
    for line in path.read_text().splitlines():
        if line.strip():
            value, name = line.split()
            try:
                params[name] = float(value)
            except ValueError:
                params[name] = value
    return params


def read_spectra(folder, ns):
    """ky, growth rate and frequency of each mode, and the particle, energy and toroidal-stress flux of each species
    summed over fields, at every ky (padded with NaN to KY_MAX)."""
    ky = np.loadtxt(folder / "out.tglf.ky_spectrum", skiprows=2).ravel()
    eig = np.loadtxt(folder / "out.tglf.eigenvalue_spectrum", skiprows=2).reshape(len(ky), -1)
    flux = np.zeros((len(ky), ns, 3))
    lines = (folder / "out.tglf.sum_flux_spectrum").read_text().splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("species"):
            s = int(line.split()[2])
            block = np.array([[float(x) for x in row.split()] for row in lines[i + 2:i + 2 + len(ky)]])
            flux[:, s - 1] += block[:, [0, 1, 2]]
    out = {"ky": np.full(KY_MAX, np.nan), "gamma": np.full((KY_MAX, 2), np.nan), "freq": np.full((KY_MAX, 2), np.nan),
           "flux": np.full((KY_MAX, 3, 3), np.nan)}
    n, modes = len(ky), min(2, eig.shape[1] // 2)
    if n > KY_MAX:
        raise ValueError(f"{n} ky values, more than KY_MAX = {KY_MAX}")
    out["ky"][:n] = ky
    out["gamma"][:n, :modes], out["freq"][:n, :modes] = eig[:, 0:2 * modes:2], eig[:, 1:2 * modes:2]
    out["flux"][:n, :ns] = flux
    return out


def read_result(folder, plan_row):
    """(row, spectra) of a finished run, or raise ValueError saying what is wrong."""
    gen = read_gen(folder / "input.tglf.gen")
    ns = int(gen["NS"])
    for key in VARIED:
        if key.endswith("_3") and ns == 2:
            continue
        want, got = plan_row[key], gen.get(key)
        same = (str(got).upper() == str(want).upper()) if isinstance(want, str) else (
            got is not None and np.isclose(got, want, rtol=1e-5, atol=1e-12))
        if not same:
            raise ValueError(f"TGLF read {key} = {got}, the plan has {want}")
    values = np.loadtxt(folder / "out.tglf.gbflux").ravel()
    if len(values) != 4 * ns or not np.all(np.isfinite(values)):
        raise ValueError(f"out.tglf.gbflux has {len(values)} values, expected {4 * ns}")
    fluxes = values.reshape(4, ns)
    row = {key: gen[key] for key in INPUTS + NEW_INPUTS if key in gen and not (key.endswith("_3") and ns == 2)}
    for block, name in enumerate(["Gamma", "Q", "Pi", "S"]):
        for s in range(ns):
            row[f"{name}_{SPECIES[s]}"] = fluxes[block, s]
    return row, read_spectra(folder, ns)


def run_case(plan_row, timeout):
    """Run TGLF on one plan row, up to ATTEMPTS times. Returns (case, row or None, spectra, message)."""
    case = plan_row["case"]
    root = SCRATCH / case
    folder = root / DNAME
    message = ""
    try:
        for attempt in range(1, ATTEMPTS + 1):
            if stopping.is_set():
                return case, None, None, "stopped"
            shutil.rmtree(root, ignore_errors=True)
            folder.mkdir(parents=True)
            (folder / "input.tglf").write_text(input_text(plan_row))
            start = time.time()
            with open(folder / "tglf.log", "w") as out:
                proc = subprocess.Popen(["tglf", "-e", DNAME, "-n", "1"], cwd=root, stdout=out, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, OMP_NUM_THREADS="1"), start_new_session=True)
                with running_lock:
                    if stopping.is_set():
                        kill_group(proc)
                    running.add(proc)
                try:
                    proc.wait(timeout=timeout)
                    message = f"exit code {proc.returncode}"
                except subprocess.TimeoutExpired:
                    kill_group(proc)
                    proc.wait()
                    message = f"timed out after {timeout} s"
                finally:
                    with running_lock:
                        running.discard(proc)
            try:
                row, spectra = read_result(folder, plan_row)
                row["runtime_s"] = round(time.time() - start, 3)
                return case, row, spectra, "OK"
            except (OSError, ValueError, KeyError, IndexError) as error:
                message = f"{message}; {error}"
                if (folder / "tglf.log").is_file():
                    tail = (folder / "tglf.log").read_text(errors="replace").strip().splitlines()[-3:]
                    message += " | tglf.log: " + " / ".join(tail) if tail else ""
        return case, None, None, f"failed {ATTEMPTS} times, last: {message}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def finish_rows(rows, k):
    """The finished runs of chunk k as a table in COLUMNS order."""
    table = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    table.index.name = "case"
    table = table.reset_index()
    table["case_id"] = "tglf1m_seed" + str(SEED) + "_" + table["case"]
    split = split_of(k)
    table["contributor"], table["seed"] = "Ketan", SEED
    table["set"] = "tglf1m" if split == "train" else f"tglf1m_{split}"
    table["source_file"] = f"database/tglf1m/results/chunk_{k:03d}.csv"
    table["r_over_a"] = table["RMIN_LOC"]
    table["varied_inputs_source"] = table["fixed_inputs_source"] = "case inputs"
    table["positive_heat_fluxes"] = (table["Q_e"] > 0) & (table["Q_i"] > 0)
    table["SHEAR"] = table["Q_PRIME_LOC"] * (table["RMIN_LOC"] / table["Q_LOC"]) ** 2
    return table.reindex(columns=COLUMNS)


def save_chunk(out, k, rows, spectra, failed):
    """Rewrite chunk k's results, spectra and failures, each through a temporary file."""
    table = finish_rows(rows, k)
    path = out / f"chunk_{k:03d}.csv"
    tmp = path.with_name(path.name + ".tmp")
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)
    cases = list(table["case"])
    arrays = {name: np.stack([spectra[c][name] for c in cases]).astype(np.float32) if cases else np.zeros(0, np.float32)
              for name in ["ky", "gamma", "freq", "flux"]}
    tmp = out / f"chunk_{k:03d}_spectra.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, case=np.array(cases), **arrays)
    os.replace(tmp, out / f"chunk_{k:03d}_spectra.npz")
    if failed:
        tmp = out / f"chunk_{k:03d}_failed.csv.tmp"
        pd.DataFrame(sorted(failed.items()), columns=["case", "message"]).to_csv(tmp, index=False)
        os.replace(tmp, out / f"chunk_{k:03d}_failed.csv")


def load_chunk(out, k):
    """The finished rows, spectra and failures of chunk k saved by earlier runs."""
    rows, spectra, failed = {}, {}, {}
    path = out / f"chunk_{k:03d}.csv"
    if path.is_file():
        table = pd.read_csv(path, low_memory=False)
        keep = [c for c in INPUTS + NEW_INPUTS + NEW_OUTPUTS + ["Q_e", "Q_i", "Gamma_e"] if c in table]
        rows = {r["case"]: {c: r[c] for c in keep if pd.notna(r[c])} for r in table.to_dict("records")}
        with np.load(out / f"chunk_{k:03d}_spectra.npz") as z:
            arrays = {name: z[name] for name in ["case", "ky", "gamma", "freq", "flux"]}
        spectra = {c: {name: arrays[name][i] for name in ["ky", "gamma", "freq", "flux"]} for i, c in enumerate(arrays["case"])}
        if set(rows) != set(spectra):
            raise SystemExit(f"chunk {k:03d}: results and spectra list different runs")
    if (out / f"chunk_{k:03d}_failed.csv").is_file():
        failed = dict(pd.read_csv(out / f"chunk_{k:03d}_failed.csv").itertuples(index=False))
    return rows, spectra, failed


def run_chunk(out, k, nproc, timeout, budget, retry_failed, done_before):
    """Run every unfinished run of plan chunk k (at most budget of them). Returns (runs tried, runs finished)."""
    plan = pd.read_csv(PLAN / f"chunk_{k:03d}.csv", low_memory=False)
    rows, spectra, failed = load_chunk(out, k)
    if retry_failed:
        failed = {}
    todo = [r for r in plan.to_dict("records") if r["case"] not in rows and r["case"] not in failed][:budget]
    if not todo:
        return 0, 0
    log(f"chunk {k:03d}: {len(rows)} done, {len(failed)} failed, {len(todo)} to run, {nproc} at a time")
    start, new, since_save, saved_at = time.time(), 0, 0, time.time()
    try:
        with ThreadPoolExecutor(max_workers=nproc) as pool:
            futures = [pool.submit(run_case, r, timeout) for r in todo]
            for i, future in enumerate(as_completed(futures), 1):
                case, row, spec, message = future.result()
                if row is None:
                    if message != "stopped":
                        failed[case] = message
                        log(f"chunk {k:03d} {case} {message}")
                else:
                    rows[case], spectra[case] = row, spec
                    failed.pop(case, None)
                    new += 1
                    since_save += 1
                if since_save >= SAVE_EVERY or (since_save and time.time() - saved_at > SAVE_SECONDS):
                    save_chunk(out, k, rows, spectra, failed)
                    since_save, saved_at = 0, time.time()
                if i % LOG_EVERY == 0 or i == len(todo):
                    rate = i / (time.time() - start)
                    left = N_RUNS - done_before - new
                    log(f"chunk {k:03d} [{len(rows)}/{CHUNK}] {len(failed)} failed | {rate:.2f} runs/s | "
                        f"chunk eta {(len(todo) - i) / rate / 60:.0f} min | campaign {done_before + new} done, "
                        f"eta {left / rate / 86400:.1f} d at this rate")
    finally:
        if rows or failed:
            save_chunk(out, k, rows, spectra, failed)
    return len(todo), new


def count_done(out):
    return sum(len(pd.read_csv(p, usecols=["case"])) for p in sorted(out.glob("chunk_[0-9][0-9][0-9].csv")))


def status(out, nproc):
    """Runs done and failed, run time by setting, and the time the rest of the plan needs at this pace."""
    done = [pd.read_csv(p, usecols=["case", "NS", "NBASIS_MAX", "NBASIS_MIN", "SAT_RULE", "USE_BPAR", "NXGRID", "runtime_s"])
            for p in sorted(out.glob("chunk_[0-9][0-9][0-9].csv"))]
    failed = [pd.read_csv(p) for p in sorted(out.glob("chunk_*_failed.csv"))]
    done = pd.concat(done, ignore_index=True) if done else pd.DataFrame()
    failed = pd.concat(failed, ignore_index=True) if failed else pd.DataFrame(columns=["case", "message"])
    print(f"{len(done)} runs done, {len(failed)} failed, of {N_RUNS} in the plan (results in {out})")
    if not done.empty:
        split = done["case"].str[1:].astype(int).sub(1).floordiv(CHUNK).map(split_of)
        print("  done by split: " + ", ".join(f"{k}: {v}" for k, v in split.value_counts().items()))
    if done.empty:
        return
    plans = pd.concat([pd.read_csv(p, low_memory=False) for p in sorted(PLAN.glob("chunk_*.csv"))], ignore_index=True)
    switches = ["NS", "SAT_RULE", "USE_BPAR", "NBASIS_MAX"]
    tried = plans[plans["case"].isin(set(done["case"]) | set(failed["case"]))].copy()
    tried["failed"] = tried["case"].isin(set(failed["case"]))
    for s in switches:
        print(f"  failure rate by {s}: " + ", ".join(f"{v}: {g['failed'].mean():.1%}" for v, g in tried.groupby(s)))
    by = done.groupby(["NS", "NBASIS_MAX"])["runtime_s"].mean()
    print("  mean run time (s) by NS and NBASIS_MAX:")
    print(by.unstack(0).round(1).to_string())
    left = plans[~plans["case"].isin(set(done["case"]) | set(failed["case"]))]
    guess = left.set_index(["NS", "NBASIS_MAX"]).index.map(lambda k: by.get(k, np.nan)).to_numpy(dtype=float)
    guess = np.where(np.isnan(guess), done["runtime_s"].mean() * (left["NBASIS_MAX"].to_numpy() / 12.0) ** 3 /
                     ((done["NBASIS_MAX"] / 12.0) ** 3).mean(), guess)
    print(f"  the {len(left)} runs left need about {np.nansum(guess) / nproc / 86400:.1f} days at {nproc} at a time")


def export(out, path):
    """database/group_b_tglf_database.csv and every finished run here, as one CSV with the union of their columns."""
    parts = ([DATABASE] if DATABASE.is_file() else []) + sorted(out.glob("chunk_[0-9][0-9][0-9].csv"))
    total = 0
    with open(path, "w") as f:
        for i, part in enumerate(parts):
            table = pd.read_csv(part, low_memory=False).reindex(columns=COLUMNS)
            table.to_csv(f, index=False, header=(i == 0))
            total += len(table)
    log(f"{total} runs from {len(parts)} files -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cap = max(1, int(CPU_SHARE * os.cpu_count()))
    ap.add_argument("-nproc", type=int, default=cap,
                    help=f"runs at once (default and maximum: {cap}, {CPU_SHARE * 100:.0f}%% of the cores)")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for the results (default database/tglf1m/results)")
    ap.add_argument("--max-runs", type=int, default=N_RUNS, help="stop after this many TGLF runs, finished or failed (a pilot)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds before one TGLF run is stopped (default 1800)")
    ap.add_argument("--first-chunk", type=int, default=0,
                    help=f"default 0: training, gap, validation, then test chunks; {VAL_FIRST}: validation and test only; "
                         f"{GAP_FIRST}: gap only; any other: {N_RUNS // CHUNK} chunks from it on")
    ap.add_argument("--retry-failed", action="store_true", help="run the runs that failed before again")
    ap.add_argument("--status", action="store_true", help="print progress, failures and run times, and exit")
    ap.add_argument("--export", type=Path, help="write everything as one CSV to this path, and exit")
    args = ap.parse_args()
    nproc, out = min(args.nproc, cap), args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.status:
        return status(out, nproc)
    if args.export:
        return export(out, args.export.expanduser())

    first = args.first_chunk
    held_out = list(range(VAL_FIRST, VAL_FIRST + VAL_CHUNKS)) + list(range(TEST_FIRST, TEST_FIRST + TEST_CHUNKS))
    if first == 0:
        order = list(range(N_RUNS // CHUNK)) + [k for k in range(GAP_FIRST, 1000) if is_gap(k)] + held_out
    elif first == VAL_FIRST:
        order = held_out
    elif first == GAP_FIRST:
        order = [k for k in range(GAP_FIRST, 1000) if is_gap(k)]
    else:
        order = list(range(first, first + N_RUNS // CHUNK))
    chunks = [PLAN / f"chunk_{k:03d}.csv" for k in order if (PLAN / f"chunk_{k:03d}.csv").is_file()]
    if not chunks:
        raise SystemExit(f"no plan chunks from {first} on in {PLAN}; run make_tglf1m.py --first-chunk {first} first")
    if shutil.which("tglf") is None:
        raise SystemExit("tglf not found on PATH (activate the gacode env and source gacode.setup)")
    if subprocess.run(["pgrep", "-x", "tglf"], capture_output=True).returncode == 0:
        raise SystemExit("TGLF processes from an earlier run are still going; wait for them or stop them with:  pkill -x tglf")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)

    def stop(signum, _frame):
        with running_lock:
            stopping.set()
            for proc in running:
                kill_group(proc)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    done = count_done(out)
    log(f"{len(chunks)} plan chunks, {done} runs already done, results in {out}")
    budget = args.max_runs
    try:
        for path in chunks:
            if budget <= 0:
                break
            tried, new = run_chunk(out, int(path.stem.split("_")[1]), nproc, args.timeout, budget, args.retry_failed, done)
            done += new
            budget -= tried
    except KeyboardInterrupt:
        log("stopped; finished runs are saved, rerun to resume")
        raise SystemExit(1)
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    log(f"done for now: {done} runs in {out}; python database/run_tglf1m.py --status for failures and run times")


if __name__ == "__main__":
    main()
