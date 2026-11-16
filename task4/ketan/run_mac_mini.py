#!/usr/bin/env python
"""
Run TGLF on the Mac mini cases, crash-safe, and collect the results.

    python task4/ketan/run_mac_mini.py            # usually started by run_mac_mini.sh
    python task4/ketan/run_mac_mini.py -nproc 8   # a different number of cases at once
    python task4/ketan/run_mac_mini.py --allow-failed   # merge even if some cases keep failing
    python task4/ketan/run_mac_mini.py --db task5/ketan/mac_mini_tests/test_varied   # another case folder (never merged)

Each case folder is the record of its own result. A case counts as finished only when its
out.tglf.gbflux and input.tglf.gen read back complete; anything else is wiped and run again,
so a crash, a reboot or a kill at any moment loses at most the cases that were running.

    <DB>/d3d_db_table.csv           rebuilt from the case folders at start, every SAVE_EVERY
                                    finished cases, and at the end; always written to a temporary
                                    file first and then renamed, so it is never half-written
    task4/team_d3d_db_table.csv     once every case is finished, the Mac mini rows are added
                                    (any earlier Mac mini rows are replaced, so merging twice is safe);
                                    only for the default database, never for a --db test set
"""
import argparse
import math
import os
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SEED = 200184100
DB = REPO / "task4" / "ketan" / f"d3d_macmini_{SEED}"
TABLE = DB / "d3d_db_table.csv"
TEAM = REPO / "task4" / "team_d3d_db_table.csv"
MEMBER = "ketan"
DNAME = "tglf_sat2"
SAVE_EVERY = 100
ATTEMPTS = 3
CPU_SHARE = 0.8

SCALAR_PARAMS = ["NS", "XNUE", "RMIN_LOC", "KAPPA_LOC", "Q_LOC", "Q_PRIME_LOC", "DRMAJDX_LOC",
                 "RMAJ_LOC", "S_KAPPA_LOC", "DELTA_LOC", "S_DELTA_LOC", "NBASIS_MAX", "NBASIS_MIN"]
SPECIES_PARAMS = ["MASS", "ZS", "TAUS", "AS", "RLTS", "RLNS"]
CASE_INFO = ["radius", "r_over_a", "f_Te", "f_Ti", "f_n", "f_tau", "f_nu"]

running = set()
running_lock = threading.Lock()
stopping = threading.Event()


def log(message):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}", flush=True)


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


def read_result(folder):
    """One table row from a case folder, or None if TGLF has not finished it cleanly."""
    try:
        params = read_gen(folder / "input.tglf.gen")
        ns = int(params["NS"])
        values = np.loadtxt(folder / "out.tglf.gbflux").ravel()
        if len(values) != 4 * ns or not np.all(np.isfinite(values)):
            return None
        row = {name: params[name] for name in SCALAR_PARAMS}
        for s, label in [(1, "e"), (2, "i")]:
            for name in SPECIES_PARAMS:
                row[f"{name}_{label}"] = params[f"{name}_{s}"]
            row[f"Gamma_{label}"] = values[s - 1]
            row[f"Q_{label}"] = values[ns + s - 1]
        return row
    except (OSError, ValueError, KeyError, IndexError):
        return None


def clear_outputs(folder):
    """Remove everything TGLF wrote, keeping input.tglf."""
    for path in folder.iterdir():
        if path.name != "input.tglf":
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def run_case(folder, timeout):
    """Run TGLF on one case, up to ATTEMPTS times. Returns (case, row or None, message)."""
    case = folder.parent.name
    message = ""
    for attempt in range(1, ATTEMPTS + 1):
        if stopping.is_set():
            return case, None, "stopped"
        clear_outputs(folder)
        with open(folder / "tglf.log", "w") as out:
            proc = subprocess.Popen(["tglf", "-e", DNAME, "-n", "1"], cwd=folder.parent, stdout=out,
                                    stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1"),
                                    start_new_session=True)
            with running_lock:
                if stopping.is_set():
                    os.killpg(proc.pid, signal.SIGKILL)
                running.add(proc)
            try:
                proc.wait(timeout=timeout)
                message = f"exit code {proc.returncode}"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                message = f"timed out after {timeout} s"
            finally:
                with running_lock:
                    running.discard(proc)
        row = read_result(folder)
        if row is not None:
            return case, row, f"OK (attempt {attempt})" if attempt > 1 else "OK"
    return case, None, f"FAILED after {ATTEMPTS} attempts, last: {message} (see {folder / 'tglf.log'})"


def build_table(rows, cases):
    table = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    table.index.name = "case"
    table["SHEAR"] = table["Q_PRIME_LOC"] * (table["RMIN_LOC"] / table["Q_LOC"]) ** 2
    table = table.join(cases[CASE_INFO])
    table.insert(0, "member", MEMBER)
    return table


def write_atomic(table, path, index=True):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        table.to_csv(f, index=index)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def merge_into_team(table):
    team = pd.read_csv(TEAM)
    mine = table.reset_index()[team.columns]
    keep = team[~((team["member"] == MEMBER) & team["case"].isin(mine["case"]))]
    merged = pd.concat([keep, mine], ignore_index=True)
    if merged.duplicated(["member", "case"]).any():
        raise SystemExit("merge would create duplicate (member, case) rows; team table left unchanged")
    write_atomic(merged, TEAM, index=False)
    log(f"team table: {len(keep)} existing rows + {len(mine)} Mac mini rows = {len(merged)} rows "
        f"in {TEAM.relative_to(REPO)}")


def main():
    global DB, TABLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-nproc", type=int, default=max(1, int(CPU_SHARE * os.cpu_count())),
                    help=f"cases to run at once (default and maximum: {CPU_SHARE * 100:.0f} percent of the cores)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds before one TGLF run is stopped (default 3600)")
    ap.add_argument("--db", type=Path, default=DB, help="case folder with cases.csv and data/ (default: the 10,000-case database)")
    ap.add_argument("--allow-failed", action="store_true", help="merge into the team table even if some cases failed")
    args = ap.parse_args()
    args.nproc = min(args.nproc, max(1, int(CPU_SHARE * os.cpu_count())))
    merge = args.db.resolve() == DB
    DB = args.db.resolve()
    TABLE = DB / "d3d_db_table.csv"
    if shutil.which("tglf") is None:
        raise SystemExit("tglf not found on PATH (activate the gacode env and source gacode.setup)")
    leftover = subprocess.run(["pgrep", "-x", "tglf"], capture_output=True, text=True).stdout.split()
    if leftover:
        raise SystemExit(f"{len(leftover)} TGLF processes from an earlier run are still going and would write into the "
                         "same case folders; wait for them or stop them with:  pkill -x tglf")
    if not (DB / "cases.csv").is_file():
        raise SystemExit(f"{DB / 'cases.csv'} not found; make the cases first")

    cases = pd.read_csv(DB / "cases.csv", index_col="case")
    folders = {case: DB / "data" / case / DNAME for case in cases.index}
    rows = {}
    for case, folder in folders.items():
        row = read_result(folder)
        if row is not None:
            rows[case] = row
    todo = [folders[c] for c in cases.index if c not in rows]
    if rows:
        write_atomic(build_table(rows, cases), TABLE)
    log(f"{len(cases)} cases: {len(rows)} already finished, {len(todo)} to run, {args.nproc} at a time")

    def stop(signum, _frame):
        with running_lock:
            stopping.set()
            for proc in running:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    failed, start, new = [], time.time(), 0
    try:
        with ThreadPoolExecutor(max_workers=args.nproc) as pool:
            futures = [pool.submit(run_case, f, args.timeout) for f in todo]
            for i, future in enumerate(as_completed(futures), 1):
                case, row, message = future.result()
                if row is None:
                    failed.append(case)
                else:
                    rows[case] = row
                    new += 1
                left = len(todo) - i
                rate = (time.time() - start) / i
                log(f"[{len(rows)}/{len(cases)}] {case} {message}   eta {math.ceil(left * rate / 60)} min")
                if new and new % SAVE_EVERY == 0:
                    write_atomic(build_table(rows, cases), TABLE)
    except KeyboardInterrupt:
        stopping.set()
        log("stopped; saving what is finished")
    finally:
        if rows:
            write_atomic(build_table(rows, cases), TABLE)
            log(f"{len(rows)} finished cases in {TABLE.relative_to(REPO)}")

    if stopping.is_set():
        raise SystemExit(1)
    if failed:
        (DB / "failed.txt").write_text("\n".join(failed) + "\n")
        log(f"{len(failed)} cases failed (listed in {(DB / 'failed.txt').relative_to(REPO)}); "
            "rerun to retry them")
    elif (DB / "failed.txt").exists():
        (DB / "failed.txt").unlink()
    if not merge:
        log(f"test set, not merged into the team table: {TABLE.relative_to(REPO)}")
    elif len(rows) == len(cases) or (args.allow_failed and rows):
        merge_into_team(build_table(rows, cases))
    else:
        log("team table not changed until every case is finished (or use --allow-failed)")


if __name__ == "__main__":
    main()
