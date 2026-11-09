#!/usr/bin/env python3
"""Generate, run, and collect a Task 4 DIII-D TGLF database.

From anywhere, run (in a Python environment with numpy and pandas):

    python task4/jaden/run_task4_cases.py

This creates a fresh 500-case database in task4/jaden/, runs TGLF in parallel,
then writes d3d_db_table.csv. To resume an existing database after an
interruption, pass its seed and --resume, for example:

    python task4/jaden/run_task4_cases.py --seed 20261110 --resume

The GACODE/TGLF build defaults to ~/projects/gacode. Override it with
--gacode-root if it is installed elsewhere.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASK4_D3D = REPO / "data" / "datasets" / "Task4_DIIID_Database" / "task4_d3d"
TOOLS = TASK4_D3D / "tools"


def find_conda_prefix():
    active = os.environ.get("CONDA_PREFIX")
    if active and Path(active).is_dir():
        active_path = Path(active)
        if active_path.name == "gacode":
            return active_path
        env_candidate = active_path / "envs" / "gacode"
        if env_candidate.is_dir():
            return env_candidate
    conda = shutil.which("conda")
    if conda:
        base = subprocess.run([conda, "info", "--base"], check=True,
                              capture_output=True, text=True).stdout.strip()
        candidate = Path(base) / "envs" / "gacode"
        if candidate.is_dir():
            return candidate
    return None


def make_tglf_environment(gacode_root):
    executable = gacode_root / "tglf" / "bin" / "tglf"
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise SystemExit(
            f"TGLF executable not found at {executable}. Build GACODE/TGLF first "
            "or provide the correct --gacode-root."
        )
    env = os.environ.copy()
    env["GACODE_ROOT"] = str(gacode_root)
    env.setdefault("GACODE_PLATFORM", "CI_CPU")
    conda_prefix = find_conda_prefix()
    path_parts = [str(gacode_root / "tglf" / "bin"),
                  str(gacode_root / "shared" / "bin")]
    if conda_prefix:
        env["CONDA_PREFIX"] = str(conda_prefix)
        path_parts.insert(0, str(conda_prefix / "bin"))
        for variable in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
            prior = env.get(variable, "")
            env[variable] = str(conda_prefix / "lib") + (os.pathsep + prior if prior else "")
    env["PATH"] = os.pathsep.join(path_parts + [env.get("PATH", "")])
    env["OMP_NUM_THREADS"] = "1"
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-cases", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261111,
                        help="random seed (default: 20261111; distinct from Ketan's seed)")
    parser.add_argument("--nproc", type=int, default=min(12, os.cpu_count() or 1),
                        help="number of TGLF cases to run concurrently")
    parser.add_argument("--gacode-root", type=Path,
                        default=Path(os.environ.get("GACODE_ROOT", "~/projects/gacode")).expanduser())
    parser.add_argument("--output", type=Path,
                        help="output database directory (default: task4/jaden/d3d_mydb_<seed>)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse an existing database and run only unfinished cases")
    args = parser.parse_args()
    if args.n_cases < 1 or args.nproc < 1:
        parser.error("--n-cases and --nproc must be positive")
    if not TASK4_D3D.is_dir() or not (TOOLS / "d3d_profile.py").is_file():
        raise SystemExit(f"Task 4 dataset/tools not found under {TASK4_D3D}")

    output = args.output.expanduser().resolve() if args.output else (
        HERE / f"d3d_mydb_{args.seed}"
    )
    generator = TOOLS / "make_db_jaden.py"
    runner = TOOLS / "run_tglf_parallel.py"
    collector = TOOLS / "collect_results.py"

    if output.exists():
        manifest = output / "cases.csv"
        if not args.resume:
            raise SystemExit(
                f"Output already exists: {output}. Choose a new --seed/--output or pass --resume."
            )
        if not manifest.is_file():
            raise SystemExit(f"Cannot resume: missing manifest {manifest}")
        import pandas as pd
        existing = pd.read_csv(manifest)
        expected_ids = [f"c{i:05d}" for i in range(1, args.n_cases + 1)]
        if existing["case"].tolist() != expected_ids:
            raise SystemExit("Cannot resume: existing cases.csv does not match --n-cases")
        print(f"Resuming database at {output}")
    else:
        if args.resume:
            raise SystemExit(f"Cannot resume: database does not exist: {output}")
        print(f"Generating {args.n_cases} cases with seed {args.seed} in {output}")
        subprocess.run([
            sys.executable, str(generator), "--n-cases", str(args.n_cases),
            "--seed", str(args.seed), "--output", str(output),
        ], cwd=TASK4_D3D, check=True)

    env = make_tglf_environment(args.gacode_root.expanduser().resolve())
    print(f"Running TGLF with {args.nproc} workers")
    subprocess.run([
        sys.executable, str(runner), str(output / "data"), "-nproc", str(args.nproc),
    ], cwd=TASK4_D3D, env=env, check=True)

    missing = [f"c{i:05d}" for i in range(1, args.n_cases + 1)
               if not (output / "data" / f"c{i:05d}" / "tglf_sat2" / "out.tglf.gbflux").is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} cases are unfinished; inspect their tglf.log files and "
            "rerun this command with --resume."
        )

    print("Collecting input parameters, fluxes, radii, and sampling factors")
    subprocess.run([
        sys.executable, str(collector), str(output),
    ], cwd=TASK4_D3D, check=True)
    print(f"Finished: {args.n_cases} cases; results table: {output / 'd3d_db_table.csv'}")


if __name__ == "__main__":
    main()
