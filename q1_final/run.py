#!/usr/bin/env python
"""Build script for the quarter-1 project. Run from q1_final/:

    python run.py data            unpack the archives and write data/processed/*.csv
    python run.py task1 ... task7 one task's results in results/<task>/
    python run.py all             data, then task1 to task7 in order
    python run.py test            the whole pipeline on the small sample in test/testdata/ (about 1 minute)
    python run.py report          copy result tables and figures into report/ and build report/report.pdf
    python run.py clean           delete results/, data/processed/ and the test outputs (keeps data/raw/ and data/archives/)

Several targets can be given at once (python run.py task5 task6). --config FILE overrides config/*.json with a JSON
file of the form {"data": {...}, "params": {...}}; `test` uses test/test-config.json.
"""

import argparse
import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402

TASKS = [f"task{i}" for i in range(1, 8)]
TARGETS = ["data", *TASKS, "all", "test", "report", "clean"]

# Report figures: (results file, report file). The Task 4-7 tables are written by src/report_tables.py.
REPORT_FILES = [
    ("task4/coverage_of_inputs.pdf", "figure/task4_inputs.pdf"),
    ("task5/per_radius_rmse.pdf", "figure/task5_per_radius.pdf"),
    ("task5/parity_validation.pdf", "figure/task5_parity.pdf"),
    ("task6/learning_curve.pdf", "figure/task6_learning_curve.pdf"),
    ("task7/ladder.pdf", "figure/task7_ladder.pdf"),
]


def run_task(name, cfg):
    start = time.perf_counter()
    print(f"[{name}]", flush=True)
    if name == "data":
        from src.data import make_dataset
        make_dataset.main(cfg)
    else:
        importlib.import_module(f"src.tasks.{name}").run(cfg)
    print(f"[{name}] done in {time.perf_counter() - start:.0f} s -> {cfg.results / name if name != 'data' else cfg.processed}", flush=True)


def build_report(cfg):
    from src.report_tables import write_all
    report = ROOT / "report"
    write_all(cfg.results, report / "table")
    missing = []
    for source, dest in REPORT_FILES:
        src = cfg.results / source
        if src.is_file():
            shutil.copyfile(src, report / dest)
        else:
            missing.append(source)
    if missing:
        print(f"  not yet built (run the tasks first); the report keeps its committed copies: {', '.join(missing)}")
    if shutil.which("latexmk") is None:
        raise SystemExit("latexmk not found: install a TeX distribution (TeX Live / MacTeX) or upload report/ to Overleaf.")
    subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=report, check=True)
    print(f"  built {report / 'report.pdf'}")


def clean(cfg):
    for path in (cfg.results, cfg.processed):
        if path.exists():
            shutil.rmtree(path)
            print(f"  removed {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="+", choices=TARGETS, metavar="target", help=" | ".join(TARGETS))
    parser.add_argument("--config", type=Path, help="JSON overrides for config/data.json and config/params.json")
    args = parser.parse_args(argv)

    for target in args.targets:
        if target == "test":
            cfg = Config(overrides=ROOT / "test" / "test-config.json")
            for name in ["data", *TASKS]:
                run_task(name, cfg)
            print("[test] passed: every target ran on the sample data")
            continue
        cfg = Config(overrides=args.config)
        if target == "all":
            for name in ["data", *TASKS]:
                run_task(name, cfg)
        elif target == "report":
            build_report(cfg)
        elif target == "clean":
            clean(cfg)
            clean(Config(overrides=ROOT / "test" / "test-config.json"))
        else:
            run_task(target, cfg)


if __name__ == "__main__":
    main()
