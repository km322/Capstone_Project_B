#!/usr/bin/env python
"""Write notebooks/0N_*.ipynb: one short walkthrough per task that reads results/<task>/ (built by `python run.py taskN`)
and shows its tables and figures. The notebooks hold no analysis code of their own; everything lives in src/.

    python notebooks/make_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SETUP = """import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

Q1 = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(Q1))
from src.config import Config

cfg = Config()
OUT = cfg.results / "{task}"
assert OUT.is_dir(), f"run `python run.py {task}` first"
pd.set_option("display.precision", 3)
pd.set_option("display.max_columns", 30)"""

NOTEBOOKS = {
    "task1": ("01_sat3_database", "Task 1: the SAT3 database",
              "TGLF-SAT2 runs of the 43 SAT3 cases (`src/data/tglf_io.py` parses them). The fourth block of `out.tglf.gbflux` is the energy exchange S, not the momentum flux.",
              [("checks.csv", "Checks on the parsed table"), ("varied_inputs.csv", "Inputs that vary across the 43 cases"), ("sat3_fluxes.png", None)]),
    "task2": ("02_scan_surrogates", "Task 2: surrogates on the 5,000-run scan",
              "Every model uses the same split (seed 0, 70/15/15) and is scored on the 750 test runs and the 43 SAT3 cases. Scores are on the arcsinh scale and in gyro-Bohm units.",
              [("accuracy.csv", "Test $R^2$"), ("metrics.csv", "All metrics, test and SAT3"), ("speed.csv", "Time per case"),
               ("parity_vae.png", None), ("learning_curve.png", None)]),
    "task3": ("03_error_bars", "Task 3: calibrated error bars",
              "An ensemble of 10 conditional VAEs gets split-conformal 90% bars. The bars are tested inside the training range, on 9 out-of-range sets, and by propagating input uncertainty for a DIII-D-like case.",
              [("coverage.csv", "Coverage on the test set"), ("test_scores.csv", "Test accuracy and bar quality"), ("ood.csv", "Out-of-range sets"),
               ("d3d_uq.csv", "DIII-D-like uncertainty propagation"), ("suspicious_runs.csv", "TGLF runs worth re-checking"), ("calibration.png", None),
               ("ood_coverage.png", None)]),
    "task4": ("04_d3d_database", "Task 4: our DIII-D 128913 database",
              "20,000 TGLF runs from five random profile factors at 13 radii. Generating them needs TGLF; see `src/tglf/README.md`.",
              [("summary.csv", "Summary"), ("per_radius.csv", "Runs and median fluxes per radius"), ("answers_check.csv", "Our TGLF against the mentors' answers"),
               ("scan_box.csv", "Inside the Task 2 training range?"), ("coverage_of_inputs.png", None)]),
    "task5": ("05_d3d_surrogate", "Task 5: DIII-D surrogate with error bars",
              "The CVAE ensemble and five baselines are compared on one radius-stratified split (70/10/20, seed 0), with conformal 90% bars.",
              [("comparison.csv", "Validation set: all models"), ("cvae_by_set.csv", "CVAE ensemble on every evaluation set"),
               ("per_radius.csv", "CVAE ensemble by radius (validation)"), ("per_radius_rmse.png", None), ("parity_validation.png", None)]),
    "task6": ("06_learning_curve", "Task 6: learning curve",
              "Shows how validation error falls with training size, and how it compares with TGLF's own spread when its resolution changes (NBASIS 12 vs 16).",
              [("fits.csv", "Power-law fits"), ("tglf_spread.csv", "Surrogate error against TGLF's own spread"), ("edge_share.csv", "Where the error is"),
               ("learning_curve.png", None)]),
    "task7": ("07_second_discharge", "Task 7: a second discharge (193870)",
              "The Task 5 surrogate is tried on another discharge, followed by a ladder of retrained ensembles with more data and more inputs.",
              [("ladder.csv", "RMSE and coverage per model and set"), ("predictions_second.csv", "Predictions at the 13 radii"), ("ladder.png", None)]),
}


def main():
    for task, (name, title, text, items) in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{text}\n\nBuilt by `python run.py {task}` (code in `src/tasks/{task}.py`); this notebook only displays `results/{task}/`."),
                 nbf.v4.new_code_cell(SETUP.format(task=task))]
        for file, caption in items:
            if file.endswith(".png"):
                cells.append(nbf.v4.new_code_cell(f'display(Image(OUT / "{file}"))'))
            else:
                cells.append(nbf.v4.new_markdown_cell(f"**{caption}**"))
                cells.append(nbf.v4.new_code_cell(f'pd.read_csv(OUT / "{file}", index_col=0)'))
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, HERE / f"{name}.ipynb")
        print(f"wrote notebooks/{name}.ipynb")


if __name__ == "__main__":
    main()
