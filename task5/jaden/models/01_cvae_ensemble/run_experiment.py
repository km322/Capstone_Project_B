#!/usr/bin/env python3
"""Run Ketan's Task 5 CVAE ensemble and matched baselines on Jaden's team table.

Usage (from task5):
    python jaden/models/01_cvae_ensemble/run_experiment.py
    python jaden/models/01_cvae_ensemble/run_experiment.py --max-epochs 500

Ketan's CVAE, training loop, interval calibration, metrics and baseline classes are
used unchanged from task5/ketan/surrogate.py. This runner uses the assignment's
five varied inputs (RLTS_e, RLTS_i, RLNS_e, TAUS_i, XNUE) plus radius. In the
team table, RLNS_e and RLNS_i contain the same varied density-gradient values.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
TASK5 = HERE.parents[2]
KETAN = TASK5 / "ketan"
sys.path.insert(0, str(KETAN))
import surrogate as ketan  # noqa: E402

DATA_PATH = HERE.parents[1] / "team_d3d_db_table.parquet"
RESULTS = HERE / "results"
FEATURES = ["RLTS_e", "RLTS_i", "RLNS_e", "TAUS_i", "log10_XNUE", "RMIN_LOC"]
TARGETS = ["Q_e", "Q_i", "Gamma_e"]


def features(table: pd.DataFrame) -> pd.DataFrame:
    x = table.copy()
    x["log10_XNUE"] = np.log10(x["XNUE"])
    return x[FEATURES]


def load_table() -> tuple[pd.DataFrame, int]:
    table = pd.read_parquet(DATA_PATH)
    invalid = (table["Q_e"] < 0) | (table["Q_i"] < 0)
    return table.loc[~invalid].copy(), int(invalid.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--members", type=int, default=10)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    RESULTS.mkdir(parents=True, exist_ok=True)
    table, n_bad = load_table()
    train_ids, cal_ids, val_ids = ketan.split(table, seed=args.seed)
    X = features(table)
    Y = np.arcsinh(table[TARGETS].to_numpy(dtype=float))
    positions = {key: table.index.get_indexer(ids) for key, ids in
                 (("train", train_ids), ("cal", cal_ids), ("val", val_ids))}
    X_train, X_cal, X_val = (X.iloc[positions[k]] for k in ("train", "cal", "val"))
    Y_train, Y_cal, Y_val = (Y[positions[k]] for k in ("train", "cal", "val"))

    settings = dict(ketan.SETTINGS)
    model = ketan.Ensemble(settings=settings, n_members=args.members, features=FEATURES,
                           targets=TARGETS, first_seed=args.seed)
    model.fit(X_train, Y_train, X_cal, Y_cal, patience=args.patience, max_epochs=args.max_epochs)

    # Match Ketan's validation comparisons: global linear, polynomial ridge,
    # and per-radius polynomial ridge, all calibrated on the same cal split.
    baselines = {
        "linear": ketan.Baseline(degree=1).fit(X_train, Y_train, X_cal, Y_cal),
        "poly_ridge": ketan.Baseline(degree=2).fit(X_train, Y_train, X_cal, Y_cal),
        "poly_ridge_per_radius": ketan.RadiusBaseline(degree=2).fit(X_train, Y_train, X_cal, Y_cal),
    }
    intervals = {"cvae": model.interval(X_val)}
    intervals.update({name: baseline.interval(X_val) for name, baseline in baselines.items()})
    metrics = ketan.metrics_table(Y_val, intervals)
    metrics.to_csv(RESULTS / "validation_metrics.csv")

    # Prediction detail uses the same arcsinh-scale 90% intervals as the notebook.
    prediction = table.iloc[positions["val"]][["case", "member", "radius", "r_over_a"] + FEATURES[:-2] + ["XNUE"]].copy()
    for j, target in enumerate(TARGETS):
        prediction[f"{target}_true"] = table.iloc[positions["val"]][target].to_numpy()
        for name, (mean, half) in intervals.items():
            center, low, high = ketan.to_gb(mean[:, j], half[:, j])
            prediction[f"{target}_{name}"] = center
            prediction[f"{target}_{name}_err_lo"] = low
            prediction[f"{target}_{name}_err_hi"] = high
    prediction.to_csv(RESULTS / "validation_predictions.csv", index=False)
    model.save(RESULTS / "ensemble.pt")

    metadata = {
        "source_data": str(DATA_PATH), "rows_after_bad_case_filter": len(table),
        "negative_heat_flux_cases_removed": n_bad, "train_rows": len(train_ids),
        "calibration_rows": len(cal_ids), "validation_rows": len(val_ids),
        "features": FEATURES, "targets": TARGETS, "seed": args.seed,
        "members": args.members, "settings": settings, "best_epochs": model.epochs,
        "calibration_k_90": model.k.tolist(), "test_sets_evaluated": ["validation"],
    }
    (RESULTS / "run_info.json").write_text(pd.Series(metadata).to_json(indent=2) + "\n")
    print(f"Removed {n_bad} cases with negative heat flux; trained {len(train_ids)} rows, "
          f"calibrated on {len(cal_ids)}, evaluated {len(val_ids)} validation rows.")
    print(f"Results: {RESULTS}")
    print(metrics.round(4).to_string())


if __name__ == "__main__":
    main()
