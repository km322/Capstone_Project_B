#!/usr/bin/env python3
"""Train and compare all Task 5 model proposals on one identical data split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
JADEN = HERE.parent
TASK5 = HERE.parents[1]
sys.path.insert(0, str(TASK5 / "ketan"))
import surrogate as ketan  # noqa: E402

DATA = JADEN / "team_d3d_db_table.parquet"
OUT = HERE / "comparison_results"
FEATURES = ["RLTS_e", "RLTS_i", "RLNS_e", "TAUS_i", "log10_XNUE", "RMIN_LOC"]
TARGETS = ["Q_e", "Q_i", "Gamma_e"]
MODEL_DIRS = {
    "gradient_boosted_quantiles": HERE / "02_gradient_boosted_quantiles",
    "radius_local_gaussian_process": HERE / "03_radius_local_gaussian_process",
    "per_radius_polynomial_ridge": HERE / "04_per_radius_polynomial_ridge",
    "radial_mixture_of_experts": HERE / "05_radial_mixture_of_experts",
}


def feature_table(table: pd.DataFrame) -> pd.DataFrame:
    x = table.copy()
    x["log10_XNUE"] = np.log10(x["XNUE"])
    return x[FEATURES]


def conformal_quantile(scores: np.ndarray, level: float = 0.90) -> float:
    """Finite-sample split-conformal quantile (higher order statistic)."""
    scores = np.asarray(scores, dtype=float)
    rank = min(len(scores), int(np.ceil((len(scores) + 1) * level)))
    return float(np.partition(scores, rank - 1)[rank - 1])


def symmetric_interval(mean: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return mean, np.broadcast_to(half, mean.shape).copy()


class QuantileBoost:
    """Gradient-boosted conditional quantiles with calibration-set widening."""

    def __init__(self, seed: int):
        self.seed = seed

    def fit_predict(self, Xtr, Ytr, Xcal, Ycal, Xeval):
        means, halves, artifacts = [], [], []
        for j in range(Ytr.shape[1]):
            models = []
            preds = []
            for q in (0.05, 0.50, 0.95):
                model = HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, max_iter=180, max_leaf_nodes=31,
                    learning_rate=0.08, l2_regularization=1.0,
                    random_state=self.seed + j,
                ).fit(Xtr, Ytr[:, j])
                models.append(model)
                preds.append((model.predict(Xcal), model.predict(Xeval)))
            lo_cal, med_cal, hi_cal = [p[0] for p in preds]
            lo_eval, med_eval, hi_eval = [p[1] for p in preds]
            correction = conformal_quantile(np.maximum.reduce((lo_cal - Ycal[:, j], Ycal[:, j] - hi_cal, np.zeros(len(Ycal)))) )
            means.append(med_eval)
            # Symmetric bars retain Ketan's common metric format and cover the
            # conformalized (potentially asymmetric) quantile interval.
            halves.append(np.maximum(med_eval - lo_eval, hi_eval - med_eval) + correction)
            artifacts.append(models)
        self.models = artifacts
        return np.column_stack(means), np.column_stack(halves)


class ApproximateGP:
    """Scalable RBF Gaussian process via a Nyström feature approximation."""

    def __init__(self, seed: int, n_components: int = 384):
        self.seed, self.n_components = seed, n_components

    def fit_predict(self, Xtr, Ytr, Xcal, Ycal, Xeval):
        self.x_scaler = StandardScaler().fit(Xtr)
        xtr, xcal, xeval = (self.x_scaler.transform(x) for x in (Xtr, Xcal, Xeval))
        gamma = 1.0 / xtr.shape[1]
        self.kernel_map = Nystroem(
            kernel="rbf", gamma=gamma, n_components=min(self.n_components, len(Xtr)),
            random_state=self.seed,
        )
        ztr = self.kernel_map.fit_transform(xtr)
        zcal, zeval = self.kernel_map.transform(xcal), self.kernel_map.transform(xeval)
        self.models, means, halves = [], [], []
        for j in range(Ytr.shape[1]):
            model = BayesianRidge(compute_score=True).fit(ztr, Ytr[:, j])
            mu_cal, std_cal = model.predict(zcal, return_std=True)
            mu_eval, std_eval = model.predict(zeval, return_std=True)
            k = conformal_quantile(np.abs(Ycal[:, j] - mu_cal) / np.maximum(std_cal, 1e-8))
            self.models.append(model)
            means.append(mu_eval)
            halves.append(k * std_eval)
        return np.column_stack(means), np.column_stack(halves)


class RadialMixtureOfExperts:
    """Three locally trained boosted-tree experts softly blended in radius."""

    def __init__(self, seed: int, centers=(0.30, 0.50, 0.70), bandwidth=0.14):
        self.seed, self.centers, self.bandwidth = seed, np.asarray(centers), bandwidth

    def gates(self, r):
        raw = np.exp(-0.5 * ((np.asarray(r)[:, None] - self.centers[None, :]) / self.bandwidth) ** 2)
        return raw / raw.sum(axis=1, keepdims=True)

    def fit_predict(self, Xtr, Ytr, Xcal, Ycal, Xeval):
        self.models = []
        train_gate, cal_gate, eval_gate = (self.gates(x[:, -1]) for x in (Xtr, Xcal, Xeval))
        means = []
        for j in range(Ytr.shape[1]):
            experts = []
            for k in range(len(self.centers)):
                expert = HistGradientBoostingRegressor(
                    max_iter=160, max_leaf_nodes=24, learning_rate=0.07,
                    l2_regularization=2.0, random_state=self.seed + j * 17 + k,
                ).fit(Xtr, Ytr[:, j], sample_weight=train_gate[:, k])
                experts.append(expert)
            self.models.append(experts)
            expert_cal = np.column_stack([m.predict(Xcal) for m in experts])
            expert_eval = np.column_stack([m.predict(Xeval) for m in experts])
            means.append(np.sum(cal_gate * expert_cal, axis=1))
        mean_cal = np.column_stack(means)
        mean_eval = np.column_stack([
            np.sum(eval_gate * np.column_stack([m.predict(Xeval) for m in experts]), axis=1)
            for experts in self.models
        ])
        halves = np.array([conformal_quantile(np.abs(Ycal[:, j] - mean_cal[:, j])) for j in range(Ytr.shape[1])])
        return mean_eval, np.tile(halves, (len(Xeval), 1))


def evaluate_one(name, mean, half, y_eval, table_eval):
    metrics = ketan.metrics_table(y_eval, {name: (mean, half)})
    pred = table_eval[["case", "member", "radius", "r_over_a"]].copy()
    for j, target in enumerate(TARGETS):
        pred[f"{target}_true"] = table_eval[target].to_numpy()
        center, err_lo, err_hi = ketan.to_gb(mean[:, j], half[:, j])
        pred[f"{target}_pred"] = center
        pred[f"{target}_err_lo"] = err_lo
        pred[f"{target}_err_hi"] = err_hi
    dest = MODEL_DIRS[name] / "results"
    dest.mkdir(exist_ok=True)
    metrics.to_csv(dest / "validation_metrics.csv")
    pred.to_csv(dest / "validation_predictions.csv", index=False)
    return metrics


def main():
    OUT.mkdir(exist_ok=True)
    table = pd.read_parquet(DATA)
    bad = (table.Q_e < 0) | (table.Q_i < 0)
    table = table.loc[~bad].copy()
    tr_ids, cal_ids, val_ids = ketan.split(table, seed=0)
    ix = {k: table.index.get_indexer(v) for k, v in (("train", tr_ids), ("cal", cal_ids), ("val", val_ids))}
    X = feature_table(table)
    Y = np.arcsinh(table[TARGETS].to_numpy(dtype=float))
    Xtr, Xcal, Xval = (X.iloc[ix[k]].to_numpy(float) for k in ("train", "cal", "val"))
    Ytr, Ycal, Yval = (Y[ix[k]] for k in ("train", "cal", "val"))
    table_val = table.iloc[ix["val"]]
    models = {
        "gradient_boosted_quantiles": QuantileBoost(0),
        "radius_local_gaussian_process": ApproximateGP(0),
        "per_radius_polynomial_ridge": ketan.RadiusBaseline(degree=2),
        "radial_mixture_of_experts": RadialMixtureOfExperts(0),
    }
    all_metrics = []
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        if name == "per_radius_polynomial_ridge":
            # Ketan's fitted per-radius ridge baseline uses the same fixed split.
            model.fit(X.iloc[ix["train"]], Ytr, X.iloc[ix["cal"]], Ycal)
            mean, half = model.interval(X.iloc[ix["val"]])
            dest = MODEL_DIRS[name] / "results"
            dest.mkdir(exist_ok=True)
            joblib.dump(model, dest / "model.joblib")
        else:
            mean, half = model.fit_predict(Xtr, Ytr, Xcal, Ycal, Xval)
            dest = MODEL_DIRS[name] / "results"
            dest.mkdir(exist_ok=True)
            joblib.dump(model, dest / "model.joblib")
        all_metrics.append(evaluate_one(name, mean, half, Yval, table_val))
        print(all_metrics[-1].round(4).to_string(), flush=True)

    # The existing CVAE run produced these baseline rows on this exact split;
    # retain those and its CVAE rows in the unified apples-to-apples table.
    prior_path = HERE / "01_cvae_ensemble" / "results" / "validation_metrics.csv"
    prior = pd.read_csv(prior_path)
    trained = pd.concat(all_metrics)
    comparison = pd.concat([prior.set_index(["model", "output"]), trained]).sort_index()
    comparison.to_csv(OUT / "all_models_validation_metrics.csv")
    summary = {
        "seed": 0, "bad_rows_removed": int(bad.sum()), "n_train": len(tr_ids),
        "n_calibration": len(cal_ids), "n_validation": len(val_ids),
        "feature_columns": FEATURES, "targets": TARGETS,
        "interval_level": 0.90,
        "interval_calibration": "held-out split conformal; quantile model widens its conditional quantile band",
        "gp_approximation": "RBF Nyström features with Bayesian ridge posterior variance (384 components)",
        "validation_only": True,
    }
    (OUT / "comparison_info.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nCombined results: {OUT / 'all_models_validation_metrics.csv'}")
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    main()
