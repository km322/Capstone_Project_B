"""Benchmark 30 distinct regression approaches for the TGLF task2 dataset.

Run from the repository root or this directory with: python benchmark_30_models.py
The validation set selects the five finalists. The test set is evaluated only
after selection. Results are written under task2/jaden/outputs/model_benchmark/.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lars,
    Lasso,
    LassoLars,
    LinearRegression,
    OrthogonalMatchingPursuit,
    Ridge,
    SGDRegressor,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVR, SVR
from sklearn.tree import DecisionTreeRegressor

SEED = 42
TARGETS = ["Q_i", "Q_e", "Gamma_e"]
DATA = Path(__file__).resolve().parent / "scan_db_tglf_table.csv"
OUT = Path(__file__).resolve().parent / "outputs" / "model_benchmark"
OUT.mkdir(parents=True, exist_ok=True)


def load_split():
    data = pd.read_csv(DATA)
    input_columns = [
        "RLTS_e", "RLTS_i", "RLNS_e", "RLNS_i", "TAUS_i", "XNUE",
        "Q_LOC", "Q_PRIME_LOC", "KAPPA_LOC", "DRMAJDX_LOC", "RMIN_LOC", "MASS_i",
    ]
    cols = input_columns + TARGETS
    numeric = data[cols].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric).all(axis=1)
    valid &= numeric[["Q_i", "Q_e"]].ge(0).all(axis=1)
    valid &= numeric[["XNUE", "RMIN_LOC", "Q_LOC"]].gt(0).all(axis=1)
    data, numeric = data.loc[valid].reset_index(drop=True), numeric.loc[valid].reset_index(drop=True)

    features = numeric[input_columns].copy()
    features["log10_XNUE"] = np.log10(features.pop("XNUE"))
    features["SHEAR"] = features.pop("Q_PRIME_LOC") * (features["RMIN_LOC"] / features["Q_LOC"]) ** 2
    features = features.drop(columns=["RLNS_i"])  # duplicate of RLNS_e in this database
    y = numeric[TARGETS]
    train, holdout = train_test_split(np.arange(len(data)), test_size=0.30, random_state=SEED)
    val, test = train_test_split(holdout, test_size=0.50, random_state=SEED)
    splits = pd.DataFrame({"case": data["case"], "split": "train"})
    splits.loc[val, "split"] = "validation"
    splits.loc[test, "split"] = "test"
    splits.to_csv(OUT / "split_assignments.csv", index=False)
    return features, y, train, val, test


def scaled(estimator):
    """Fit scaled inputs and independently standardized target columns."""
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), estimator),
        transformer=StandardScaler(),
    )


def multi(estimator, **kwargs):
    return scaled(MultiOutputRegressor(estimator, **kwargs))


def candidates():
    tree = DecisionTreeRegressor(max_depth=12, min_samples_leaf=3, random_state=SEED)
    rf = RandomForestRegressor(n_estimators=160, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    et = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    gb = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, loss="huber", random_state=SEED)
    mlp = scaled(MLPRegressor(hidden_layer_sizes=(96, 64), activation="tanh", alpha=0.003,
                              max_iter=450, early_stopping=True, n_iter_no_change=25, random_state=SEED))

    models = [
        ("01 Linear Regression", scaled(LinearRegression())),
        ("02 Ridge Regression", scaled(Ridge(alpha=10.0))),
        ("03 Lasso Regression", scaled(Lasso(alpha=0.01, max_iter=10000))),
        ("04 Elastic Net", scaled(ElasticNet(alpha=0.01, l1_ratio=0.35, max_iter=10000, random_state=SEED))),
        ("05 Bayesian Ridge", multi(BayesianRidge())),
        ("06 Huber Regression", multi(HuberRegressor(max_iter=500))),
        ("07 SGD Regression", multi(SGDRegressor(loss="huber", alpha=0.0005, max_iter=3000, tol=1e-4, random_state=SEED))),
        ("08 Lars", multi(Lars(n_nonzero_coefs=10))),
        ("09 Lasso Lars", multi(LassoLars(alpha=0.01, max_iter=1000))),
        ("10 Orthogonal Matching Pursuit", multi(OrthogonalMatchingPursuit(n_nonzero_coefs=8))),
        ("11 Partial Least Squares", scaled(PLSRegression(n_components=6, max_iter=500))),
        ("12 K Neighbors Uniform", scaled(KNeighborsRegressor(n_neighbors=18, weights="uniform", n_jobs=-1))),
        ("13 K Neighbors Distance", scaled(KNeighborsRegressor(n_neighbors=18, weights="distance", n_jobs=-1))),
        ("14 SVR RBF", multi(SVR(C=30, epsilon=0.08, kernel="rbf", gamma="scale"), n_jobs=-1)),
        ("15 SVR Linear", multi(SVR(C=10, epsilon=0.08, kernel="linear"), n_jobs=-1)),
        ("16 Nu Support Vector Regression", multi(NuSVR(C=20, nu=0.35, kernel="rbf", gamma="scale"), n_jobs=-1)),
        ("17 Kernel Ridge RBF", scaled(KernelRidge(alpha=0.5, kernel="rbf", gamma=0.08))),
        ("18 Gaussian Process", scaled(GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, n_restarts_optimizer=0, random_state=SEED))),
        ("19 Decision Tree", multi(tree)),
        ("20 Random Forest", scaled(rf)),
        ("21 Extra Trees", scaled(et)),
        ("22 Gradient Boosting", multi(gb, n_jobs=-1)),
        ("23 Hist Gradient Boosting", multi(HistGradientBoostingRegressor(
            max_iter=180, max_leaf_nodes=20, learning_rate=0.06, l2_regularization=1.0, random_state=SEED))),
        ("24 AdaBoost", multi(AdaBoostRegressor(n_estimators=120, learning_rate=0.05, loss="exponential", random_state=SEED))),
        ("25 Bagging Trees", scaled(BaggingRegressor(estimator=tree, n_estimators=100, max_samples=0.85,
                                                       n_jobs=-1, random_state=SEED))),
        ("26 Voting Ensemble", multi(VotingRegressor(estimators=[
            ("rf", clone(rf)), ("extra", clone(et)), ("gb", clone(gb)),
        ], n_jobs=-1))),
        ("27 Stacking Ensemble", multi(StackingRegressor(
            estimators=[("rf", clone(rf)), ("extra", clone(et)), ("gb", clone(gb))],
            final_estimator=Ridge(alpha=10.0), n_jobs=-1, cv=3))),
        ("28 MLP Tanh", mlp),
        ("29 MLP ReLU", scaled(MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", alpha=0.01,
                                            learning_rate="adaptive", max_iter=450, early_stopping=True,
                                            n_iter_no_change=25, random_state=SEED))),
    ]

    # LightGBM is a distinct gradient-boosting implementation. Include if installed;
    # retain 30 candidates with a sklearn quantile tree-boosting model otherwise.
    try:
        from lightgbm import LGBMRegressor
        models.append(("30 LightGBM", multi(LGBMRegressor(
            n_estimators=250, learning_rate=0.04, num_leaves=20, max_depth=-1,
            verbosity=-1, n_jobs=-1, random_state=SEED), n_jobs=-1)))
    except ImportError:
        models.append(("30 Quantile Hist Gradient Boosting", multi(HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=180, max_leaf_nodes=20, learning_rate=0.06,
            l2_regularization=1.0, random_state=SEED))))
    assert len(models) == 30, f"Expected 30 distinct model approaches, got {len(models)}"
    return models


def score(y_true, y_pred, scales):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred, multioutput="raw_values"))
    return float(np.mean(rmse / scales)), rmse


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    X, y, train, val, test = load_split()
    X_train, X_val, X_test = X.iloc[train], X.iloc[val], X.iloc[test]
    y_train, y_val, y_test = y.iloc[train], y.iloc[val], y.iloc[test]
    scales = y_train.std(axis=0, ddof=0).to_numpy()
    rows, fitted = [], {}
    for name, model in candidates():
        start = time.perf_counter()
        try:
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
            prediction = np.asarray(model.predict(X_val))
            if prediction.ndim == 1:
                prediction = prediction.reshape(-1, 1)
            val_nrmse, val_rmse = score(y_val, prediction, scales)
            if not np.isfinite(val_nrmse):
                raise ValueError("non-finite validation score")
            fitted[name] = model
            rows.append({"model": name, "status": "ok", "validation_NRMSE": val_nrmse,
                         "validation_RMSE_Q_i": val_rmse[0], "validation_RMSE_Q_e": val_rmse[1],
                         "validation_RMSE_Gamma_e": val_rmse[2], "fit_seconds": fit_seconds,
                         "error": ""})
            print(f"{name}: validation NRMSE={val_nrmse:.4f}, fit={fit_seconds:.1f}s", flush=True)
        except Exception as exc:  # Keep the benchmark moving and record unsupported/failed methods.
            rows.append({"model": name, "status": "failed", "validation_NRMSE": np.nan,
                         "validation_RMSE_Q_i": np.nan, "validation_RMSE_Q_e": np.nan,
                         "validation_RMSE_Gamma_e": np.nan, "fit_seconds": time.perf_counter() - start,
                         "error": f"{type(exc).__name__}: {exc}"})
            print(f"{name}: FAILED ({type(exc).__name__}: {exc})", flush=True)

    ranking = pd.DataFrame(rows).sort_values("validation_NRMSE", ascending=True, na_position="last")
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking.to_csv(OUT / "validation_ranking.csv", index=False)
    finalists = ranking.loc[ranking.status.eq("ok"), "model"].head(5).tolist()
    if len(finalists) < 5:
        raise RuntimeError(f"Only {len(finalists)} models succeeded; cannot select five.")

    test_rows = []
    for rank, name in enumerate(finalists, 1):
        pred = np.asarray(fitted[name].predict(X_test))
        for j, target in enumerate(TARGETS):
            test_rows.append({"rank": rank, "model": name, "target": target,
                              "test_RMSE": float(np.sqrt(mean_squared_error(y_test.iloc[:, j], pred[:, j]))),
                              "test_R2": float(r2_score(y_test.iloc[:, j], pred[:, j]))})
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(OUT / "top5_test_metrics.csv", index=False)
    baseline_rows = []
    for baseline_name, prediction in [
        ("Mean baseline", np.tile(y_train.mean(axis=0).to_numpy(), (len(y_test), 1))),
        ("Linear regression", np.asarray(fitted["01 Linear Regression"].predict(X_test))),
    ]:
        for j, target in enumerate(TARGETS):
            baseline_rows.append({"model": baseline_name, "target": target,
                                  "test_RMSE": float(np.sqrt(mean_squared_error(y_test.iloc[:, j], prediction[:, j]))),
                                  "test_R2": float(r2_score(y_test.iloc[:, j], prediction[:, j]))})
    baseline_results = pd.DataFrame(baseline_rows)
    baseline_results.to_csv(OUT / "baseline_test_metrics.csv", index=False)
    failures = ranking.loc[ranking.status.eq("failed"), ["model", "error"]]
    failures.to_csv(OUT / "failed_models.csv", index=False)

    lines = [
        "30-model TGLF surrogate benchmark",
        "Selection: validation mean normalized RMSE; test data held out until top-five selection.",
        f"Data: {len(X)} usable rows; split train/validation/test = {len(train)}/{len(val)}/{len(test)}; seed={SEED}.",
        f"Distinct model approaches attempted: {len(ranking)}; successful: {len(fitted)}; failed: {len(failures)}.",
        "",
        "Top five by validation normalized RMSE:",
    ]
    for rank, name in enumerate(finalists, 1):
        valrow = ranking.loc[ranking.model.eq(name)].iloc[0]
        lines.append(f"{rank}. {name} — validation NRMSE {valrow.validation_NRMSE:.4f}")
        for row in test_results.loc[test_results.model.eq(name)].itertuples(index=False):
            lines.append(f"   {row.target}: test RMSE {row.test_RMSE:.4f}, R² {row.test_R2:.4f}")
    lines.extend(["", "Baseline test RMSE / R²:"])
    for row in baseline_results.itertuples(index=False):
        lines.append(f"{row.model}, {row.target}: {row.test_RMSE:.4f} / {row.test_R2:.4f}")
    if len(failures):
        lines.extend(["", "Failed models and reasons are recorded in failed_models.csv."])
    lines.extend(["", "Full validation ranking: validation_ranking.csv",
                  "Top-five held-out metrics: top5_test_metrics.csv",
                  "Baseline held-out metrics: baseline_test_metrics.csv"])
    (OUT / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
