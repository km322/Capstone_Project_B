"""Baseline surrogates. Every model has fit(X, Y, X_cal, Y_cal) and interval(X) -> (mean, 90% half-width), arcsinh scale.

Point models get one constant half-width per output: the split-conformal quantile of |error| on the calibration set.
QuantileBoost, NystromGP and RadialMoE are Jaden's Task 5 proposals (task5/jaden/models/run_comparison.py); RadiusBaseline
is Ketan's per-radius polynomial ridge (task5/ketan/surrogate.py).
"""

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from ..eval.metrics import conformal_quantile


class MeanModel:
    def fit(self, X, Y):
        self.mean = np.asarray(Y).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean, (len(X), 1))


def point_model(name, seed=0, mlp_hidden=(96, 64)):
    """An unfitted scikit-learn regressor for a Task 2 / Task 5 baseline name."""
    models = {
        "mean": lambda: MeanModel(),
        "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "poly2_ridge": lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
        "random_forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "gradient_boosting": lambda: MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=seed)),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=tuple(mlp_hidden), activation="tanh", max_iter=3000,
                                                                    early_stopping=True, n_iter_no_change=50, random_state=seed)),
    }
    return models[name]()


class PointBaseline:
    """A point regressor (fitted on standardized arcsinh targets) with one constant conformal 90% half-width per output."""

    def __init__(self, name, seed=0, level=0.90, **options):
        self.name, self.level = name, level
        self.model = point_model(name, seed, **options)

    def fit(self, X, Y, X_cal, Y_cal):
        Y = np.asarray(Y)
        self.y_mean, self.y_scale = Y.mean(axis=0), Y.std(axis=0)
        self.model.fit(np.asarray(X, dtype=float), (Y - self.y_mean) / self.y_scale)
        errors = np.abs(np.asarray(Y_cal) - self.predict(X_cal))
        self.half = np.array([conformal_quantile(errors[:, j], self.level) for j in range(errors.shape[1])])
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float)) * self.y_scale + self.y_mean

    def interval(self, X):
        mean = self.predict(X)
        return mean, np.tile(self.half, (len(mean), 1))


class RadiusBaseline(PointBaseline):
    """Polynomial ridge fitted separately at each database radius on the varied inputs, linear in r/a between radii.
    Expects RMIN_LOC to be the last column of X."""

    def __init__(self, degree=2, level=0.90):
        self.level = level
        self.model = make_pipeline(StandardScaler(), PolynomialFeatures(degree), Ridge(alpha=1.0))

    def fit(self, X, Y, X_cal, Y_cal):
        X, Y = np.asarray(X, dtype=float), np.asarray(Y)
        self.y_mean, self.y_scale = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
        r = X[:, -1]
        self.radii = np.unique(r)
        self.models = [clone(self.model).fit(X[r == x, :-1], Y[r == x]) for x in self.radii]
        errors = np.abs(np.asarray(Y_cal) - self.predict(X_cal))
        self.half = np.array([conformal_quantile(errors[:, j], self.level) for j in range(errors.shape[1])])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        r, x = X[:, -1], X[:, :-1]
        each = np.stack([model.predict(x) for model in self.models])
        j = np.clip(np.searchsorted(self.radii, r), 1, len(self.radii) - 1)
        w = np.clip((r - self.radii[j - 1]) / (self.radii[j] - self.radii[j - 1]), 0, 1)[:, None]
        rows = np.arange(len(r))
        return (1 - w) * each[j - 1, rows] + w * each[j, rows]


class QuantileBoost:
    """Gradient-boosted 5%, 50% and 95% quantiles per output, widened by split conformal on the calibration set."""

    def __init__(self, seed=0, level=0.90):
        self.seed, self.level = seed, level

    def fit(self, X, Y, X_cal, Y_cal):
        X, Y, X_cal, Y_cal = (np.asarray(a, dtype=float) for a in (X, Y, X_cal, Y_cal))
        self.models, self.correction = [], []
        tail = (1 - self.level) / 2
        for j in range(Y.shape[1]):
            models = [HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=180, max_leaf_nodes=31, learning_rate=0.08,
                                                    l2_regularization=1.0, random_state=self.seed + j).fit(X, Y[:, j])
                      for q in (tail, 0.5, 1 - tail)]
            lo, _, hi = (m.predict(X_cal) for m in models)
            self.correction.append(conformal_quantile(np.maximum.reduce((lo - Y_cal[:, j], Y_cal[:, j] - hi, np.zeros(len(Y_cal)))), self.level))
            self.models.append(models)
        return self

    def interval(self, X):
        X = np.asarray(X, dtype=float)
        means, halves = [], []
        for models, c in zip(self.models, self.correction):
            lo, med, hi = (m.predict(X) for m in models)
            means.append(med)
            halves.append(np.maximum(med - lo, hi - med) + c)  # symmetric bar that covers the conformalized band
        return np.column_stack(means), np.column_stack(halves)


class NystromGP:
    """Approximate RBF Gaussian process: Nystroem features + Bayesian ridge, bars = conformal k * posterior std."""

    def __init__(self, seed=0, n_components=384, level=0.90):
        self.seed, self.n_components, self.level = seed, n_components, level

    def fit(self, X, Y, X_cal, Y_cal):
        X, Y, X_cal, Y_cal = (np.asarray(a, dtype=float) for a in (X, Y, X_cal, Y_cal))
        self.scaler = StandardScaler().fit(X)
        self.features = Nystroem(kernel="rbf", gamma=1.0 / X.shape[1], n_components=min(self.n_components, len(X)), random_state=self.seed)
        z, z_cal = self.features.fit_transform(self.scaler.transform(X)), None
        z_cal = self.features.transform(self.scaler.transform(X_cal))
        self.models, self.k = [], []
        for j in range(Y.shape[1]):
            model = BayesianRidge().fit(z, Y[:, j])
            mu, std = model.predict(z_cal, return_std=True)
            self.k.append(conformal_quantile(np.abs(Y_cal[:, j] - mu) / np.maximum(std, 1e-8), self.level))
            self.models.append(model)
        return self

    def interval(self, X):
        z = self.features.transform(self.scaler.transform(np.asarray(X, dtype=float)))
        out = [m.predict(z, return_std=True) for m in self.models]
        return np.column_stack([mu for mu, _ in out]), np.column_stack([k * std for (_, std), k in zip(out, self.k)])


class RadialMoE:
    """Three boosted-tree experts, each weighted toward one radius (Gaussian gates in r/a), blended by the same gates.
    Expects RMIN_LOC to be the last column of X."""

    def __init__(self, seed=0, centers=(0.30, 0.50, 0.70), bandwidth=0.14, level=0.90):
        self.seed, self.centers, self.bandwidth, self.level = seed, np.asarray(centers), bandwidth, level

    def gates(self, r):
        raw = np.exp(-0.5 * ((np.asarray(r)[:, None] - self.centers[None, :]) / self.bandwidth) ** 2)
        return raw / raw.sum(axis=1, keepdims=True)

    def fit(self, X, Y, X_cal, Y_cal):
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        gate = self.gates(X[:, -1])
        self.models = [[HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=24, learning_rate=0.07, l2_regularization=2.0,
                                                      random_state=self.seed + j * 17 + k).fit(X, Y[:, j], sample_weight=gate[:, k])
                        for k in range(len(self.centers))] for j in range(Y.shape[1])]
        errors = np.abs(np.asarray(Y_cal) - self.predict(X_cal))
        self.half = np.array([conformal_quantile(errors[:, j], self.level) for j in range(errors.shape[1])])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        gate = self.gates(X[:, -1])
        return np.column_stack([np.sum(gate * np.column_stack([m.predict(X) for m in experts]), axis=1) for experts in self.models])

    def interval(self, X):
        mean = self.predict(X)
        return mean, np.tile(self.half, (len(mean), 1))


def make_baseline(name, seed=0, level=0.90, **options):
    """A Task 5 baseline by config name."""
    if name == "radius_poly2_ridge":
        return RadiusBaseline(2, level)
    if name == "quantile_boost":
        return QuantileBoost(seed, level)
    if name == "nystrom_gp":
        return NystromGP(seed, level=level)
    if name == "radial_moe":
        return RadialMoE(seed, level=level)
    return PointBaseline(name, seed, level, **options)
