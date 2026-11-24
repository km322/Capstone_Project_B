"""Accuracy and error-bar metrics. Predictions and half-widths are on the arcsinh scale unless a name says gB."""

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import r2_score


def conformal_quantile(scores, level=0.90):
    """Finite-sample split-conformal quantile: the ceil((n + 1) * level)-th smallest score."""
    scores = np.asarray(scores, dtype=float)
    rank = min(len(scores), int(np.ceil((len(scores) + 1) * level)))
    return float(np.partition(scores, rank - 1)[rank - 1])


def to_gb(mean, half):
    """Arcsinh mean and half-width to gB: prediction, distance down to the lower bound, distance up to the upper bound."""
    center = np.sinh(mean)
    return center, center - np.sinh(mean - half), np.sinh(mean + half) - center


def score(Y_true, Y_pred, targets):
    """Per output: RMSE and R^2 on the arcsinh scale, R^2 in gB, median |error| in gB, median relative error of heat fluxes."""
    Y_true, Y_pred = np.asarray(Y_true, dtype=float), np.asarray(Y_pred, dtype=float)
    true, pred = np.sinh(Y_true), np.sinh(Y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.median(np.abs(pred - true) / np.abs(true), axis=0) * 100
    return pd.DataFrame({
        "RMSE (arcsinh)": np.sqrt(np.mean((Y_pred - Y_true) ** 2, axis=0)),
        "R2 (arcsinh)": [r2_score(Y_true[:, j], Y_pred[:, j]) for j in range(Y_true.shape[1])],
        "R2 (gB)": [r2_score(true[:, j], pred[:, j]) for j in range(Y_true.shape[1])],
        "median |error| (gB)": np.median(np.abs(pred - true), axis=0),
        "median rel. error (%)": [relative[j] if t.startswith("Q") else np.nan for j, t in enumerate(targets)],
    }, index=pd.Index(targets, name="output"))


def coverage(Y, mean, half):
    """Share of true values inside mean +- half, per output."""
    return np.mean(np.abs(np.asarray(Y) - mean) <= half, axis=0)


def coverage_curve(Y, mean, half90, levels, level=0.90):
    """Observed coverage at each nominal level, reading the calibrated 90% bar as 1.645 Gaussian sigmas."""
    scale = norm.ppf(0.5 + np.asarray(levels) / 2) / norm.ppf(0.5 + level / 2)
    return np.array([coverage(Y, mean, s * half90) for s in scale])


def interval_scores(Y, mean, half, targets):
    """score() plus 90% coverage, mean half-width and the Spearman rank correlation between bar width and |error|."""
    part = score(Y, mean, targets)
    Y = np.asarray(Y)
    part["90% coverage"] = coverage(Y, mean, half)
    part["mean half-width (arcsinh)"] = np.asarray(half).mean(axis=0)
    part["Spearman(width, |error|)"] = [spearmanr(half[:, j], np.abs(Y[:, j] - mean[:, j]))[0] if np.ptp(half[:, j]) > 0 else np.nan
                                        for j in range(Y.shape[1])]
    return part


def metrics_table(sets, intervals, targets):
    """One row per (set, model, output). sets: name -> Y; intervals: (set, model) -> (mean, half)."""
    parts = {(s, m): interval_scores(sets[s], mean, half, targets) for (s, m), (mean, half) in intervals.items()}
    return pd.concat(parts, names=["set", "model"])
