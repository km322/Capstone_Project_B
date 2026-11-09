"""Shared code for Tasks 5-7: a DIII-D TGLF surrogate with error bars.

Surrogate  = ensemble of small neural networks (sklearn MLPRegressor), each trained on a
             bootstrap resample. The spread of the ensemble is the model uncertainty.
Error bar  = sqrt(ensemble variance + noise^2), then multiplied by one factor per output that
             is calibrated on the validation set so that the bars are honest there.
Baseline   = degree-2 polynomial ridge regression; its error bar is one constant per output
             (the validation RMS residual).
"""
from __future__ import annotations

import glob
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 0
TARGETS = ["log10_Q_e", "log10_Q_i", "Gamma_e"]
FLUX_OF = {"log10_Q_e": "Q_e", "log10_Q_i": "Q_i", "Gamma_e": "Gamma_e"}
VARIED = ["RLTS_1", "RLTS_2", "RLNS_1", "TAUS_2", "XNUE"]
FEATS_BASE = ["RMIN_LOC", "RLTS_1", "RLTS_2", "RLNS_1", "TAUS_2", "log10_XNUE"]
FEATS_QS = FEATS_BASE + ["Q_LOC", "SHEAR"]
# TGLF's own numerical-settings scatter is ~5% -> in log10 units that is log10(1.05)
TGLF_FLOOR_LOG = np.log10(1.05)


# ----------------------------------------------------------------------------- data ----
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "XNUE" in df:
        df["log10_XNUE"] = np.log10(df["XNUE"].astype(float).clip(lower=1e-10))
    if {"Q_PRIME_LOC", "RMIN_LOC", "Q_LOC"} <= set(df):
        # physical magnetic shear s = (r/q) dq/dr = Q_PRIME_LOC * (r/q)^2
        df["SHEAR"] = df["Q_PRIME_LOC"] * (df["RMIN_LOC"] / df["Q_LOC"]) ** 2
    for t, f in FLUX_OF.items():
        if f in df and t.startswith("log10"):
            df[t] = np.log10(df[f].where(df[f] > 0))
    return df


def clean(df: pd.DataFrame, name: str = "table") -> pd.DataFrame:
    """Drop cases with a missing flux or Q <= 0 (can't be logged, and are bad TGLF runs)."""
    need = [c for c in ["Q_e", "Q_i", "Gamma_e"] if c in df]
    bad = df[need].isna().any(axis=1)
    for q in ("Q_e", "Q_i"):
        if q in df:
            bad |= df[q] <= 0
    print(f"{name}: {len(df)} cases, dropping {int(bad.sum())} bad (missing or Q <= 0)")
    return add_features(df[~bad].reset_index(drop=True))


def load_table(path: str, name: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path) if path.endswith(".csv") else pd.read_csv(path, sep=r"\s+")
    return clean(df, name or os.path.basename(path))


def read_input_tglf(path: str) -> dict:
    """Parse KEY=VALUE lines of an input.tglf file (comments start with #)."""
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            if "=" not in line:
                continue
            k, v = (s.strip() for s in line.split("=", 1))
            try:
                out[k.upper()] = float(v.replace("d", "e").replace("D", "e"))
            except ValueError:
                out[k.upper()] = v
    return out


_ALIASES = {
    "RMIN_LOC": ["rmin_loc", "r/a", "r_a", "rho", "r", "rmin", "radius"],
    "Q_e": ["q_e", "qe", "q_elec", "qelec"],
    "Q_i": ["q_i", "qi", "q_ion", "qion"],
    "Gamma_e": ["gamma_e", "gammae", "g_e", "ge", "gamma", "pflux_e"],
}


def _rename_answers(ans: pd.DataFrame) -> pd.DataFrame:
    low = {c: re.sub(r"[\s\[\]()]", "", str(c)).lower() for c in ans.columns}
    ren = {}
    for std, al in _ALIASES.items():
        for c, lc in low.items():
            if lc in al and c not in ren:
                ren[c] = std
                break
    return ans.rename(columns=ren)


def read_answers(path: str) -> pd.DataFrame:
    """Read a *_answers.dat table. Accepts a header line (optionally starting with #)."""
    with open(path) as fh:
        lines = [l for l in fh if l.strip()]
    first = lines[0].lstrip("#").split()
    has_header = any(not re.match(r"^[-+0-9.eEdD]+$", tok) for tok in first)
    rows = [l.split() for l in lines[1:] if not l.lstrip().startswith("#")] if has_header \
        else [l.split() for l in lines if not l.lstrip().startswith("#")]
    cols = first if has_header else None
    ans = pd.DataFrame(rows, columns=cols)
    for c in ans.columns:
        num = pd.to_numeric(ans[c].astype(str).str.replace(r"[dD]", "e", regex=True), errors="coerce")
        if num.notna().all():
            ans[c] = num
    if not has_header:
        # no header: guess  [r/a, Q_e, Q_i, Gamma_e]  -- CHECK THIS against the file
        guess = ["RMIN_LOC", "Q_e", "Q_i", "Gamma_e"][: ans.shape[1]]
        ans.columns = guess + [f"col{i}" for i in range(len(guess), ans.shape[1])]
        print(f"WARNING {path}: no header, assumed columns {guess}")
    return _rename_answers(ans)


def load_profile_dir(d: str) -> pd.DataFrame:
    """One row per radius: inputs from every input.tglf under d, plus the TGLF answers."""
    files = sorted(glob.glob(os.path.join(d, "**", "input.tglf"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no input.tglf under {d}")
    inp = pd.DataFrame([{**read_input_tglf(f), "folder": os.path.relpath(os.path.dirname(f), d)}
                        for f in files])
    inp = inp.sort_values("RMIN_LOC").reset_index(drop=True)
    ans_files = sorted(glob.glob(os.path.join(d, "*answers*")))
    if ans_files:
        ans = read_answers(ans_files[0])
        flux = [c for c in ["Q_e", "Q_i", "Gamma_e"] if c in ans]
        if "RMIN_LOC" in ans:
            ans = ans.sort_values("RMIN_LOC").reset_index(drop=True)
            if len(ans) == len(inp) and np.allclose(ans.RMIN_LOC, inp.RMIN_LOC, atol=2e-3):
                inp[flux] = ans[flux].to_numpy()
            else:
                inp = pd.merge_asof(inp, ans[["RMIN_LOC"] + flux], on="RMIN_LOC",
                                    direction="nearest", tolerance=5e-3)
        elif len(ans) == len(inp):
            inp[flux] = ans[flux].to_numpy()      # same order as the sorted radii
        print(f"{d}: {len(inp)} radii, answers from {os.path.basename(ans_files[0])}: {flux}")
    else:
        print(f"{d}: {len(inp)} radii, no answers file found")
    return add_features(inp)


def split(df: pd.DataFrame, seed: int = SEED):
    """70 / 15 / 15: train / validation (tuning + calibration) / internal test."""
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.30, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, random_state=seed)
    return tr, va, te


# --------------------------------------------------------------------------- models ----
class Baseline:
    """Degree-2 polynomial ridge on standardized features; constant error bar per output."""

    def __init__(self, degree: int = 2):
        self.degree = degree

    def fit(self, X, Y, Xva=None, Yva=None):
        self.models = [make_pipeline(StandardScaler(), PolynomialFeatures(self.degree),
                                     RidgeCV(alphas=np.logspace(-4, 3, 30))).fit(X, Y[:, j])
                       for j in range(Y.shape[1])]
        Xs, Ys = (Xva, Yva) if Xva is not None else (X, Y)
        self.sigma = np.sqrt(np.mean((self.predict_mean(Xs) - Ys) ** 2, axis=0))
        return self

    def predict_mean(self, X):
        return np.column_stack([m.predict(X) for m in self.models])

    def predict(self, X):
        mu = self.predict_mean(X)
        return mu, np.broadcast_to(self.sigma, mu.shape).copy()


class EnsembleMLP:
    """Bootstrap ensemble of MLPs predicting all outputs at once (on standardized targets).

    predict() returns mean and sigma, where sigma^2 = ensemble variance + noise^2 and the
    result is scaled by `self.scale` (one factor per output, set by calibrate()).
    """

    def __init__(self, hidden=(64, 64), n_members=8, alpha=1e-4, max_iter=2000, seed=SEED):
        self.hidden, self.n_members, self.alpha = tuple(hidden), n_members, alpha
        self.max_iter, self.seed = max_iter, seed

    def fit(self, X, Y):
        t0 = time.perf_counter()
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.xs = StandardScaler().fit(X)
        self.ys = StandardScaler().fit(Y)
        Xs, Ys = self.xs.transform(X), self.ys.transform(Y)
        rng = np.random.default_rng(self.seed)
        self.members, oob_res = [], []
        for m in range(self.n_members):
            b = rng.integers(0, len(Xs), len(Xs))
            net = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                               learning_rate_init=3e-3, max_iter=self.max_iter,
                               early_stopping=True, validation_fraction=0.1,
                               n_iter_no_change=40, random_state=self.seed + m).fit(Xs[b], Ys[b])
            self.members.append(net)
            oob = np.setdiff1d(np.arange(len(Xs)), b)
            if len(oob):
                oob_res.append(net.predict(Xs[oob]).reshape(len(oob), -1) - Ys[oob])
        # noise term: out-of-bag residual variance of a single member (per output)
        r = np.vstack(oob_res) if oob_res else np.zeros((1, Y.shape[1]))
        self.noise_s = np.sqrt(np.mean(r ** 2, axis=0)) * 0.5   # rough: half of OOB rms
        self.scale = np.ones(Y.shape[1])
        self.train_time = time.perf_counter() - t0
        return self

    def _members(self, X):
        Xs = self.xs.transform(np.asarray(X, float))
        P = np.stack([m.predict(Xs).reshape(len(Xs), -1) for m in self.members])
        return P * self.ys.scale_ + self.ys.mean_            # (members, n, outputs)

    def predict(self, X, raw=False):
        P = self._members(X)
        mu = P.mean(0)
        var = P.var(0, ddof=1) + (self.noise_s * self.ys.scale_) ** 2
        s = np.sqrt(var)
        return (mu, s) if raw else (mu, s * self.scale)

    def calibrate(self, Xva, Yva):
        """Pick one factor per output so that the rms z-score on validation is 1."""
        mu, s = self.predict(Xva, raw=True)
        z = (Yva - mu) / s
        self.scale = np.sqrt(np.mean(z ** 2, axis=0))
        return self.scale


# -------------------------------------------------------------------------- metrics ----
def rmse(y, p):
    return float(np.sqrt(np.nanmean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    m = ~np.isnan(y)
    return float(1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))


def coverage(y, mu, s):
    """Fraction of true values inside +-1 sigma and +-2 sigma (ideal: 0.68, 0.95), rms z."""
    z = (np.asarray(y) - mu) / s
    z = z[~np.isnan(z)]
    return float(np.mean(np.abs(z) < 1)), float(np.mean(np.abs(z) < 2)), float(np.sqrt(np.mean(z ** 2)))


def verdict(c1, c2):
    if c1 < 0.58 or c2 < 0.88:
        return "too small"
    if c1 > 0.80 and c2 > 0.99:
        return "too large"
    return "about right"


def score_table(rows):
    """rows: list of (set name, model name, Y, mu, s). Returns a tidy DataFrame."""
    out = []
    for set_name, model_name, Y, mu, s in rows:
        for j, t in enumerate(TARGETS):
            c1, c2, rz = coverage(Y[:, j], mu[:, j], s[:, j])
            out.append(dict(set=set_name, model=model_name, output=t,
                            RMSE=rmse(Y[:, j], mu[:, j]), R2=r2(Y[:, j], mu[:, j]),
                            cover_1s=c1, cover_2s=c2, rms_z=rz, bars=verdict(c1, c2)))
    return pd.DataFrame(out)


def pct_error_from_log_rmse(e):
    """A log10 RMSE of e means a typical factor-error of 10**e."""
    return 100 * (10 ** e - 1)
