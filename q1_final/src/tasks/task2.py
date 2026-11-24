"""Task 2: surrogates of TGLF on the 5,000-run scan (11 inputs -> Q_e, Q_i, Gamma_e on the arcsinh scale).

One split for every model (seed 0, 70 / 15 / 15). Models: training mean, linear, degree-2 ridge, random forest, gradient
boosting, a tanh MLP (Jaden's best architecture from his 30-model benchmark), and Ketan's VAE. Scored on the test set and
on the 43 SAT3 cases; learning curve for the VAE and linear regression; timing per case.

Outputs (results/task2/): metrics.csv / accuracy.tex, learning_curve.csv / .pdf, speed.csv, parity_vae.pdf.
"""

import time

import numpy as np
import pandas as pd
import torch

from ..data.load import load_sat3, load_scan_db
from ..eval.metrics import score
from ..features.features import SCAN_FEATURES, TARGETS, make_features, make_targets, split_scan
from ..models.baselines import PointBaseline
from ..models.cvae import Scaler, train_vae
from ..viz import plots
from .common import save_table, timer, train_options

TGLF_SECONDS = 0.3025  # median TGLF time per run in the scan (Section 2 of the report)


class VAESurrogate:
    def __init__(self, settings, seed=0, **train):
        self.settings, self.seed, self.train = settings, seed, train

    def fit(self, X, Y, X_stop, Y_stop):
        self.scaler = Scaler().fit(X, Y)
        s = self.scaler
        self.model, self.epoch = train_vae(self.seed, s.x(X), s.y(Y), s.x(X_stop), s.y(Y_stop), **self.settings, **self.train)
        return self

    def predict(self, X):
        with torch.no_grad():
            return self.scaler.unscale_y(self.model.predict(self.scaler.x(X)))


def microseconds_per_case(predict, X, repeats):
    predict(X)
    start = time.perf_counter()
    for _ in range(repeats):
        predict(X)
    return (time.perf_counter() - start) / repeats / len(X) * 1e6


def run(cfg):
    out, p = cfg.out("task2"), cfg.params
    seed = p["seed"]
    scan, sat3 = load_scan_db(cfg), load_sat3(cfg)
    X, Y = make_features(scan, SCAN_FEATURES), pd.DataFrame(make_targets(scan), index=scan.index, columns=TARGETS)
    train, val, test = split_scan(scan.index, seed)
    X_sat3, Y_sat3 = make_features(sat3, SCAN_FEATURES), make_targets(sat3)
    print(f"  scan: {len(train)} train / {len(val)} validation / {len(test)} test; SAT3: {len(sat3)} cases")

    models, fit_seconds = {}, {}
    for name in p["task2"]["baselines"]:
        start = time.perf_counter()
        options = {"mlp_hidden": p["task2"]["mlp_hidden"]} if name == "mlp" else {}
        models[name] = PointBaseline(name, seed, p["level"], **options).fit(X.loc[train], Y.loc[train].values, X.loc[val], Y.loc[val].values)
        fit_seconds[name] = time.perf_counter() - start
    with timer("VAE"):
        start = time.perf_counter()
        models["vae"] = VAESurrogate(p["task2"]["vae"], seed, **train_options(cfg)).fit(X.loc[train], Y.loc[train].values,
                                                                                         X.loc[val], Y.loc[val].values)
        fit_seconds["vae"] = time.perf_counter() - start

    parts = {}
    for name, model in models.items():
        parts[name, "test"] = score(Y.loc[test].values, model.predict(X.loc[test]), TARGETS)
        parts[name, "SAT3"] = score(Y_sat3, model.predict(X_sat3), TARGETS)
    metrics = pd.concat(parts, names=["model", "set"])
    save_table(metrics, out, "metrics")
    accuracy = metrics.xs("test", level="set")[["R2 (arcsinh)", "R2 (gB)"]].unstack("output")
    accuracy = accuracy.reindex(columns=[(m, t) for m in ["R2 (arcsinh)", "R2 (gB)"] for t in TARGETS])
    accuracy.columns = [f"{t} {m.split()[1]}" for m, t in accuracy.columns]
    accuracy = accuracy.reindex(list(models))
    save_table(accuracy, out, "accuracy", latex=True)
    print(accuracy.round(3).to_string())

    rows = []
    for n in p["task2"]["learning_curve_sizes"]:
        subset = train[:min(n, len(train))]
        for name in ["linear", "vae"]:
            model = (PointBaseline("linear", seed, p["level"]).fit(X.loc[subset], Y.loc[subset].values, X.loc[val], Y.loc[val].values)
                     if name == "linear" else
                     VAESurrogate(p["task2"]["vae"], seed, **train_options(cfg)).fit(X.loc[subset], Y.loc[subset].values, X.loc[val], Y.loc[val].values))
            s = score(Y.loc[test].values, model.predict(X.loc[test]), TARGETS)
            rows += [{"n": len(subset), "model": name, "output": t, "RMSE (arcsinh)": s.loc[t, "RMSE (arcsinh)"]} for t in TARGETS]
    curve = pd.DataFrame(rows)
    save_table(curve, out, "learning_curve", index=False)
    plots.learning_curve(out / "learning_curve.pdf", curve[curve["model"] == "vae"], {}, TARGETS, "Task 2 VAE: test error against training runs")

    X_test = X.loc[test]
    speed = pd.DataFrame({
        "fit (s)": fit_seconds,
        "batched (us/case)": {n: microseconds_per_case(m.predict, X_test, 20) for n, m in models.items() if n in ("linear", "mlp", "vae")},
        "single (us/case)": {n: microseconds_per_case(m.predict, X_test.iloc[:1], 200) for n, m in models.items() if n in ("linear", "mlp", "vae")},
    })
    speed["speed-up over TGLF, batched"] = TGLF_SECONDS * 1e6 / speed["batched (us/case)"]
    save_table(speed, out, "speed")
    plots.parity(out / "parity_vae.pdf", Y.loc[test].values, models["vae"].predict(X_test), TARGETS, "Task 2 VAE on the 750 test runs")
    np.save(out / "test_index.npy", np.asarray(test))
