"""Task 6: how much data does the Task 5 surrogate need, and is it already better than TGLF's own numerical spread?

Learning curve: CVAE ensembles (5 members) trained on nested random subsets of the Task 5 training part, stopped and
calibrated on the fixed calibration set, scored on the validation set. Fits err = a N^-b (power law) and err = c + a N^-b
(power law with a floor). TGLF's own spread: the same inputs run at NBASIS 12/12 and 16/16 (set nbasis_check).

Outputs (results/task6/): learning_curve.csv / .pdf, fits.csv / .tex, tglf_spread.csv, edge_share.csv.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

from ..data.load import load_set, load_team
from ..eval.metrics import score
from ..features.features import D3D_FEATURES, TARGETS, drop_negative_q, make_features, make_targets, split_d3d
from ..viz import plots
from .common import save_table, timer
from .task5 import fit_task5


def floor_law(n, log_a, b, c):
    return np.log(c + np.exp(log_a) * n ** -b)


def fit_curve(n, err):
    """Power law by least squares in log-log, then the floored law started from it; returns both and the cases to halve."""
    A = np.column_stack([np.ones(len(n)), -np.log(n)])
    (log_a, b), *_ = np.linalg.lstsq(A, np.log(err), rcond=None)
    try:
        with warnings.catch_warnings():  # few sizes leave the parameter covariance undefined; only the fit is used
            warnings.simplefilter("ignore", OptimizeWarning)
            (fa, fb, fc), _ = curve_fit(floor_law, n, np.log(err), p0=[log_a, b, 1e-3], bounds=([-20, 0, 0], [20, 5, 1]))
    except (RuntimeError, ValueError):
        fa, fb, fc = log_a, b, 0.0
    return {"a": np.exp(log_a), "b": b, "floor a": np.exp(fa), "floor b": fb, "floor c": fc}


def run(cfg):
    out, p = cfg.out("task6"), cfg.params
    team, _ = drop_negative_q(load_team(cfg))
    train, cal, val = split_d3d(team, p["seed"])
    X_val, Y_val = make_features(team.loc[val], D3D_FEATURES), make_targets(team.loc[val])
    sizes = sorted({len(train) if s == "all" else min(int(s), len(train)) for s in p["task6"]["sizes"]})
    rows = []
    for repeat in range(p["task6"]["repeats"]):
        order = train[np.random.default_rng(repeat).permutation(len(train))]
        for n in sizes:
            with timer(f"n = {n}, repeat {repeat}"):
                ens = fit_task5(cfg, team, order[:n], cal, n_members=p["task6"]["n_members"], first_seed=p["task6"]["n_members"] * repeat)
            mean, half = ens.interval(X_val)
            s = score(Y_val, mean, TARGETS)
            for j, t in enumerate(TARGETS):
                rows.append({"n": n, "repeat": repeat, "output": t, "RMSE (arcsinh)": s.loc[t, "RMSE (arcsinh)"],
                             "90% coverage": np.mean(np.abs(Y_val[:, j] - mean[:, j]) <= half[:, j]), "mean stopping epoch": np.mean(ens.epochs)})
    curve = pd.DataFrame(rows)
    save_table(curve, out, "learning_curve", index=False)

    fits = {}
    for t in TARGETS:
        c = curve[curve["output"] == t]
        if c["n"].nunique() >= 3:
            fits[t] = fit_curve(c["n"].values.astype(float), c["RMSE (arcsinh)"].values)
    fit_table = pd.DataFrame(fits).T
    if len(fit_table):
        now = curve[curve["n"] == max(sizes)].groupby("output")["RMSE (arcsinh)"].mean()
        fit_table["RMSE at full size"] = now
        fit_table["cases to halve (power law)"] = max(sizes) * 2 ** (1 / fit_table["b"])
    save_table(fit_table, out, "fits", latex=True)
    print(fit_table.round(3).to_string())
    plots.learning_curve(out / "learning_curve.pdf", curve, {t: (f["floor a"], f["floor b"], f["floor c"]) for t, f in fits.items()}, TARGETS,
                         "Task 6: validation error against training cases (dashed: power law with floor, dotted: the floor)")

    nb = load_set(cfg, "nbasis_check")
    if len(nb):
        nb["setting"] = nb["NBASIS_MAX"].astype(int)
        keys = ["RMIN_LOC", "RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "XNUE"]
        pairs = nb[nb["setting"] == 12].merge(nb[nb["setting"] == 16], on=keys, suffixes=("_12", "_16"))
        pairs = pairs[(pairs[["Q_e_12", "Q_i_12", "Q_e_16", "Q_i_16"]] > 0).all(axis=1)]
        diff = np.column_stack([np.arcsinh(pairs[f"{t}_16"]) - np.arcsinh(pairs[f"{t}_12"]) for t in TARGETS])
        rel = np.column_stack([np.abs(pairs[f"{t}_16"] / pairs[f"{t}_12"] - 1) for t in TARGETS])
        spread = pd.DataFrame({"TGLF NBASIS 16 vs 12, RMSE (arcsinh)": np.sqrt(np.mean(diff ** 2, axis=0)),
                               "TGLF median relative change (%)": 100 * np.median(rel, axis=0),
                               "surrogate validation RMSE (arcsinh)": curve[curve["n"] == max(sizes)].groupby("output")["RMSE (arcsinh)"].mean()
                               .reindex(TARGETS).values}, index=pd.Index(TARGETS, name="output"))
        spread.attrs["pairs"] = len(pairs)
        save_table(spread, out, "tglf_spread", latex=True)
        print(f"  {len(pairs)} NBASIS pairs\n" + spread.round(3).to_string())

    # Which radii carry the error? Share of the validation squared error at the edge (r/a >= 0.65), full-size ensemble.
    v = team.loc[val]
    sq = (Y_val - mean) ** 2
    edge = (v["r_over_a"] >= 0.65).values
    save_table(pd.DataFrame({"share of squared error at r/a >= 0.65": sq[edge].sum(axis=0) / sq.sum(axis=0),
                             "share of validation runs at r/a >= 0.65": edge.mean()}, index=TARGETS), out, "edge_share")
