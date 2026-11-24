"""Task 3: error bars. An ensemble of 10 conditional VAEs on the Task 2 split, with split-conformal 90% error bars
(k = 90th percentile of |error| / spread on the validation set), tested inside the training range (test set), on the nine
out-of-range sets, and by propagating input uncertainty for the DIII-D-like case. Also lists TGLF runs worth re-checking.

Outputs (results/task3/): coverage.csv / .tex, ood.csv, d3d_uq.csv, suspicious_runs.csv, calibration.pdf, ood_coverage.pdf.
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors

from ..data.load import load_d3d_uq, load_ood, load_scan_db
from ..eval.metrics import coverage, coverage_curve, interval_scores
from ..features.features import SCAN_FEATURES, TARGETS, make_features, make_targets, split_scan
from ..models.cvae import Ensemble
from ..viz import plots
from .common import save_table, timer, train_options

OOD_INPUT = {"ood_RLTS_1": "RLTS_e", "ood_RLTS_2": "RLTS_i", "ood_RLN": "RLNS_i", "ood_TAUS_2": "TAUS_i", "ood_XNUE": "log10_XNUE",
             "ood_Q_LOC": "Q_LOC", "ood_KAPPA_LOC": "KAPPA_LOC", "ood_DRMAJDX_LOC": "DRMAJDX_LOC", "ood_RMIN_LOC": "RMIN_LOC"}
UNCERTAINTY = {"RLTS_e": 0.10, "RLTS_i": 0.10, "RLNS_i": 0.10, "TAUS_i": 0.10, "XNUE": 0.20, "Q_LOC": 0.05, "Q_PRIME_LOC": 0.10}


def draw_inputs(ref, n, seed):
    """n copies of the reference case with each uncertain input drawn uniformly within its relative uncertainty."""
    rng = np.random.default_rng(seed)
    table = ref.loc[ref.index.repeat(n)].reset_index(drop=True)
    for name, rel in UNCERTAINTY.items():
        table[name] = ref[name].iloc[0] * (1 + rel * rng.uniform(-1, 1, n))
    table["RLNS_e"] = table["RLNS_i"]
    table["SHEAR"] = table["Q_PRIME_LOC"] * (table["RMIN_LOC"] / table["Q_LOC"]) ** 2
    return table


def run(cfg):
    out, p = cfg.out("task3"), cfg.params
    scan = load_scan_db(cfg)
    X, Y = make_features(scan, SCAN_FEATURES), make_targets(scan)
    Y = pd.DataFrame(Y, index=scan.index, columns=TARGETS)
    train, val, test = split_scan(scan.index, p["seed"])
    ensemble = Ensemble(SCAN_FEATURES, TARGETS, p["cvae"], p["task3"]["n_members"], p["seed"], p["level"])
    with timer(f"{ensemble.n_members} CVAEs"):
        ensemble.fit(X.loc[train], Y.loc[train].values, X.loc[val], Y.loc[val].values, **train_options(cfg))
    ensemble.save(out / "ensemble.pt")
    print(f"  k = {np.round(ensemble.k, 2)}")

    X_test, Y_test = X.loc[test], Y.loc[test].values
    mean, half = ensemble.interval(X_test)
    raw_half = 1.645 * half / ensemble.k
    single = ensemble.predict_members(X_test)[0]
    single_half = 1.645 * ensemble.own_spread(ensemble.members[0], X_test)
    cov = pd.DataFrame({"one CVAE, own spread": coverage(Y_test, single, single_half), "raw ensemble": coverage(Y_test, mean, raw_half),
                        "calibrated ensemble": coverage(Y_test, mean, half)}, index=TARGETS).T
    cov["k"] = [np.nan, np.nan, ", ".join(f"{k:.2f}" for k in ensemble.k)]
    save_table(cov, out, "coverage", latex=True, float_format="%.3f")
    test_scores = interval_scores(Y_test, mean, half, TARGETS)
    save_table(test_scores, out, "test_scores")
    print(test_scores[["RMSE (arcsinh)", "R2 (arcsinh)", "90% coverage", "Spearman(width, |error|)"]].round(3).to_string())
    levels = np.linspace(0.1, 0.99, 12)
    plots.calibration(out / "calibration.pdf", levels, coverage_curve(Y_test, mean, half, levels), TARGETS, "Task 3 CVAE ensemble, test set")

    ood = load_ood(cfg)
    low, high = X.loc[train].min(), X.loc[train].max()
    test_rmse, test_half = np.sqrt(np.mean((Y_test - mean) ** 2)), half.mean()
    flag_level = np.quantile(ensemble.interval(X.loc[val])[1].mean(axis=1), 0.95)
    rows = {"test (inside)": {"input pushed out": "none", "cases outside": 0, "coverage": coverage(Y_test, mean, half).mean(),
                              "error vs test": 1.0, "bar vs test": 1.0, "flagged": np.mean(half.mean(axis=1) > flag_level)}}
    for name, col in OOD_INPUT.items():
        t = ood[ood["set"] == name]
        Xo, Yo = make_features(t, SCAN_FEATURES), make_targets(t)
        m, h = ensemble.interval(Xo)
        rows[col] = {"input pushed out": col, "cases outside": int(((Xo < low) | (Xo > high)).any(axis=1).sum()),
                     "coverage": coverage(Yo, m, h).mean(), "error vs test": np.sqrt(np.mean((Yo - m) ** 2)) / test_rmse,
                     "bar vs test": h.mean() / test_half, "flagged": np.mean(h.mean(axis=1) > flag_level)}
    ood_table = pd.DataFrame(rows).T
    save_table(ood_table, out, "ood", latex=True)
    fig, ax = plots.plt.subplots(figsize=(4.2, 2.6))
    ax.barh(ood_table.index[::-1], ood_table["coverage"][::-1].astype(float), color="#2a78d6", height=0.65)
    ax.axvline(p["level"], ls="--", color=plots.REFERENCE, lw=1)
    ax.set_xlabel("share inside the 90% bar (all fluxes)")
    ax.set_title("Task 3: coverage inside and outside the training range")
    ax.grid(axis="y", visible=False)
    plots.save(fig, out / "ood_coverage.pdf")

    ref, uq = load_d3d_uq(cfg)
    draws = draw_inputs(ref, p["task3"]["n_draws"], p["seed"])
    draw_flux = np.sinh(ensemble.predict_members(make_features(draws, SCAN_FEATURES)).mean(axis=0))
    paired = np.sinh(ensemble.predict_members(make_features(uq, SCAN_FEATURES)).mean(axis=0))
    tglf = uq[TARGETS].values
    uq_rows = {}
    for label, flux in [("TGLF, 300 runs", tglf), (f"CVAE, {len(draws):,} draws", draw_flux), ("CVAE, same 300 inputs", paired)]:
        uq_rows[label] = {**{f"mean {t}": flux[:, j].mean() for j, t in enumerate(TARGETS)},
                          **{f"std/mean {t} (%)": 100 * flux[:, j].std() / flux[:, j].mean() for j, t in enumerate(TARGETS)}}
    uq_table = pd.DataFrame(uq_rows).T
    uq_table.loc["KS p-value, draws vs TGLF"] = {f"mean {t}": ks_2samp(draw_flux[:, j], tglf[:, j]).pvalue for j, t in enumerate(TARGETS)}
    save_table(uq_table, out, "d3d_uq")

    scan_mean, scan_half = ensemble.interval(X)
    ratio = np.abs(Y.values - scan_mean) / scan_half
    scaled = (X - X.loc[train].mean()) / X.loc[train].std()
    near = NearestNeighbors(n_neighbors=6).fit(scaled).kneighbors(scaled)[1][:, 1:]
    worst = ratio.argmax(axis=1)
    rows_idx = np.arange(len(scan))
    split = pd.Series("train", index=scan.index)
    split[val], split[test] = "validation", "test"
    suspicious = pd.DataFrame({"split": split, "flux": np.array(TARGETS)[worst], "TGLF": scan[TARGETS].values[rows_idx, worst],
                               "CVAE": np.sinh(scan_mean[rows_idx, worst]), "|error| / half-width": ratio[rows_idx, worst],
                               "neighbours' median": np.median(ratio[near, worst[:, None]], axis=1)}, index=scan.index)
    suspicious = suspicious[(suspicious["|error| / half-width"] > 2.5) & (suspicious["neighbours' median"] < 0.5)]
    save_table(suspicious.sort_values("|error| / half-width", ascending=False), out, "suspicious_runs")
    print(f"  out-of-range coverage {ood_table['coverage'].iloc[1:].astype(float).min():.2f} to {ood_table['coverage'].iloc[1:].astype(float).max():.2f};"
          f" {len(suspicious)} TGLF runs to re-check")
