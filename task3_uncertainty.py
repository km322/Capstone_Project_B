"""
Task 3: add an error bar to every surrogate prediction and check the error bars.

Surrogate: one Gaussian process per output (log10 Q_i, log10 Q_e, Gamma_e).
Kernel: constant * RBF with one lengthscale per input (ARD) + white noise.
90% interval = mean +/- 1.645 * std.

Usage (run from ~/tglf after train_surrogate.py has made results/scan_table.csv):
    python3 task3_uncertainty.py --table results/scan_table.csv --out results_task3
    (optional) --max-train 3500   use more training cases (slower, GP cost grows ~n^3)

Outputs in --out:
    gp_settings.txt              learned kernel per output (lengthscales = which inputs matter)
    accuracy_test.csv            GP test RMSE / R2 per output
    coverage.csv                 Step 2.1: fraction of TGLF values inside the 90% interval
    error_vs_uncertainty.png     Step 2.2: |prediction - TGLF| vs predicted std
    uncertainty_by_bin.csv       Step 2.2: same thing, binned
    where_unsure.png             Step 2.3: predicted std vs each input
    where_unsure_corr.csv        Step 2.3: Spearman correlation of std with each input
    most_uncertain_cases.csv     Step 2.3: the 15 test cases with the largest std
    test_predictions.csv         every test case: truth, prediction, std, interval
"""
import argparse
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
Z90 = 1.645  # 90% two-sided normal interval
TARGETS = ["log10_Q_i", "log10_Q_e", "Gamma_e"]
CAND = ["XNUE", "RMIN_LOC", "DRMAJDX_LOC", "KAPPA_LOC", "Q_LOC", "Q_PRIME_LOC", "MASS_2",
        "TAUS_2", "RLTS_1", "RLTS_2", "RLNS_1", "RLNS_2"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "axes.edgecolor": "#bbbbbb", "figure.dpi": 130})


def style(ax):
    ax.grid(True, color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ----------------------------------------------------------------- data ----
def load(table):
    df = pd.read_csv(table)
    bad = df[["Q_i", "Q_e", "Gamma_e"]].isna().any(axis=1) | (df.Q_i <= 0) | (df.Q_e <= 0)
    print(f"loaded {len(df)} cases, dropping {bad.sum()} with missing flux or Q <= 0")
    df = df[~bad].reset_index(drop=True)
    df["log10_Q_i"] = np.log10(df.Q_i)
    df["log10_Q_e"] = np.log10(df.Q_e)

    feats = [c for c in CAND if c in df and df[c].nunique() > 1]
    # physical shear instead of Q_PRIME_LOC (same as Task 2)
    if {"Q_PRIME_LOC", "RMIN_LOC", "Q_LOC"} <= set(df):
        df["SHEAR"] = df.Q_PRIME_LOC * (df.RMIN_LOC / df.Q_LOC) ** 2
        feats = [("SHEAR" if c == "Q_PRIME_LOC" else c) for c in feats]
    # drop exact duplicates (RLNS_2 == RLNS_1)
    keep = []
    for c in feats:
        if not any(np.allclose(df[c], df[k]) for k in keep):
            keep.append(c)
    feats = keep
    if "XNUE" in feats:
        df["log10_XNUE"] = np.log10(df.XNUE)
        feats = [("log10_XNUE" if c == "XNUE" else c) for c in feats]
    print(f"features ({len(feats)}): {', '.join(feats)}")
    return df, feats


def split(df):
    tr, rest = train_test_split(df, test_size=0.30, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, random_state=SEED)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


# ------------------------------------------------------------------- GP ----
def fit_gp(X, y, n_feat):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(length_scale=np.ones(n_feat), length_scale_bounds=(1e-2, 1e3))
              + WhiteKernel(1e-2, (1e-6, 1e0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=1, random_state=SEED)
    gp.fit(X, y)
    return gp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/scan_table.csv")
    ap.add_argument("--out", default="results_task3")
    ap.add_argument("--max-train", type=int, default=2000,
                    help="GP training cases (subsampled from the 70%% train split)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, feats = load(args.table)
    tr, va, te = split(df)
    print(f"split: train {len(tr)} / val {len(va)} / test {len(te)} (seed {SEED})")
    if len(tr) > args.max_train:
        tr = tr.sample(args.max_train, random_state=SEED).reset_index(drop=True)
        print(f"GP trains on a random {len(tr)} of the training cases (--max-train)")

    scaler = StandardScaler().fit(tr[feats])  # normalize inputs
    Xtr, Xva, Xte = (scaler.transform(d[feats]) for d in (tr, va, te))

    preds = te[["case"] + feats + TARGETS].copy() if "case" in te else te[feats + TARGETS].copy()
    acc_rows, cov_rows, corr_rows, bin_rows = [], [], [], []
    settings = []

    for t in TARGETS:
        print(f"\n=== {t} ===")
        t0 = time.time()
        gp = fit_gp(Xtr, tr[t].values, len(feats))
        fit_s = time.time() - t0
        print(f"  trained in {fit_s:.1f}s")
        ls = gp.kernel_.k1.k2.length_scale
        settings.append(f"{t}: {gp.kernel_}\n  lengthscales (small = output changes fast with that input):\n"
                        + "\n".join(f"    {f:12s} {l:8.3f}" for f, l in sorted(zip(feats, ls), key=lambda p: p[1]))
                        + "\n")

        mu_va, sd_va = gp.predict(Xva, return_std=True)
        t0 = time.time()
        mu, sd = gp.predict(Xte, return_std=True)
        pred_us = (time.time() - t0) / len(Xte) * 1e6
        y = te[t].values
        err = np.abs(mu - y)

        # Step 2.1 coverage (raw), plus a version rescaled on the validation set
        cov_raw = np.mean(err <= Z90 * sd)
        z_va = np.abs(mu_va - va[t].values) / sd_va
        scale = np.quantile(z_va, 0.90) / Z90  # >1 means GP was overconfident
        cov_cal = np.mean(err <= Z90 * scale * sd)
        cov_rows.append({"target": t, "coverage_90_raw": cov_raw,
                         "val_scale_factor": scale, "coverage_90_val_calibrated": cov_cal,
                         "mean_interval_width_raw": np.mean(2 * Z90 * sd)})
        print(f"  coverage of 90% interval: {cov_raw:.1%} (after val rescale x{scale:.2f}: {cov_cal:.1%})")

        acc_rows.append({"target": t, "RMSE": mean_squared_error(y, mu) ** 0.5,
                         "R2": r2_score(y, mu), "train_s": fit_s, "predict_us_per_case": pred_us})
        print(f"  test R2 {r2_score(y, mu):.3f}")

        # Step 2.2 does uncertainty track error?
        rho, _ = spearmanr(sd, err)
        q = pd.qcut(sd, 10, labels=False, duplicates="drop")
        for b in np.unique(q):
            m = q == b
            bin_rows.append({"target": t, "bin": int(b), "mean_pred_std": sd[m].mean(),
                             "mean_abs_error": err[m].mean(),
                             "rmse": np.sqrt(np.mean((mu[m] - y[m]) ** 2)),
                             "coverage_90": np.mean(err[m] <= Z90 * sd[m]), "n": int(m.sum())})
        print(f"  Spearman(std, |error|) = {rho:.2f}")

        # Step 2.3 where is it unsure?
        for f in feats:
            r, _ = spearmanr(te[f], sd)
            corr_rows.append({"target": t, "input": f, "spearman_with_std": r})

        preds[f"{t}_pred"] = mu
        preds[f"{t}_std"] = sd
        preds[f"{t}_lo90"] = mu - Z90 * sd
        preds[f"{t}_hi90"] = mu + Z90 * sd
        preds[f"{t}_abs_err"] = err
        preds[f"{t}_spearman_rho"] = rho

    # ------------------------------------------------------------ save ----
    pd.DataFrame(acc_rows).round(4).to_csv(out / "accuracy_test.csv", index=False)
    pd.DataFrame(cov_rows).round(4).to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(bin_rows).round(4).to_csv(out / "uncertainty_by_bin.csv", index=False)
    corr = pd.DataFrame(corr_rows)
    corr.pivot(index="input", columns="target", values="spearman_with_std").round(3) \
        .to_csv(out / "where_unsure_corr.csv")
    (out / "gp_settings.txt").write_text("\n".join(settings))
    preds.to_csv(out / "test_predictions.csv", index=False)

    rank = np.mean([preds[f"{t}_std"].rank(pct=True) for t in TARGETS], axis=0)
    cols = (["case"] if "case" in preds else []) + feats + [f"{t}_std" for t in TARGETS]
    preds.assign(avg_std_rank=rank).sort_values("avg_std_rank", ascending=False)[cols + ["avg_std_rank"]] \
        .head(15).round(3).to_csv(out / "most_uncertain_cases.csv", index=False)

    # plot: error vs uncertainty
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    bins = pd.DataFrame(bin_rows)
    for ax, t, c in zip(axes, TARGETS, COLORS):
        sd, err = preds[f"{t}_std"], preds[f"{t}_abs_err"]
        ax.scatter(sd, err, s=6, alpha=0.35, color=c, lw=0)
        b = bins[bins.target == t]
        ax.plot(b.mean_pred_std, b.rmse, "o-", color="black", ms=4, lw=1.2, label="binned RMSE")
        lim = [0, max(sd.max(), b.rmse.max()) * 1.05]
        ax.plot(lim, lim, "--", color="#888", lw=1, label="perfect calibration (RMSE = std)")
        ax.plot(lim, [Z90 * v for v in lim], ":", color="#888", lw=1, label="90% interval edge")
        ax.set_xlabel("predicted std")
        ax.set_ylabel("|prediction - TGLF|")
        ax.set_title(f"{t}  (Spearman {preds[f'{t}_spearman_rho'].iloc[0]:.2f})")
        style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Does the GP's uncertainty track its actual error? (test set)")
    fig.tight_layout()
    fig.savefig(out / "error_vs_uncertainty.png", bbox_inches="tight")
    plt.close(fig)

    # plot: where unsure (binned mean std vs each input)
    ncol = 4
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow), squeeze=False)
    for ax, f in zip(axes.flat, feats):
        x = preds[f]
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 9)))
        idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
        centers = [x[idx == i].mean() for i in range(len(edges) - 1)]
        for t, c in zip(TARGETS, COLORS):
            s = preds[f"{t}_std"] / preds[f"{t}_std"].median()  # relative, so outputs share an axis
            ax.plot(centers, [s[idx == i].mean() for i in range(len(edges) - 1)],
                    "o-", color=c, ms=3, lw=1.2, label=t)
        ax.axhline(1, color="#bbb", lw=0.8)
        ax.set_xlabel(f)
        ax.set_ylabel("std / median std")
        style(ax)
    for ax in axes.flat[len(feats):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Where is the GP unsure? Mean predicted std across each input (test set)")
    fig.tight_layout()
    fig.savefig(out / "where_unsure.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== summary ===")
    print(pd.DataFrame(cov_rows).round(3).to_string(index=False))
    print("\nSpearman correlation of std with each input (bigger |value| = std depends more on it):")
    print(corr.pivot(index="input", columns="target", values="spearman_with_std").round(2).to_string())
    print(f"\nall outputs written to {out}/")


if __name__ == "__main__":
    main()
