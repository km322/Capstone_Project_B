"""Task 2: TGLF surrogate trained on scan_db, with baselines, learning curve,
and an outside test on the 43 SAT3 cases.

Usage:
    python train_surrogate.py --scan scan_db/data --sat3 SAT3_dataset/data --out results
    (optional) --tglf-sec 5     your measured TGLF wall time per case, for the speed table

Needs load_sat3.py (Task 1) in the same folder.

Outputs in --out:
    scan_table.csv, sat3_table.csv          parsed tables
    inputs_hist.png, outputs_hist.png       Step 1 checks
    tuning_poly.csv, tuning_mlp.csv         Step 2/3 validation-set tuning
    accuracy_test.csv, parity.png           Step 4 accuracy
    speed.csv                               Step 4 speed
    learning_curve.csv/.png                 Step 4 learning curve
    sat3_accuracy.csv, sat3_cases.csv       Step 5 outside test
    sat3_tgrad_scan.png, sat3_isotope_*.png, isotope_slopes.csv
    sweeps_*.png                            smoothness check around the reference case
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from load_sat3 import GLOBAL, PER_SPECIES, parse_case

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
TARGETS = ["log10_Q_i", "log10_Q_e", "Gamma_e"]
LABEL = {"log10_Q_i": "log10 Q_i  (gyro-Bohm)", "log10_Q_e": "log10 Q_e  (gyro-Bohm)",
         "Gamma_e": "Gamma_e  (gyro-Bohm)"}
# fixed categorical order: same entity -> same color in every plot
COLOR = {"TGLF": "#2a78d6", "MLP": "#eb6834", "Poly": "#1baf7a",
         "Linear": "#eda100", "Mean": "#e87ba4"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "axes.edgecolor": "#bbbbbb", "xtick.color": "#555555",
                     "ytick.color": "#555555", "figure.dpi": 130})


def style(ax):
    ax.grid(True, color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ----------------------------------------------------------------- data ----
def build_table(data_dir, label):
    """Parse every case folder with the Task 1 reader; report problems."""
    rows, problems = [], {}
    dirs = sorted(p for p in Path(data_dir).iterdir() if p.is_dir())
    for d in dirs:
        try:
            row, _, issues = parse_case(d)
        except Exception as e:
            row, issues = {"case": d.name}, [f"parse error: {e!r}"]
        if issues:
            problems[d.name] = issues
            row["parse_issues"] = "; ".join(issues)
        rows.append(row)
    print(f"[{label}] {len(dirs)} case folders, {len(problems)} with problems")
    for c, iss in list(problems.items())[:20]:
        print(f"    {c}: {'; '.join(iss)}")
    if len(problems) > 20:
        print(f"    ... and {len(problems) - 20} more")
    return pd.DataFrame(rows)


def add_targets(df, label):
    """Drop cases without usable fluxes, add log10 Q and the shear s."""
    df = df.copy()
    for c in ("Q_i", "Q_e", "Gamma_e"):
        if c not in df:
            df[c] = np.nan
    bad = df[["Q_i", "Q_e", "Gamma_e"]].isna().any(axis=1) | (df.Q_i <= 0) | (df.Q_e <= 0)
    if bad.any():
        print(f"[{label}] dropping {bad.sum()} case(s) with missing flux or Q <= 0: "
              f"{list(df.case[bad])[:20]}")
    df = df[~bad].reset_index(drop=True)
    df["log10_Q_i"] = np.log10(df.Q_i)
    df["log10_Q_e"] = np.log10(df.Q_e)
    # TGLF convention: Q_PRIME_LOC = (q / (r/a))^2 * s, so s is the physical shear
    df["SHEAR"] = df.Q_PRIME_LOC * (df.RMIN_LOC / df.Q_LOC) ** 2
    return df


def candidate_inputs(df):
    cols = [c for c in GLOBAL if c not in ("NS", "Q_PRIME_LOC")] + ["SHEAR"]
    ns = int(df.NS.max())
    cols += [f"{k}_{i}" for i in range(1, ns + 1) for k in PER_SPECIES if k != "ZS"]
    return [c for c in cols if c in df]


def choose_features(train):
    """Drop inputs that never change or duplicate another input (on the training set)."""
    keep, dropped = [], {}
    for c in candidate_inputs(train):
        x = train[c].astype(float)
        if np.ptp(x) <= 1e-9 * max(1.0, abs(x.mean())):
            dropped[c] = ("constant", float(x.iloc[0]))
            continue
        dup = next((k for k in keep if np.allclose(x, train[k].astype(float))), None)
        if dup:
            dropped[c] = ("duplicate", dup)
            continue
        keep.append(c)
    return keep, dropped


def make_X(df, keep):
    X = df[keep].astype(float).copy()
    if "XNUE" in X:
        X["XNUE"] = np.log10(X["XNUE"].clip(lower=1e-8))
        X = X.rename(columns={"XNUE": "log10_XNUE"})
    return X


# --------------------------------------------------------------- models ----
def mean_model():
    return DummyRegressor()


def linear_model():
    return Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])


def poly_model(degree=2, alpha=1.0):
    return Pipeline([("scale", StandardScaler()),
                     ("poly", PolynomialFeatures(degree, include_bias=False)),
                     ("scale2", StandardScaler()),
                     ("ridge", Ridge(alpha=alpha))])


def mlp_model(hidden=(64, 64), alpha=1e-4, activation="tanh"):
    net = MLPRegressor(hidden_layer_sizes=hidden, activation=activation, alpha=alpha,
                       learning_rate_init=1e-3, max_iter=3000, early_stopping=True,
                       validation_fraction=0.1, n_iter_no_change=50, random_state=SEED)
    # scale inputs and targets so all three outputs count equally in the loss
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("mlp", net)]),
        transformer=StandardScaler())


POLY_GRID = [{"degree": d, "alpha": a} for d in (2, 3) for a in (1e-2, 1.0, 100.0)]
MLP_GRID = [{"hidden": h, "alpha": a, "activation": f}
            for h in ((64, 64), (128, 128), (64, 64, 64))
            for a in (1e-4, 1e-2) for f in ("relu", "tanh")]


def per_target_scores(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for j, t in enumerate(TARGETS):
        out[f"RMSE {t}"] = float(np.sqrt(mean_squared_error(y_true[:, j], y_pred[:, j])))
        out[f"R2 {t}"] = float(r2_score(y_true[:, j], y_pred[:, j]))
    for j, t in enumerate(TARGETS[:2]):  # Q back in linear space
        rel = np.abs(10 ** y_pred[:, j] - 10 ** y_true[:, j]) / 10 ** y_true[:, j]
        out[f"median rel err {t.replace('log10_', '')}"] = float(np.median(rel))
    return out


def tune(factory, grid, Xtr, ytr, Xva, yva, name):
    rows = []
    for params in grid:
        m = factory(**params)
        t0 = time.perf_counter()
        m.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        pred = m.predict(Xva)
        r2 = np.mean([r2_score(yva[:, j], pred[:, j]) for j in range(len(TARGETS))])
        rows.append({**{k: str(v) for k, v in params.items()}, "val_R2_mean": r2,
                     "fit_s": fit_s, "_params": params})
        print(f"    {name} {params}: val mean R2 = {r2:.4f}  ({fit_s:.1f}s)")
    tab = pd.DataFrame(rows).sort_values("val_R2_mean", ascending=False)
    best = tab.iloc[0]["_params"]
    print(f"  -> best {name}: {best}")
    return best, tab.drop(columns="_params")


# ---------------------------------------------------------------- plots ----
def plot_hists(df, cols, path, title, logy_cols=()):
    n = len(cols)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.3 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        ax.hist(df[c], bins=40, color=COLOR["TGLF"], edgecolor="white", linewidth=0.4)
        ax.set_xlabel(c)
        ax.set_ylabel("cases")
        if c in logy_cols:
            ax.set_yscale("log")
        style(ax)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_parity(y_true, preds, path, title):
    fig, axes = plt.subplots(len(preds), len(TARGETS), figsize=(11, 3.4 * len(preds)),
                             squeeze=False)
    for i, (name, yp) in enumerate(preds.items()):
        for j, t in enumerate(TARGETS):
            ax = axes[i, j]
            lo = min(y_true[:, j].min(), yp[:, j].min())
            hi = max(y_true[:, j].max(), yp[:, j].max())
            ax.plot([lo, hi], [lo, hi], color="#999999", lw=1, ls="--", zorder=1)
            ax.scatter(y_true[:, j], yp[:, j], s=9, alpha=0.55, color=COLOR[name],
                       edgecolor="none", zorder=2)
            r2 = r2_score(y_true[:, j], yp[:, j])
            ax.set_title(f"{name}: {t}   R² = {r2:.3f}")
            ax.set_xlabel(f"TGLF  {LABEL[t]}")
            ax.set_ylabel(f"{name} prediction")
            style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curve(lc, path):
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(12, 3.6))
    for ax, t in zip(axes, TARGETS):
        for name in ("Mean", "Linear", "Poly", "MLP"):
            sub = lc[lc.model == name]
            ax.plot(sub.n_train, sub[f"RMSE {t}"], marker="o", ms=5, lw=2,
                    color=COLOR[name], label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        sizes = sorted(lc.n_train.unique())
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("training cases")
        ax.set_ylabel(f"test RMSE  ({t})")
        ax.set_title(t)
        style(ax)
    axes[0].legend(frameon=False)
    fig.suptitle("Learning curve: test error vs. training-set size")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def dense_path(X, xcol, n=120):
    """Interpolate every feature along a scan, ordered by xcol."""
    X = X.sort_values(xcol)
    xs = np.linspace(X[xcol].min(), X[xcol].max(), n)
    return pd.DataFrame({c: np.interp(xs, X[xcol], X[c]) for c in X.columns}), xs


def plot_scan(sat, Xs, models, cases, path, title):
    sub = [c for c in cases if c in set(sat.case)]
    if len(sub) < 2:
        print(f"  (skipping {path.name}: cases {cases} not found)")
        return
    idx = [sat.index[sat.case == c][0] for c in sub]
    Xsub = Xs.loc[idx]
    span = (Xsub.max() - Xsub.min()) / (Xs.max() - Xs.min()).replace(0, np.nan)
    xcol = span.idxmax()
    path_X, xs = dense_path(Xsub, xcol)
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(12, 3.6))
    for j, (ax, t) in enumerate(zip(axes, TARGETS)):
        for name, m in models.items():
            ax.plot(xs, m.predict(path_X)[:, j], lw=2, color=COLOR[name], label=name)
        ax.scatter(Xsub[xcol], sat.loc[idx, t], s=40, color=COLOR["TGLF"], zorder=3,
                   edgecolor="white", linewidth=1.5, label="TGLF")
        for c, xv, yv in zip(sub, Xsub[xcol], sat.loc[idx, t]):
            ax.annotate(c, (xv, yv), textcoords="offset points", xytext=(4, 4),
                        fontsize=7, color="#555555")
        ax.set_xlabel(xcol)
        ax.set_ylabel(LABEL[t])
        style(ax)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{title}  (x = {xcol}, the input that changes most)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def isotope_analysis(sat, Xs, models, out):
    sat = sat.copy()
    sat["letter"] = sat.case.str.split("_").str[0]
    groups = {L: g for L, g in sat.groupby("letter") if g.MASS_2.nunique() >= 2}
    if not groups:
        print("  (no isotope groups found)")
        return
    slopes = []
    for t in TARGETS[:2]:
        n = len(groups)
        ncol = min(3, n)
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.8 * nrow),
                                 squeeze=False, sharey=True)
        j = TARGETS.index(t)
        for ax, (L, g) in zip(axes.flat, groups.items()):
            g = g.sort_values("MASS_2")
            ax.plot(g.MASS_2, g[t], marker="o", ms=10, lw=3, color=COLOR["TGLF"],
                    label="TGLF", zorder=1)
            row = {"letter": L, "target": t,
                   "TGLF slope": np.polyfit(np.log10(g.MASS_2), g[t], 1)[0]}
            for name, m in models.items():
                p = m.predict(Xs.loc[g.index])[:, j]
                ax.plot(g.MASS_2, p, marker="s", ms=5, lw=1.5, ls="--",
                        color=COLOR[name], label=name)
                row[f"{name} slope"] = np.polyfit(np.log10(g.MASS_2), p, 1)[0]
            slopes.append(row)
            ax.set_title(f"letter {L}")
            ax.set_xticks([0.5, 1.0, 1.5], ["H", "D", "T"])
            ax.set_xlabel("ion mass")
            ax.set_ylabel(LABEL[t])
            style(ax)
        for ax in axes.flat[n:]:
            ax.axis("off")
        axes.flat[0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"Isotope effect, {t}: TGLF vs. surrogates")
        fig.tight_layout()
        fig.savefig(out / f"sat3_isotope_{t}.png")
        plt.close(fig)
    tab = pd.DataFrame(slopes)
    tab.to_csv(out / "isotope_slopes.csv", index=False)
    print("  isotope scaling: slope of log10 Q vs log10(mass) per letter "
          "(>0 = heavier fuel gives MORE transport)")
    print(tab.round(3).to_string(index=False))


def plot_sweeps(models, ref, Xtr, path_prefix):
    """1-D sweeps through the reference case over each feature's training range."""
    cols = list(Xtr.columns)
    for j, t in enumerate(TARGETS):
        ncol = 4
        nrow = int(np.ceil(len(cols) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow), squeeze=False,
                                 sharey=True)  # same y-scale -> compare effect sizes
        for ax, c in zip(axes.flat, cols):
            vals = np.sort(Xtr[c].unique())
            xs = vals if len(vals) <= 5 else np.linspace(vals[0], vals[-1], 80)
            grid = pd.DataFrame([ref.values] * len(xs), columns=cols)
            grid[c] = xs
            for name, m in models.items():
                kw = {"marker": "o", "ms": 4} if len(vals) <= 5 else {}
                ax.plot(xs, m.predict(grid)[:, j], lw=2, color=COLOR[name], label=name, **kw)
            ax.axvline(ref[c], color="#bbbbbb", lw=1, ls=":")
            ax.set_xlabel(c)
            ax.set_ylabel(t)
            style(ax)
        for ax in axes.flat[len(cols):]:
            ax.axis("off")
        axes.flat[0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"Surrogate sweeps through the reference case (dotted line): {t}")
        fig.tight_layout()
        fig.savefig(f"{path_prefix}{t}.png")
        plt.close(fig)


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True, help="scan_db/data")
    ap.add_argument("--sat3", help="SAT3_dataset/data (Step 5)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tglf-sec", type=float, help="measured TGLF seconds per case")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    summary = {}

    # ---- Step 1: data ----
    print("\n=== Step 1: data ===")
    raw = build_table(args.scan, "scan_db")
    raw.to_csv(out / "scan_table.csv", index=False)
    df = add_targets(raw, "scan_db")
    print(f"  usable cases: {len(df)}")
    print(f"  SHEAR s = Q_PRIME_LOC*(r/q)^2: min {df.SHEAR.min():.4g}, max {df.SHEAR.max():.4g}")

    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, random_state=SEED)
    print(f"  split: train {len(tr)}, val {len(va)}, test {len(te)} (seed {SEED})")

    keep, dropped = choose_features(df.iloc[tr])
    print(f"  features ({len(keep)}): {keep}")
    for c, (why, what) in dropped.items():
        print(f"    dropped {c}: {why} ({what})")
    X = make_X(df, keep)
    feats = list(X.columns)
    y = df[TARGETS].to_numpy()
    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    summary.update(features=feats, dropped={k: list(map(str, v)) for k, v in dropped.items()},
                   n_train=len(tr), n_val=len(va), n_test=len(te))

    plot_hists(X, feats, out / "inputs_hist.png", "scan_db inputs (should be ~flat)")
    plot_hists(df, ["Q_i", "Q_e", "log10_Q_i", "log10_Q_e", "Gamma_e"],
               out / "outputs_hist.png", "scan_db outputs: raw Q vs log10 Q")
    for q in ("Q_i", "Q_e"):
        print(f"  {q}: {df[q].min():.3g} .. {df[q].max():.3g} "
              f"({np.log10(df[q].max() / df[q].min()):.1f} decades) -> predict log10")
    print(f"  Gamma_e: {df.Gamma_e.min():.3g} .. {df.Gamma_e.max():.3g} "
          f"({(df.Gamma_e < 0).mean():.0%} negative) -> predict directly")

    # ---- Step 2/3: baselines and surrogate, tuned on validation ----
    print("\n=== Step 2/3: tune on validation set ===")
    best_poly, tab = tune(poly_model, POLY_GRID, Xtr, ytr, Xva, yva, "Poly")
    tab.to_csv(out / "tuning_poly.csv", index=False)
    best_mlp, tab = tune(mlp_model, MLP_GRID, Xtr, ytr, Xva, yva, "MLP")
    tab.to_csv(out / "tuning_mlp.csv", index=False)
    summary.update(best_poly=best_poly, best_mlp={k: str(v) for k, v in best_mlp.items()})

    factories = {"Mean": mean_model, "Linear": linear_model,
                 "Poly": lambda: poly_model(**best_poly),
                 "MLP": lambda: mlp_model(**best_mlp)}
    models, train_s = {}, {}
    for name, f in factories.items():
        m = f()
        t0 = time.perf_counter()
        m.fit(Xtr, ytr)
        train_s[name] = time.perf_counter() - t0
        models[name] = m

    # ---- Step 4: accuracy ----
    print("\n=== Step 4: test-set accuracy ===")
    preds = {n: m.predict(Xte) for n, m in models.items()}
    acc = pd.DataFrame([{"model": n, **per_target_scores(yte, p)} for n, p in preds.items()])
    acc.to_csv(out / "accuracy_test.csv", index=False)
    print(acc.set_index("model").T.round(4).to_string())
    plot_parity(yte, {"Poly": preds["Poly"], "MLP": preds["MLP"]}, out / "parity.png",
                "Test set: predicted vs. TGLF")

    # ---- Step 4: speed ----
    rows = []
    for name, m in models.items():
        t0 = time.perf_counter()
        m.predict(Xte)
        batch = (time.perf_counter() - t0) / len(Xte)
        one = Xte.iloc[[0]]
        single = []
        for _ in range(200):
            t0 = time.perf_counter()
            m.predict(one)
            single.append(time.perf_counter() - t0)
        r = {"model": name, "train_s": train_s[name],
             "batch_us_per_case": batch * 1e6, "single_call_ms": np.median(single) * 1e3}
        if args.tglf_sec:
            r["speedup_vs_TGLF_batch"] = args.tglf_sec / batch
        rows.append(r)
    speed = pd.DataFrame(rows)
    speed.to_csv(out / "speed.csv", index=False)
    print("\n" + speed.round(4).to_string(index=False))
    if not args.tglf_sec:
        print("  (pass --tglf-sec <seconds per TGLF case> to add the speed-up column)")

    # ---- Step 4: learning curve ----
    print("\n=== Step 4: learning curve ===")
    sizes = [n for n in (250, 500, 1000, 2000) if n < len(tr)] + [len(tr)]
    lc = []
    for n in sizes:
        for name, f in factories.items():
            m = f().fit(Xtr.iloc[:n], ytr[:n])
            s = per_target_scores(yte, m.predict(Xte))
            lc.append({"n_train": n, "model": name,
                       **{k: v for k, v in s.items() if k.startswith("RMSE")}})
        print(f"  n = {n} done")
    lc = pd.DataFrame(lc)
    lc.to_csv(out / "learning_curve.csv", index=False)
    plot_learning_curve(lc, out / "learning_curve.png")
    print(lc.round(4).to_string(index=False))

    # ---- Step 5: SAT3 outside test ----
    ref = Xtr.median()
    if args.sat3:
        print("\n=== Step 5: SAT3 outside test ===")
        sraw = build_table(args.sat3, "SAT3")
        sraw.to_csv(out / "sat3_table.csv", index=False)
        sat = add_targets(sraw, "SAT3")
        Xs = make_X(sat, keep)
        ys = sat[TARGETS].to_numpy()

        # flag what the scan never covered
        lo, hi = Xtr.min(), Xtr.max()
        # 2% of the range: a value sitting on the edge of the sampled box is not extrapolation
        tol = 0.02 * (hi - lo).replace(0, 1)
        print("  scan_db training range vs SAT3 values:")
        print(pd.DataFrame({"scan min": lo, "scan max": hi, "SAT3 min": Xs.min(),
                            "SAT3 max": Xs.max()}).round(4).to_string())
        notes = []
        for i in sat.index:
            n = [f"{c}={Xs.at[i, c]:.3g} outside [{lo[c]:.3g}, {hi[c]:.3g}]" for c in feats
                 if Xs.at[i, c] < lo[c] - tol[c] or Xs.at[i, c] > hi[c] + tol[c]]
            for c, (why, what) in dropped.items():
                if c not in sat:
                    continue
                v = sat.at[i, c]
                ref_v = what if why == "constant" else sat.at[i, what]
                if not np.isclose(v, ref_v, rtol=1e-4, atol=1e-8):
                    n.append(f"{c} changed (held fixed in scan_db)" if why == "constant"
                             else f"{c} != {what} (tied in scan_db)")
            notes.append("; ".join(n))
        sat["outside_scan"] = notes
        inside = sat.outside_scan == ""

        s_models = {"Poly": models["Poly"], "MLP": models["MLP"]}
        rows = []
        for name in ("Mean", "Linear", "Poly", "MLP"):
            p = models[name].predict(Xs)
            rows.append({"model": name, "subset": f"all SAT3 ({len(sat)})",
                         **per_target_scores(ys, p)})
            if inside.sum() >= 3 and not inside.all():
                rows.append({"model": name, "subset": f"inside scan ({inside.sum()})",
                             **per_target_scores(ys[inside], p[inside.to_numpy()])})
            rows.append({"model": name, "subset": "scan_db test set",
                         **acc.set_index("model").loc[name].to_dict()})
        sacc = pd.DataFrame(rows)
        sacc.to_csv(out / "sat3_accuracy.csv", index=False)
        print(sacc.set_index(["model", "subset"]).T.round(4).to_string())

        pm = models["MLP"].predict(Xs)
        cases = sat[["case", "outside_scan"] + TARGETS].copy()
        for j, t in enumerate(TARGETS):
            cases[f"MLP {t}"] = pm[:, j]
            cases[f"err {t}"] = pm[:, j] - ys[:, j]
        cases.to_csv(out / "sat3_cases.csv", index=False)
        flagged = cases[cases.outside_scan != ""]
        if len(flagged):
            print(f"\n  {len(flagged)} SAT3 case(s) outside what scan_db covers:")
            print(flagged[["case", "outside_scan", "err log10_Q_i", "err log10_Q_e"]]
                  .round(3).to_string(index=False))

        plot_parity(ys, {"Poly": models["Poly"].predict(Xs), "MLP": pm},
                    out / "sat3_parity.png", "SAT3 cases: predicted vs. TGLF")
        plot_scan(sat, Xs, s_models, ["b_D", "c_D", "a_D", "d_D"],
                  out / "sat3_tgrad_scan.png", "SAT3 temperature-gradient scan b, c, a, d")
        isotope_analysis(sat, Xs, s_models, out)
        if "a_D" in set(sat.case):
            ref = Xs.loc[sat.index[sat.case == "a_D"][0]]

    plot_sweeps({"Poly": models["Poly"], "MLP": models["MLP"]}, ref, Xtr,
                str(out / "sweeps_"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nAll outputs in {out}/")


if __name__ == "__main__":
    main()
