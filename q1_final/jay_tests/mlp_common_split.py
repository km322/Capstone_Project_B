"""Jay's MLP on the common scan split (seed 0, 70/15/15), scored on the arcsinh scale."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.features import split_scan  # noqa: E402

TARGETS = ["Q_i", "Q_e", "Gamma_e"]
MASS = {"H": 0.5, "D": 1.0, "T": 1.5}


def features(scan):
    return pd.DataFrame({
        "a/LTe": scan["RLTS_e"], "a/LTi": scan["RLTS_i"], "a/Ln": scan["RLNS_e"],
        "Ti/Te": scan["TAUS_i"], "log10 nu": np.log10(scan["XNUE"]), "q": scan["Q_LOC"],
        "shear": scan["SHEAR"], "kappa": scan["KAPPA_LOC"], "dR0/dr": scan["DRMAJDX_LOC"],
        "r/a": scan["RMIN_LOC"], "mass": scan["isotope"].map(MASS),
    }, index=scan.index)


def scores(name, seed, y_true, y_pred):
    rows = []
    for j, t in enumerate(TARGETS):
        gt, gp = np.sinh(y_true[:, j]), np.sinh(y_pred[:, j])
        row = {"model": name, "seed": seed, "flux": t,
               "RMSE (asinh)": mean_squared_error(y_true[:, j], y_pred[:, j]) ** 0.5,
               "R2 (asinh)": r2_score(y_true[:, j], y_pred[:, j]),
               "R2 (gB)": r2_score(gt, gp)}
        if t != "Gamma_e":
            ok = np.abs(gt) > 1e-6
            row["median rel. error (%)"] = 100 * np.median(np.abs(gp[ok] - gt[ok]) / np.abs(gt[ok]))
        rows.append(row)
    return rows


def make_mlp(alpha, seed):
    return MLPRegressor(hidden_layer_sizes=(64, 64, 64), activation="tanh", alpha=alpha, max_iter=3000,
                        early_stopping=True, n_iter_no_change=50, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default=str(ROOT / "data/processed/scan_db.csv"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results/jay"))
    args = ap.parse_args()

    scan = pd.read_csv(args.scan, index_col="case")
    X = features(scan)
    Y = np.arcsinh(scan[TARGETS].values)
    train, val, test = split_scan(scan.index, 0)
    itr, iva, ite = (scan.index.get_indexer(s) for s in (train, val, test))
    print(f"scan: {len(itr)} train / {len(iva)} validation / {len(ite)} test")

    xs = StandardScaler().fit(X.values[itr])
    ys = StandardScaler().fit(Y[itr])
    Xtr, Xva, Xte = (xs.transform(X.values[i]) for i in (itr, iva, ite))
    Ytr = ys.transform(Y[itr])

    rows = scores("linear", 0, Y[ite], ys.inverse_transform(LinearRegression().fit(Xtr, Ytr).predict(Xte)))

    best_alpha, best_val = None, np.inf
    for alpha in [1e-5, 1e-4, 1e-3, 1e-2]:
        m = make_mlp(alpha, 0).fit(Xtr, Ytr)
        v = mean_squared_error(Y[iva], ys.inverse_transform(m.predict(Xva)))
        print(f"  alpha {alpha:g}: validation MSE {v:.4f}")
        if v < best_val:
            best_alpha, best_val = alpha, v
    print(f"  chosen alpha {best_alpha:g}")

    for seed in range(args.seeds):
        t0 = time.time()
        m = make_mlp(best_alpha, seed).fit(Xtr, Ytr)
        rows += scores("jay_mlp", seed, Y[ite], ys.inverse_transform(m.predict(Xte)))
        print(f"  seed {seed}: {time.time() - t0:.1f} s, {m.n_iter_} epochs")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "mlp_common_split_by_seed.csv", index=False)
    summary = df.drop(columns="seed").groupby(["model", "flux"]).agg(["mean", "std"]).round(4)
    summary.to_csv(out / "mlp_common_split_summary.csv")
    pd.set_option("display.width", 200)
    print(summary)
    print("\nreport, same split: CVAE ensemble RMSE 0.228 / 0.188 / 0.208 (Q_i / Q_e / Gamma_e); "
          "single VAE R2 0.957-0.964; Jaden-architecture MLP R2 0.962-0.965")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
