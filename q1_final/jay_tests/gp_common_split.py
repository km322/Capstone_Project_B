"""Gaussian process on the common scan split (seed 0), with raw and conformal 90% error bars, on the test set and, with
--ood, on the nine out-of-range sets (scan_db_outside, 30 runs each)."""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.features import split_scan  # noqa: E402

TARGETS = ["Q_i", "Q_e", "Gamma_e"]
MASS = {"H": 0.5, "D": 1.0, "T": 1.5}
Z90 = 1.6449


def features(scan):
    return pd.DataFrame({
        "a/LTe": scan["RLTS_e"], "a/LTi": scan["RLTS_i"], "a/Ln": scan["RLNS_e"],
        "Ti/Te": scan["TAUS_i"], "log10 nu": np.log10(scan["XNUE"]), "q": scan["Q_LOC"],
        "shear": scan["SHEAR"], "kappa": scan["KAPPA_LOC"], "dR0/dr": scan["DRMAJDX_LOC"],
        "r/a": scan["RMIN_LOC"], "mass": scan["isotope"].map(MASS),
    }, index=scan.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default=str(ROOT / "data/processed/scan_db.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/jay"))
    ap.add_argument("--ood", help="processed scan_db_outside.csv (column `set`); skipped if not given")
    ap.add_argument("--max-train", type=int, default=0, help="subsample training runs if the fit is too slow")
    args = ap.parse_args()

    scan = pd.read_csv(args.scan, index_col="case")
    X = features(scan)
    Y = np.arcsinh(scan[TARGETS].values)
    train, val, test = split_scan(scan.index, 0)
    itr, iva, ite = (scan.index.get_indexer(s) for s in (train, val, test))
    if args.max_train and len(itr) > args.max_train:
        itr = np.random.default_rng(0).choice(itr, args.max_train, replace=False)
    print(f"scan: {len(itr)} train / {len(iva)} validation / {len(ite)} test")

    xs = StandardScaler().fit(X.values[itr])
    Xtr, Xva, Xte = (xs.transform(X.values[i]) for i in (itr, iva, ite))
    d = Xtr.shape[1]

    ood = None
    if args.ood:
        ood = pd.read_csv(args.ood)
        Xood = xs.transform(features(ood).values)
        Yood = np.arcsinh(ood[TARGETS].values)
        half_ood, err_ood = np.zeros_like(Yood), np.zeros_like(Yood)
        half_test, err_test = np.zeros_like(Y[ite]), np.zeros_like(Y[ite])

    rows, lengths, preds = [], {}, {"case": scan.index[ite]}
    for j, t in enumerate(TARGETS):
        ys = StandardScaler().fit(Y[itr, j:j + 1])
        ytr = ys.transform(Y[itr, j:j + 1]).ravel()
        kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.ones(d), (1e-2, 1e3))
                  + WhiteKernel(1e-2, (1e-6, 1)))
        t0 = time.time()
        gp = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=0,
                                      random_state=0).fit(Xtr, ytr)
        fit_s = time.time() - t0

        def predict(Xp):
            m, s = gp.predict(Xp, return_std=True)
            return ys.inverse_transform(m[:, None]).ravel(), s * ys.scale_[0]

        mv, sv = predict(Xva)
        t0 = time.time()
        mt, st = predict(Xte)
        pred_us = 1e6 * (time.time() - t0) / len(ite)
        yv, yt = Y[iva, j], Y[ite, j]

        n = len(iva)
        k = np.quantile(np.abs(yv - mv) / sv, min(1.0, 0.9 * (1 + 1 / n)), method="higher")
        err = np.abs(yt - mt)
        if ood is not None:
            mo, so = predict(Xood)
            half_ood[:, j], err_ood[:, j] = k * so, np.abs(Yood[:, j] - mo)
            half_test[:, j], err_test[:, j] = k * st, err
        rows.append({
            "flux": t,
            "RMSE (asinh)": mean_squared_error(yt, mt) ** 0.5,
            "R2 (asinh)": r2_score(yt, mt),
            "R2 (gB)": r2_score(np.sinh(yt), np.sinh(mt)),
            "raw 90% coverage": np.mean(err <= Z90 * st),
            "conformal k": k,
            "k / 1.645": k / Z90,
            "calibrated 90% coverage": np.mean(err <= k * st),
            "Spearman(width, |error|)": spearmanr(st, err).correlation,
            "fit (s)": fit_s,
            "predict (us/case)": pred_us,
        })
        lengths[t] = gp.kernel_.k1.k2.length_scale
        preds[f"{t} true"], preds[f"{t} pred"], preds[f"{t} sigma"] = yt, mt, st
        print(f"  {t}: fit {fit_s:.0f} s, kernel {gp.kernel_}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows).set_index("flux").round(4)
    res.to_csv(out / "gp_common_split.csv")
    ls = pd.DataFrame(lengths, index=X.columns).round(3)
    ls.to_csv(out / "gp_length_scales.csv")
    pd.DataFrame(preds).to_csv(out / "gp_test_predictions.csv", index=False)
    if ood is not None:
        rmse = lambda e: np.sqrt(np.mean(e ** 2))
        table = {"test (inside)": {"runs": len(ite), "coverage": np.mean(err_test <= half_test), "error vs test": 1.0, "bar vs test": 1.0}}
        for name in ood["set"].unique():
            use = (ood["set"] == name).values
            table[name] = {"runs": int(use.sum()), "coverage": np.mean(err_ood[use] <= half_ood[use]),
                           "error vs test": rmse(err_ood[use]) / rmse(err_test), "bar vs test": half_ood[use].mean() / half_test.mean()}
        ood_table = pd.DataFrame(table).T.round(4)
        ood_table.index.name = "set"
        ood_table.to_csv(out / "gp_ood.csv")
        print(ood_table)
    pd.set_option("display.width", 200)
    print(res.T)
    print("\nlength scales (standardized inputs; small = the flux depends strongly on that input):")
    print(ls)
    print("\nreport, same split: CVAE ensemble RMSE 0.228 / 0.188 / 0.208, calibrated coverage 86-88%, "
          "Spearman 0.48-0.52; Jay's MLP R2 0.963-0.966")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
