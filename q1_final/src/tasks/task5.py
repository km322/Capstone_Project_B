"""Task 5: a surrogate with error bars for discharge 128913, trained on our 20,000-run database.

Split (seed 0, stratified by radius): 70% train / 10% calibration (early stopping and conformal k) / 20% validation.
Models: the CVAE ensemble (10 members) and the Task 5 baselines (global and per-radius polynomial ridge, gradient-boosted
quantiles, Nystroem GP, radial mixture of experts), all with conformal 90% bars. Evaluation sets: validation, the varied
test set at 12 new radii (test_varied), Team A's database, our TGLF at the 12 test radii and at the 13 profile radii.

Outputs (results/task5/): ensemble.pt (used by Tasks 6-7), metrics.csv, comparison.tex, per_radius.csv,
predictions_validation.csv, per_radius_rmse.pdf, parity_validation.pdf.
"""

import numpy as np
import pandas as pd

from ..data.load import load_database, load_radii, load_set, load_team, load_team_a
from ..eval.metrics import metrics_table, to_gb
from ..features.features import D3D_FEATURES, TARGETS, drop_negative_q, make_features, make_targets, split_d3d
from ..models.baselines import make_baseline
from ..models.cvae import Ensemble
from ..viz import plots
from .common import save_table, timer, train_options


def eval_sets(cfg, team, val):
    """The Task 5 evaluation sets as tables, negative-Q runs removed where the brief says so."""
    db = load_database(cfg)
    training, test_radii, _ = load_radii(cfg, db)
    varied, _ = drop_negative_q(load_set(cfg, "test_varied", db))
    team_a, _ = drop_negative_q(load_team_a(cfg))
    return {"validation": team.loc[val], "varied test": varied, "Team A": team_a, "test radii": test_radii, "profile radii": training}


def fit_task5(cfg, team, train, cal, features=D3D_FEATURES, n_members=None, first_seed=None):
    p = cfg.params
    ensemble = Ensemble(features, TARGETS, p["cvae"], n_members or p["task5"]["n_members"], p["seed"] if first_seed is None else first_seed,
                        p["level"])
    return ensemble.fit(make_features(team.loc[train], features), make_targets(team.loc[train]), make_features(team.loc[cal], features),
                        make_targets(team.loc[cal]), **train_options(cfg))


def run(cfg):
    out, p = cfg.out("task5"), cfg.params
    team, n_bad = drop_negative_q(load_team(cfg))
    train, cal, val = split_d3d(team, p["seed"])
    print(f"  {len(team)} runs kept ({n_bad} with negative Q removed): {len(train)} train / {len(cal)} calibration / {len(val)} validation")
    with timer(f"{p['task5']['n_members']} CVAEs"):
        ensemble = fit_task5(cfg, team, train, cal)
    ensemble.save(out / "ensemble.pt")
    print(f"  k = {np.round(ensemble.k, 2)}, stopping epochs {min(ensemble.epochs)} to {max(ensemble.epochs)}")

    X_train, Y_train = make_features(team.loc[train], D3D_FEATURES), make_targets(team.loc[train])
    X_cal, Y_cal = make_features(team.loc[cal], D3D_FEATURES), make_targets(team.loc[cal])
    models = {"CVAE ensemble": ensemble}
    for name in p["task5"]["baselines"]:
        with timer(name):
            models[name] = make_baseline(name, p["seed"], p["level"]).fit(X_train, Y_train, X_cal, Y_cal)

    sets = eval_sets(cfg, team, val)
    Ys = {name: make_targets(t) for name, t in sets.items()}
    save_table(pd.Series({name: len(t) for name, t in sets.items()}, name="cases").rename_axis("set").to_frame(), out, "set_sizes")
    intervals = {(s, m): model.interval(make_features(t, D3D_FEATURES)) for s, t in sets.items() for m, model in models.items()}
    metrics = metrics_table(Ys, intervals, TARGETS)
    save_table(metrics, out, "metrics")
    view = metrics.xs("validation", level="set")[["RMSE (arcsinh)", "R2 (arcsinh)", "90% coverage"]].unstack("output")
    view = view.reindex(index=list(models), columns=[(m, t) for m in ["RMSE (arcsinh)", "90% coverage"] for t in TARGETS])
    view.columns = [f"{'RMSE' if m.startswith('RMSE') else 'cov.'} {t}" for m, t in view.columns]
    save_table(view, out, "comparison", latex=True)
    print(view.round(3).to_string())
    cvae = metrics.xs("CVAE ensemble", level="model")[["RMSE (arcsinh)", "R2 (arcsinh)", "90% coverage"]]
    save_table(cvae, out, "cvae_by_set", latex=True)
    print(cvae.round(3).to_string())

    # Per radius, validation set: where is the CVAE weakest?
    v = sets["validation"]
    mean, half = intervals["validation", "CVAE ensemble"]
    err = Ys["validation"] - mean
    radii = np.sort(v["r_over_a"].unique())
    rows = []
    for r in radii:
        keep = (v["r_over_a"] == r).values
        rows.append({"r_over_a": r, **{f"RMSE {t}": np.sqrt(np.mean(err[keep, j] ** 2)) for j, t in enumerate(TARGETS)},
                     **{f"coverage {t}": np.mean(np.abs(err[keep, j]) <= half[keep, j]) for j, t in enumerate(TARGETS)}})
    per_radius = pd.DataFrame(rows).set_index("r_over_a")
    save_table(per_radius, out, "per_radius")
    plots.per_radius(out / "per_radius_rmse.pdf", radii, per_radius[[f"RMSE {t}" for t in TARGETS]].values, TARGETS, "validation RMSE (arcsinh)",
                     "Task 5 CVAE ensemble: error by radius")
    plots.parity(out / "parity_validation.pdf", Ys["validation"], mean, TARGETS, "Task 5 CVAE ensemble on the validation set")

    test_radii = sets["test radii"]
    m_t, h_t = intervals["test radii", "CVAE ensemble"]
    pred = pd.DataFrame({"r_over_a": test_radii["r_over_a"]})
    for j, t in enumerate(TARGETS):
        center, lo, hi = to_gb(m_t[:, j], h_t[:, j])
        pred[f"{t} TGLF"], pred[f"{t} CVAE"], pred[f"{t} low"], pred[f"{t} high"] = test_radii[t].values, center, center - lo, center + hi
    save_table(pred, out, "predictions_test_radii")
    val_pred = pd.DataFrame({"radius": v["radius"], "r_over_a": v["r_over_a"]})
    for j, t in enumerate(TARGETS):
        val_pred[f"{t}_true_asinh"], val_pred[f"{t}_cvae_asinh"], val_pred[f"{t}_half_asinh"] = Ys["validation"][:, j], mean[:, j], half[:, j]
    save_table(val_pred, out, "predictions_validation")
