"""Task 7: does the Task 5 surrogate transfer to a second discharge (193870), and what does it take to make it?

The Task 5 ensemble predicts the second discharge's 13 radii and 520 varied runs around them (set second_varied). Then a
ladder of retrained ensembles adds data and inputs: "wider" adds runs with wider factor ranges (set wide); "wider + q, s"
also varies q and shear (wide_qs) and sees them as inputs; "+ shape" adds the 40,000-run general set and all shape and
plasma inputs (18 features).

Outputs (results/task7/): ladder.csv / .tex, predictions_second.csv, ladder.pdf.
"""

import numpy as np
import pandas as pd

from ..data.load import load_database, load_radii, load_set, load_team
from ..eval.metrics import coverage
from ..features.features import D3D_FEATURES, SHAPE, TARGETS, drop_negative_q, make_features, make_targets, split_d3d
from ..models.cvae import Ensemble
from ..viz import plots
from .common import save_table, timer, train_options

LABELS = {"task5": "Task 5 model", "wider": "+ wider ranges", "wider + q, s": "+ q, shear", "+ shape": "+ shape (18 inputs)"}
FEATURES = {"task5": D3D_FEATURES, "wider": D3D_FEATURES, "wider + q, s": D3D_FEATURES + ["Q_LOC", "SHEAR"], "+ shape": D3D_FEATURES + SHAPE}


def run(cfg):
    out, p = cfg.out("task7"), cfg.params
    db = load_database(cfg)
    training, _, second = load_radii(cfg, db)
    team, _ = drop_negative_q(load_team(cfg))
    train, cal, val = split_d3d(team, p["seed"])
    for col in ["BETAE", "ZEFF", "VEXB_SHEAR"]:  # fixed per radius in 128913; the team table does not store them
        if col not in team:
            team[col] = training.loc[team["radius"], col].values
    varied, _ = drop_negative_q(load_set(cfg, "second_varied", db))
    evals = {"second, 13 radii": second, "second varied": varied, "128913 validation": team.loc[val]}

    task5_path = cfg.results / "task5" / "ensemble.pt"
    if not task5_path.is_file():
        raise FileNotFoundError(f"{task5_path} is missing: run `python run.py task5` first.")
    models = {"task5": Ensemble.load(task5_path)}
    for name in p["task7"]["ladder"][1:]:
        fit, stop = [team.loc[train]], [team.loc[cal]]
        for extra in p["task7"]["extra_sets"][name]:
            t, _ = drop_negative_q(load_set(cfg, extra, db))
            part, held, _ = split_d3d(t, p["seed"])
            fit.append(t.loc[part])
            stop.append(t.loc[held])
        fit, stop = pd.concat(fit), pd.concat(stop)
        features = FEATURES[name]
        with timer(f"{name}: {len(fit)} training runs, {len(features)} inputs"):
            models[name] = Ensemble(features, TARGETS, p["cvae"], p["task7"]["n_members"], p["seed"], p["level"]).fit(
                make_features(fit, features), make_targets(fit), make_features(stop, features), make_targets(stop), **train_options(cfg))
        models[name].save(out / f"ensemble_{name.replace(' ', '').replace(',', '_').replace('+', 'plus')}.pt")

    rows, second_pred = {}, pd.DataFrame({"r_over_a": second["r_over_a"]})
    for name, model in models.items():
        for set_name, t in evals.items():
            m, h = model.interval(make_features(t, model.features))
            y = make_targets(t)
            rows[name, set_name] = {**{f"RMSE {tg}": v for tg, v in zip(TARGETS, np.sqrt(np.mean((y - m) ** 2, axis=0)))},
                                    **{f"coverage {tg}": v for tg, v in zip(TARGETS, coverage(y, m, h))}}
            if set_name == "second, 13 radii":
                for j, tg in enumerate(TARGETS):
                    second_pred[f"{tg} {name}"] = np.sinh(m[:, j])
    ladder = pd.DataFrame(rows).T.rename_axis(["model", "set"])
    save_table(ladder, out, "ladder", latex=True)
    for tg in TARGETS:
        second_pred[f"{tg} TGLF"] = second[tg].values
    save_table(second_pred, out, "predictions_second")
    print(ladder.round(3).to_string())

    plot_ladder(ladder, out / "ladder.pdf")


def plot_ladder(ladder, path):
    """RMSE on the second discharge's 13 radii for each model of the ladder (fluxes in the report's order)."""
    order = ["Q_i", "Q_e", "Gamma_e"]
    rmse = ladder.xs("second, 13 radii", level="set")[[f"RMSE {t}" for t in order]]
    rmse.columns = order
    rmse.index = [LABELS.get(m, m) for m in rmse.index]
    long = rmse.stack().rename("RMSE (arcsinh)").rename_axis(["model", "output"]).to_frame()
    plots.model_bars(path, long, "RMSE (arcsinh)", order, "Task 7: RMSE on the 13 radii of discharge 193870")
