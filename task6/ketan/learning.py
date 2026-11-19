"""Task 6 sweeps for the Task 5 CVAE ensemble: learning curve, network size, error vs epoch without early stopping, longer patience.

Every ensemble uses Task 5's split (seed 0): it trains on a random subset of the training part, stops early and is
calibrated on the fixed calibration set, and is scored on the subset itself, validation, the varied test set, Team A and
the 12 test radii.
Each sweep reads its cache in results/ and trains only what is missing, one ensemble at a time, saving after each.
Delete a CSV to recompute it. Usage: python learning.py curve | size | epochs | patience (run them one after another,
never side by side; size reuses the curve's width-128, depth-3 runs).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "task5" / "ketan"))

from surrogate import (CVAE, FEATURES, SETTINGS, TARGETS, TEST_DIR, Ensemble, drop_negative_q, load_profile, load_set, load_team,
                       load_team_a, make_features, make_targets, score, split, stack_networks)

RESULTS = Path(__file__).resolve().parent / "results"
RUNS = RESULTS / "ensemble_runs.csv"
EPOCHS = RESULTS / "epoch_curve.csv"
LONG = RESULTS / "patience_runs.csv"
N_MEMBERS = 5
SIZES = [250, 500, 1000, 2000, 4000, 7000, 10000]
REPEATS = {250: 5, 500: 5, 1000: 5, 2000: 5}
NETWORKS = [(16, 1), (128, 1), (16, 3), (32, 3), (128, 2), (64, 3), (128, 3), (128, 4), (256, 3), (512, 3), (512, 4)]
SWEEP_SIZES = [500, 2000]
EPOCH_RUNS = [(500, 512, 4), (500, 128, 3)]
N_EPOCHS = 1000
PATIENCE_RUNS = [(128, 3), (128, 4), (512, 4)]
LONG_PATIENCE = 200
KEY = ["n", "repeat", "width", "depth"]


def load_data():
    """Task 5's cleaned team table with features X and arcsinh targets Y, its split, and the held-out sets."""
    team, _ = drop_negative_q(load_team())
    train, cal, val = split(team)
    team_a, _ = drop_negative_q(load_team_a())
    test = load_profile(TEST_DIR)
    varied, _ = drop_negative_q(load_set("test_varied"))
    sets = {"validation": team.loc[val], "varied test": varied, "Team A": team_a, "test radii": test, "test radii w/o 0.375": test.drop("r0375")}
    X, Y = make_features(team), pd.DataFrame(make_targets(team), index=team.index, columns=TARGETS)
    return {"team": team, "X": X, "Y": Y, "train": train, "cal": cal, "val": val, "sets": sets}


def subset(train, n, repeat):
    """The first n cases of a random ordering of the training part (seed = repeat): the subsets of one repeat are nested."""
    return train[np.random.default_rng(repeat).permutation(len(train))[:n]]


def n_parameters(width, depth):
    """Weights and biases of one CVAE (prior, posterior and decoder)."""
    model = CVAE(len(FEATURES), len(TARGETS), width, depth, SETTINGS["latent"], SETTINGS["beta"])
    return sum(p.numel() for p in model.parameters())


def scores(ensemble, t, name, bars, per_radius=False):
    """Task 5's scores per output (RMSE and R2 on the arcsinh scale, median errors), with bars also the 90% coverage and
    mean half-width; for the whole set ("all") and, if asked, at each radius."""
    X, Y = make_features(t), make_targets(t)
    mean, half = ensemble.interval(X) if bars else (ensemble.predict_members(X).mean(axis=0), None)
    r = t["r_over_a"].values
    groups = {"all": np.ones(len(t), bool)} | ({f"{x:.2f}": r == x for x in np.unique(r)} if per_radius else {})
    parts = []
    for group, keep in groups.items():
        part = score(Y[keep], mean[keep])
        if bars:
            part["90% coverage"] = np.mean(np.abs(Y[keep] - mean[keep]) <= half[keep], axis=0)
            part["mean half-width"] = half[keep].mean(axis=0)
            part["k"] = ensemble.k
        parts.append(part.rename_axis("output").reset_index().assign(set=name, r_over_a=group, cases=int(keep.sum())))
    return pd.concat(parts)


def train_ensemble(data, n, repeat, width, depth, bars, patience=50, max_epochs=3000):
    """A 5-CVAE ensemble on n training cases (subset `repeat`, CVAE seeds 5 * repeat onward), scored on every set."""
    X, Y, cal = data["X"], data["Y"], data["cal"]
    rows = subset(data["train"], n, repeat)
    start = time.perf_counter()
    ensemble = Ensemble({**SETTINGS, "width": width, "depth": depth}, N_MEMBERS, first_seed=N_MEMBERS * repeat)
    ensemble.fit(X.loc[rows], Y.loc[rows].values, X.loc[cal], Y.loc[cal].values, patience=patience, max_epochs=max_epochs)
    seconds = time.perf_counter() - start
    parts = [scores(ensemble, data["team"].loc[rows], "training", bars=False)]
    parts += [scores(ensemble, t, name, bars, per_radius=name in ("validation", "varied test", "Team A")) for name, t in data["sets"].items()]
    run = {"n": n, "repeat": repeat, "width": width, "depth": depth, "parameters": n_parameters(width, depth), "members": N_MEMBERS,
           "train seconds": seconds, "mean stopping epoch": np.mean(ensemble.epochs), "max stopping epoch": max(ensemble.epochs), "patience": patience}
    return pd.concat(parts).assign(**run)


def curve_jobs(data):
    """Task 4's network (width 128, depth 3) at every size, repeats outermost so every size has 3 repeats first."""
    sizes = SIZES + [len(data["train"])]
    return [(n, repeat, 128, 3, True) for repeat in range(max(REPEATS.values())) for n in sizes if repeat < REPEATS.get(n, 3)]


def size_jobs(data):
    """Every network of NETWORKS at 500, 2000 and all training cases, on subset 0 (the same cases for every network)."""
    return [(n, 0, width, depth, False) for n in SWEEP_SIZES + [len(data["train"])] for width, depth in NETWORKS]


def patience_jobs(data):
    """PATIENCE_RUNS on all training cases (subset 0) with patience 200 and at most N_EPOCHS epochs, smallest first."""
    return [(len(data["train"]), 0, width, depth, False, LONG_PATIENCE, N_EPOCHS) for width, depth in PATIENCE_RUNS]


def run_missing(jobs, data, path=RUNS):
    """Train the jobs (n, repeat, width, depth, bars[, patience, max_epochs]) missing from the cache, one at a time, saving after each; return the cache."""
    done = pd.read_csv(path, dtype={"r_over_a": str}) if path.exists() else None
    have = set() if done is None else set(done[KEY].itertuples(index=False, name=None))
    for job in jobs:
        if tuple(job[:4]) in have:
            continue
        done = pd.concat([done, train_ensemble(data, *job)], ignore_index=True)
        done.to_csv(path, index=False)
        print(f"n {job[0]}, repeat {job[1]}, width {job[2]}, depth {job[3]}: {done['train seconds'].iloc[-1]:.0f} s", flush=True)
    return done


def epoch_curve(data, n, width, depth, n_epochs=N_EPOCHS, repeat=0, batch_size=64):
    """Training, calibration and validation RMSE (arcsinh, ensemble mean) after every epoch, without early stopping.

    The same loop as surrogate.train_cvaes (seeds, shuffles, Adam), only it never stops and records every epoch. Calibration
    rows also keep each member's stopping score (RMSE of the scaled targets), so stopping_epochs can replay early stopping.
    """
    X, Y = data["X"], data["Y"]
    rows = subset(data["train"], n, repeat)
    ensemble = Ensemble({**SETTINGS, "width": width, "depth": depth}, N_MEMBERS)
    ensemble.x_mean, ensemble.x_scale = X.loc[rows].values.mean(axis=0), X.loc[rows].values.std(axis=0)
    ensemble.y_mean, ensemble.y_scale = Y.loc[rows].values.mean(axis=0), Y.loc[rows].values.std(axis=0)
    x, y = ensemble.to_tensor(X.loc[rows]), ensemble.scale_y(Y.loc[rows].values)
    evals = {name: (ensemble.to_tensor(X.loc[idx]).expand(N_MEMBERS, -1, -1).contiguous(), Y.loc[idx].values)
             for name, idx in [("training", rows), ("calibration", data["cal"]), ("validation", data["val"])]}
    y_stop = ensemble.scale_y(Y.loc[data["cal"]].values)
    models = []
    for seed in range(N_MEMBERS * repeat, N_MEMBERS * (repeat + 1)):
        torch.manual_seed(seed)
        models.append(CVAE(x.shape[1], y.shape[1], width, depth, SETTINGS["latent"], SETTINGS["beta"]))
    stacked = CVAE(x.shape[1], y.shape[1], 1, 1, SETTINGS["latent"], SETTINGS["beta"])
    for part in ["prior", "posterior", "decoder"]:
        setattr(stacked, part, stack_networks([getattr(m, part) for m in models]))
    optimizer = torch.optim.Adam(stacked.parameters(), lr=1e-3)
    history = []
    start = time.perf_counter()
    for epoch in range(n_epochs):
        stacked.train()
        order = torch.argsort(torch.rand(N_MEMBERS, len(x)), dim=1)
        for first in range(0, len(x), batch_size):
            batch = order[:, first:first + batch_size]
            loss = stacked.loss(x[batch], y[batch]).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        stacked.eval()
        with torch.no_grad():
            for name, (x_eval, y_eval) in evals.items():
                out = stacked.predict(x_eval)
                pred = ensemble.unscale_y(out.mean(dim=0))
                row = {"epoch": epoch, "set": name, **dict(zip(TARGETS, np.sqrt(np.mean((pred - y_eval) ** 2, axis=0))))}
                if name == "calibration":
                    row |= {f"member {i}": e for i, e in enumerate(torch.sqrt(torch.mean((out - y_stop) ** 2, dim=(1, 2))).numpy())}
                history.append(row)
    run = {"n": n, "width": width, "depth": depth, "parameters": n_parameters(width, depth), "members": N_MEMBERS,
           "train seconds": time.perf_counter() - start}
    return pd.DataFrame(history).assign(**run)


def stopping_epochs(curve, patience=50):
    """The epoch each member's early stopping (patience 50 on its calibration score) would have kept, as in train_cvaes."""
    cal = curve[curve["set"] == "calibration"].sort_values("epoch")
    epochs = []
    for member in [c for c in cal.columns if c.startswith("member ")]:
        best, best_epoch = np.inf, 0
        for epoch, error in zip(cal["epoch"], cal[member]):
            if error < best:
                best, best_epoch = error, epoch
            if epoch - best_epoch >= patience:
                break
        epochs.append(int(best_epoch))
    return epochs


def epoch_runs(data, runs=EPOCH_RUNS, path=EPOCHS):
    """Every (n, width, depth) of `runs` missing from the epoch cache, one at a time, saving after each; return the cache."""
    done = pd.read_csv(path) if path.exists() else None
    have = set() if done is None else set(done[["n", "width", "depth"]].itertuples(index=False, name=None))
    for job in runs:
        if job in have:
            continue
        done = pd.concat([done, epoch_curve(data, *job)], ignore_index=True)
        done.to_csv(path, index=False)
        print(f"epoch curve n {job[0]}, width {job[1]}, depth {job[2]}: {done['train seconds'].iloc[-1]:.0f} s", flush=True)
    return done


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    data = load_data()
    if sys.argv[1] == "curve":
        run_missing(curve_jobs(data), data)
    elif sys.argv[1] == "size":
        run_missing(size_jobs(data), data)
    elif sys.argv[1] == "epochs":
        epoch_runs(data)
    elif sys.argv[1] == "patience":
        run_missing(patience_jobs(data), data, LONG)
