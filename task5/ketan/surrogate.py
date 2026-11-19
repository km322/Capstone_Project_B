"""Shared code for Tasks 5 to 7: readers, features, split, baselines, CVAE ensemble, calibration, metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TEAM_TABLE = ROOT / "task4" / "team_d3d_db_table.csv"
TEAM_A_TABLE = ROOT / "task4" / "team_a_d3d_database.csv"
DATABASE = ROOT / "database" / "group_b_tglf_database.csv"
PROFILE_DIR = DATA / "task4_d3d" / "d3d_profile"
TEST_DIR = DATA / "d3d_profile_test"
SECOND_DIR = DATA / "d3d_profile_second"
RESULTS = Path(__file__).resolve().parent / "results"

TARGETS = ["Q_e", "Q_i", "Gamma_e"]
INPUTS = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "XNUE", "RMIN_LOC"]
FEATURES = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "log10_XNUE", "RMIN_LOC"]
FACTORS = ["f_Te", "f_Ti", "f_n", "f_tau", "f_nu"]
SETTINGS = {"width": 128, "depth": 3, "latent": 8, "beta": 0.03}
N_MEMBERS = 10
LEVEL = 0.90
FLUX_COLORS = {"Q_i": "#2a78d6", "Q_e": "#eb6834", "Gamma_e": "#1baf7a"}
COLORS = {"TGLF": "#222222", "training radii": "#b8b7b2", "baseline": "#8a8984"}


def species_names(columns):
    """Rename TGLF species keys from _1 / _2 to the team table's _e / _i."""
    return {c: c[:-2] + {"_1": "_e", "_2": "_i"}[c[-2:]] for c in columns if c[-2:] in ("_1", "_2")}


def add_shear(t):
    """Magnetic shear s from Q_PRIME_LOC = s * (q / r)^2."""
    t["SHEAR"] = t["Q_PRIME_LOC"] * (t["RMIN_LOC"] / t["Q_LOC"]) ** 2
    return t


def load_team(path=TEAM_TABLE):
    """The team's Task 4 database (ketan + jaden), indexed by member_case."""
    t = pd.read_csv(path)
    t.index = t["member"] + "_" + t["case"]
    t.index.name = "case_id"
    return t


def load_team_a(path=TEAM_A_TABLE):
    """Team A's database with species columns renamed to _e / _i."""
    t = pd.read_csv(path, index_col="case_id")
    return add_shear(t.rename(columns=species_names(t.columns)))


def load_set(name, path=DATABASE):
    """One set of the Group B database (test_varied, second, second_varied, wide, wide_qs, general, ...), species as _e / _i."""
    t = pd.read_csv(path, low_memory=False)
    t = t[t["set"] == name].set_index("case_id")
    return add_shear(t.rename(columns=species_names(t.columns)))


def read_input_tglf(path):
    """Every 'KEY = value' line of an input.tglf, numbers as floats."""
    params = {}
    for line in Path(path).read_text().splitlines():
        if " = " not in line:
            continue
        key, value = (s.strip() for s in line.split(" = ", 1))
        try:
            params[key] = float(value)
        except ValueError:
            params[key] = value
    return params


def read_answers(path):
    """The two tables of a *_answers.dat file: fluxes per radius, and base values and ranges of the varied inputs."""
    rows = [line.split() for line in open(path) if line.strip() and not line.startswith("#")]
    fluxes = pd.DataFrame([r for r in rows if len(r) == 5], columns=["radius", "r_over_a"] + TARGETS)
    ranges = pd.DataFrame([r for r in rows if len(r) == 17],
                          columns=["radius", "r_over_a"] + [f"{n}{s}" for n in ["RLTS_1", "RLTS_2", "RLNS", "TAUS_2", "XNUE"] for s in ["", "_min", "_max"]])
    return fluxes.set_index("radius").astype(float), ranges.set_index("radius").astype(float)


def load_profile(folder):
    """Inputs from rXXX/tglf_sat2/input.tglf, joined with the answers file's fluxes when there is one."""
    rows = {r.name: read_input_tglf(r / "tglf_sat2" / "input.tglf") for r in sorted(Path(folder).glob("r*")) if r.is_dir()}
    t = pd.DataFrame.from_dict(rows, orient="index")
    t = add_shear(t.rename(columns=species_names(t.columns)))
    t.index.name = "radius"
    t.insert(0, "radius", t.index)
    t.insert(1, "r_over_a", t["RMIN_LOC"])
    answers = sorted(Path(folder).glob("*answers.dat"))
    if answers:
        t = t.join(read_answers(answers[0])[0][TARGETS])
    return t


def drop_negative_q(t):
    """Remove cases with a negative heat flux (the brief's bad cases)."""
    bad = (t["Q_e"] < 0) | (t["Q_i"] < 0)
    return t[~bad].copy(), int(bad.sum())


def make_features(t, features=FEATURES):
    """The model inputs: the columns named in features, with XNUE and BETAE as log10."""
    X = t.copy()
    X["log10_XNUE"] = np.log10(X["XNUE"])
    if "BETAE" in X:
        X["log10_BETAE"] = np.log10(X["BETAE"])
    return X[list(features)]


def make_targets(t):
    return np.arcsinh(t[TARGETS].values)


def split(t, seed=0):
    """70% train / 10% calibration / 20% validation, stratified by radius when the set has named radii."""
    by_radius = "radius" in t and t["radius"].notna().all()
    train, rest = train_test_split(t.index, test_size=0.30, stratify=t["radius"] if by_radius else None, random_state=seed)
    cal, val = train_test_split(rest, test_size=2 / 3, stratify=t.loc[rest, "radius"] if by_radius else None, random_state=seed)
    return train, cal, val


class Baseline:
    """Linear (degree 1) or polynomial ridge (degree 2) regression, with one constant 90% half-width per output."""

    def __init__(self, degree, alpha=1.0):
        steps = [StandardScaler(), LinearRegression()] if degree == 1 else [StandardScaler(), PolynomialFeatures(degree), Ridge(alpha=alpha)]
        self.model = make_pipeline(*steps)

    def fit(self, X, Y, X_cal, Y_cal):
        self.model.fit(X.values, Y)
        self.half = np.quantile(np.abs(Y_cal - self.predict(X_cal)), LEVEL, axis=0)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float))

    def interval(self, X):
        mean = self.predict(X)
        return mean, np.tile(self.half, (len(mean), 1))


class RadiusBaseline(Baseline):
    """The same regression fit separately at each database radius on the five varied inputs, linear in r/a between radii."""

    def fit(self, X, Y, X_cal, Y_cal):
        r = X["RMIN_LOC"].values
        self.radii = np.unique(r)
        self.models = [clone(self.model).fit(X.drop(columns="RMIN_LOC").values[r == x], Y[r == x]) for x in self.radii]
        self.half = np.quantile(np.abs(Y_cal - self.predict(X_cal)), LEVEL, axis=0)
        return self

    def predict(self, X):
        r, x = X["RMIN_LOC"].values, X.drop(columns="RMIN_LOC").values
        each = np.stack([model.predict(x) for model in self.models])
        j = np.clip(np.searchsorted(self.radii, r), 1, len(self.radii) - 1)
        w = np.clip((r - self.radii[j - 1]) / (self.radii[j] - self.radii[j - 1]), 0, 1)[:, None]
        rows = np.arange(len(r))
        return (1 - w) * each[j - 1, rows] + w * each[j, rows]


def network(n_in, n_out, width, depth):
    layers, size = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(size, width), torch.nn.SiLU()]
        size = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, n_out))


class CVAE(torch.nn.Module):
    """Conditional VAE: z comes from a prior p(z | inputs); the decoder sees the inputs and z."""

    def __init__(self, n_in, n_out, width, depth, latent, beta):
        super().__init__()
        self.beta, self.latent = beta, latent
        self.prior = network(n_in, 2 * latent, width, depth)
        self.posterior = network(n_in + n_out, 2 * latent, width, depth)
        self.decoder = network(n_in + latent, n_out, width, depth)

    def loss(self, x, y):
        mu_q, logvar_q = self.posterior(torch.cat([x, y], dim=-1)).chunk(2, dim=-1)
        mu_p, logvar_p = self.prior(x).chunk(2, dim=-1)
        z = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * logvar_q)
        kl = 0.5 * torch.mean(torch.sum(logvar_p - logvar_q + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp() - 1, dim=-1), dim=-1)
        return torch.mean((self.decoder(torch.cat([x, z], dim=-1)) - y) ** 2, dim=(-2, -1)) + self.beta * kl

    def predict(self, x):
        mu_p, _ = self.prior(x).chunk(2, dim=-1)
        return self.decoder(torch.cat([x, mu_p], dim=-1))

    def sample(self, x, noise):
        mu_p, logvar_p = self.prior(x).chunk(2, dim=-1)
        return self.decoder(torch.cat([x, mu_p + noise * torch.exp(0.5 * logvar_p)], dim=-1))


class StackedLinear(torch.nn.Module):
    """The same Linear layer of several networks side by side: (members, batch, in) -> (members, batch, out)."""

    def __init__(self, layers):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.stack([layer.weight.detach().T for layer in layers]))
        self.bias = torch.nn.Parameter(torch.stack([layer.bias.detach()[None] for layer in layers]))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


def stack_networks(networks):
    return torch.nn.Sequential(*[StackedLinear(layers) if isinstance(layers[0], torch.nn.Linear) else torch.nn.SiLU() for layers in zip(*networks)])


def unstack_networks(stacked, networks):
    for i, net in enumerate(networks):
        for layer, side in zip(net, stacked):
            if isinstance(layer, torch.nn.Linear):
                layer.weight.data.copy_(side.weight.data[i].T)
                layer.bias.data.copy_(side.bias.data[i, 0])


def train_cvaes(seeds, x, y, x_stop, y_stop, width, depth, latent, beta, batch_size=64, patience=50, max_epochs=3000):
    """One CVAE per seed, as in Task 4 (Adam, own shuffles, early stopping on the RMSE of a held-out stopping set:
    calibration in Task 5, never the validation set), trained side by side.

    Each copy keeps its own initialization, batches, Adam state and stopping epoch; stacking only shares the
    Python overhead of each step. Returns the CVAEs and their best epochs.
    """
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        models.append(CVAE(x.shape[1], y.shape[1], width, depth, latent, beta))
    stacked = CVAE(x.shape[1], y.shape[1], 1, 1, latent, beta)
    for part in ["prior", "posterior", "decoder"]:
        setattr(stacked, part, stack_networks([getattr(m, part) for m in models]))
    optimizer = torch.optim.Adam(stacked.parameters(), lr=1e-3)
    n = len(models)
    x_stop = x_stop.expand(n, -1, -1).contiguous()
    best_error, best_epoch, stopped = np.full(n, np.inf), np.zeros(n, int), np.zeros(n, bool)
    best_state = {name: value.clone() for name, value in stacked.state_dict().items()}
    for epoch in range(max_epochs):
        stacked.train()
        order = torch.argsort(torch.rand(n, len(x)), dim=1)
        for start in range(0, len(x), batch_size):
            batch = order[:, start:start + batch_size]
            loss = stacked.loss(x[batch], y[batch]).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        stacked.eval()
        with torch.no_grad():
            error = torch.sqrt(torch.mean((stacked.predict(x_stop) - y_stop) ** 2, dim=(1, 2))).numpy()
        better = (error < best_error) & ~stopped
        best_error[better], best_epoch[better] = error[better], epoch
        for name, value in stacked.state_dict().items():
            best_state[name][better] = value[better]
        stopped |= epoch - best_epoch >= patience
        if stopped.all():
            break
    stacked.load_state_dict(best_state)
    for part in ["prior", "posterior", "decoder"]:
        unstack_networks(getattr(stacked, part), [getattr(m, part) for m in models])
    return [m.eval() for m in models], best_epoch.tolist()


class Ensemble:
    """CVAEs with seeds first_seed, first_seed + 1, ...: spread^2 = disagreement^2 + mean own spread^2, 90% half-width = k * spread (arcsinh scale)."""

    def __init__(self, settings=SETTINGS, n_members=N_MEMBERS, features=FEATURES, targets=TARGETS, first_seed=0):
        self.settings, self.n_members, self.first_seed = dict(settings), n_members, first_seed
        self.features, self.targets = list(features), list(targets)
        self.members, self.epochs, self.k = [], [], np.ones(len(self.targets))

    def fit(self, X, Y, X_cal, Y_cal, **train_options):
        """Train on (X, Y), stop early and calibrate k on (X_cal, Y_cal)."""
        self.x_mean, self.x_scale = X.values.mean(axis=0), X.values.std(axis=0)
        self.y_mean, self.y_scale = Y.mean(axis=0), Y.std(axis=0)
        x, y = self.to_tensor(X), self.scale_y(Y)
        x_cal, y_cal = self.to_tensor(X_cal), self.scale_y(Y_cal)
        seeds = range(self.first_seed, self.first_seed + self.n_members)
        self.members, self.epochs = train_cvaes(seeds, x, y, x_cal, y_cal, **self.settings, **train_options)
        return self.calibrate(X_cal, Y_cal)

    def calibrate(self, X_cal, Y_cal, level=LEVEL):
        mean, spread = self.predict(X_cal)
        self.k = np.quantile(np.abs(Y_cal - mean) / spread, level, axis=0)
        return self

    def to_tensor(self, X):
        return torch.tensor((np.asarray(X, dtype=float) - self.x_mean) / self.x_scale, dtype=torch.float32)

    def scale_y(self, Y):
        return torch.tensor((np.asarray(Y, dtype=float) - self.y_mean) / self.y_scale, dtype=torch.float32)

    def unscale_y(self, y):
        return y.numpy().astype(float) * self.y_scale + self.y_mean

    def predict_members(self, X):
        x = self.to_tensor(X)
        with torch.no_grad():
            return np.array([self.unscale_y(model.predict(x)) for model in self.members])

    def own_spread(self, model, X, n_samples=200):
        generator = torch.Generator().manual_seed(0)
        x = self.to_tensor(X)
        with torch.no_grad():
            draws = [self.unscale_y(model.sample(x, torch.randn((1, model.latent), generator=generator))) for _ in range(n_samples)]
        return np.array(draws).std(axis=0)

    def predict(self, X):
        """Ensemble mean and raw spread, arcsinh scale."""
        preds = self.predict_members(X)
        own = np.mean([self.own_spread(model, X) ** 2 for model in self.members], axis=0)
        return preds.mean(axis=0), np.sqrt(preds.std(axis=0) ** 2 + own)

    def interval(self, X):
        """Ensemble mean and calibrated 90% half-width, arcsinh scale."""
        mean, spread = self.predict(X)
        return mean, self.k * spread

    def save(self, path):
        torch.save({
            "settings": self.settings, "n_members": self.n_members, "features": self.features, "targets": self.targets,
            "level": LEVEL, "k": self.k.tolist(), "epochs": self.epochs,
            "x_mean": self.x_mean.tolist(), "x_scale": self.x_scale.tolist(),
            "y_mean": self.y_mean.tolist(), "y_scale": self.y_scale.tolist(),
            "members": [model.state_dict() for model in self.members],
        }, path)


def load_ensemble(path=RESULTS / "ensemble.pt"):
    """Rebuild a saved Ensemble (state dicts, scalers, k, settings, feature names)."""
    saved = torch.load(path, weights_only=True)
    ensemble = Ensemble(saved["settings"], saved["n_members"], saved["features"], saved["targets"])
    for name in ["k", "x_mean", "x_scale", "y_mean", "y_scale"]:
        setattr(ensemble, name, np.array(saved[name]))
    ensemble.epochs = saved["epochs"]
    for state in saved["members"]:
        model = CVAE(len(ensemble.features), len(ensemble.targets), **ensemble.settings)
        model.load_state_dict(state)
        ensemble.members.append(model.eval())
    return ensemble


def to_gb(mean, half):
    """Arcsinh mean and half-width to gB: prediction, distance down to the lower bound, distance up to the upper bound."""
    center = np.sinh(mean)
    return center, center - np.sinh(mean - half), np.sinh(mean + half) - center


def score(Y_true, Y_pred):
    """RMSE and R^2 on the arcsinh scale, median |error| in gB, and median relative error for the heat fluxes."""
    Y_true, Y_pred = np.asarray(Y_true), np.asarray(Y_pred)
    true, pred = np.sinh(Y_true), np.sinh(Y_pred)
    relative = np.median(np.abs(pred - true) / np.abs(true), axis=0) * 100
    return pd.DataFrame({
        "RMSE (arcsinh)": np.sqrt(np.mean((Y_pred - Y_true) ** 2, axis=0)),
        "R2 (arcsinh)": [r2_score(Y_true[:, j], Y_pred[:, j]) for j in range(Y_true.shape[1])],
        "median |error| (gB)": np.median(np.abs(pred - true), axis=0),
        "median rel. error (%)": [relative[j] if t.startswith("Q") else np.nan for j, t in enumerate(TARGETS)],
    }, index=TARGETS)


def coverage(Y, mean, half):
    """Share of true values inside mean +- half, per output."""
    return np.mean(np.abs(np.asarray(Y) - mean) <= half, axis=0)


def coverage_curve(Y, mean, half90, levels):
    """Observed coverage at each nominal level, reading the calibrated 90% bar as 1.645 Gaussian sigmas."""
    scale = norm.ppf(0.5 + np.asarray(levels) / 2) / norm.ppf(0.5 + LEVEL / 2)
    return np.array([coverage(Y, mean, s * half90) for s in scale])


def predict_intervals(t, ensemble, baselines):
    """Arcsinh mean and 90% half-width of the CVAE ensemble ("cvae") and of each baseline, for every case of t."""
    X = make_features(t)
    return {"cvae": ensemble.interval(make_features(t, ensemble.features)), **{name: model.interval(X) for name, model in baselines.items()}}


def metrics_table(Y, intervals):
    """Per model and output: accuracy (score), 90% coverage and mean 90% half-width on the arcsinh scale."""
    parts = {}
    for name, (mean, half) in intervals.items():
        part = score(Y, mean)
        part["90% coverage"] = coverage(Y, mean, half)
        part["mean half-width (arcsinh)"] = half.mean(axis=0)
        parts[name] = part
    return pd.concat(parts, names=["model", "output"])


def prediction_table(t, set_name, intervals):
    """One row per case (case id, or the radius folder): set, radius, inputs, factors, and per output the truth and each model's prediction with its 90% bar in gB.

    err_lo / err_hi are the distances (gB) from the prediction down to the lower and up to the upper end of the bar;
    the bar is symmetric on the arcsinh scale, so it is asymmetric in gB. The CVAE also keeps its arcsinh mean and half-width.
    """
    keep = ["radius", "r_over_a"] + INPUTS + [f for f in FACTORS if f in t.columns]
    out = t[keep].copy()
    out.insert(0, "set", set_name)
    columns = {}
    for j, target in enumerate(TARGETS):
        if target in t.columns:
            columns[f"{target}_true"] = t[target].values
        for name, (mean, half) in intervals.items():
            center, low, high = to_gb(mean[:, j], half[:, j])
            columns.update({f"{target}_{name}": center, f"{target}_{name}_err_lo": low, f"{target}_{name}_err_hi": high})
            if name == "cvae":
                columns.update({f"{target}_cvae_asinh": mean[:, j], f"{target}_cvae_half_asinh": half[:, j]})
    table = pd.concat([out, pd.DataFrame(columns, index=t.index)], axis=1)
    table.index.name = "case"
    return table
