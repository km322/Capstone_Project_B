"""Variational autoencoder (Task 2) and the conditional-VAE ensemble with calibrated 90% error bars (Tasks 3, 5-7).

The CVAE, the stacked training loop and the Ensemble come from Ketan's task5/ketan/surrogate.py, made independent of
any dataset: the ensemble takes the feature names it was trained on and works for the 11-input scan and the DIII-D inputs.
"""

import numpy as np
import torch


def network(n_in, n_out, width, depth):
    layers, size = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(size, width), torch.nn.SiLU()]
        size = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, n_out))


class VAE(torch.nn.Module):
    """Task 2: the encoder maps the inputs to a distribution over `latent` variables; the decoder maps them to the fluxes."""

    def __init__(self, n_in, n_out, width, depth, latent, beta):
        super().__init__()
        self.beta, self.latent = beta, latent
        self.encoder = network(n_in, 2 * latent, width, depth)
        self.decoder = network(latent, n_out, width, depth)

    def loss(self, x, y):
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu ** 2 - logvar.exp(), dim=-1))
        return torch.mean((self.decoder(z) - y) ** 2) + self.beta * kl

    def predict(self, x):
        mu, _ = self.encoder(x).chunk(2, dim=-1)
        return self.decoder(mu)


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
    return torch.nn.Sequential(*[StackedLinear(layers) if isinstance(layers[0], torch.nn.Linear) else torch.nn.SiLU()
                                 for layers in zip(*networks)])


def unstack_networks(stacked, networks):
    for i, net in enumerate(networks):
        for layer, side in zip(net, stacked):
            if isinstance(layer, torch.nn.Linear):
                layer.weight.data.copy_(side.weight.data[i].T)
                layer.bias.data.copy_(side.bias.data[i, 0])


def train_vae(seed, x, y, x_stop, y_stop, width, depth, latent, beta, batch_size=64, patience=50, max_epochs=3000):
    """One VAE (Adam, lr 1e-3), early-stopped on the RMSE of (x_stop, y_stop); returns the model and its best epoch."""
    torch.manual_seed(seed)
    model = VAE(x.shape[1], y.shape[1], width, depth, latent, beta)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_error, best_epoch, best_state = np.inf, 0, None
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(x))
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            loss = model.loss(x[batch], y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = torch.sqrt(torch.mean((model.predict(x_stop) - y_stop) ** 2)).item()
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch


def train_cvaes(seeds, x, y, x_stop, y_stop, width, depth, latent, beta, batch_size=64, patience=50, max_epochs=3000):
    """One CVAE per seed (Adam, own shuffles, early stopping on the RMSE of the stopping set), trained side by side.

    Each copy keeps its own initialization, batches, Adam state and stopping epoch; stacking only shares the Python
    overhead of each step. Returns the CVAEs and their best epochs.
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


class Scaler:
    """Standardize inputs and outputs with the training set's mean and standard deviation."""

    def fit(self, X, Y):
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        self.x_mean, self.x_scale = X.mean(axis=0), X.std(axis=0)
        self.y_mean, self.y_scale = Y.mean(axis=0), Y.std(axis=0)
        self.x_scale[self.x_scale == 0] = 1.0
        return self

    def x(self, X):
        return torch.tensor((np.asarray(X, dtype=float) - self.x_mean) / self.x_scale, dtype=torch.float32)

    def y(self, Y):
        return torch.tensor((np.asarray(Y, dtype=float) - self.y_mean) / self.y_scale, dtype=torch.float32)

    def unscale_y(self, y):
        return y.numpy().astype(float) * self.y_scale + self.y_mean


class Ensemble:
    """CVAEs with seeds first_seed, first_seed + 1, ...: spread^2 = disagreement^2 + mean own spread^2, and the 90%
    half-width is k * spread on the arcsinh scale, with k set by split-conformal calibration."""

    def __init__(self, features, targets, settings, n_members=10, first_seed=0, level=0.90):
        self.features, self.targets = list(features), list(targets)
        self.settings, self.n_members, self.first_seed, self.level = dict(settings), n_members, first_seed, level
        self.members, self.epochs, self.k = [], [], np.ones(len(self.targets))

    def fit(self, X, Y, X_stop, Y_stop, X_cal=None, Y_cal=None, **train_options):
        """Train on (X, Y), stop early on (X_stop, Y_stop) and calibrate k on (X_cal, Y_cal), which defaults to the stopping set."""
        self.scaler = Scaler().fit(X, Y)
        seeds = range(self.first_seed, self.first_seed + self.n_members)
        self.members, self.epochs = train_cvaes(seeds, self.scaler.x(X), self.scaler.y(Y), self.scaler.x(X_stop), self.scaler.y(Y_stop),
                                                **self.settings, **train_options)
        return self.calibrate(X_stop if X_cal is None else X_cal, Y_stop if Y_cal is None else Y_cal)

    def calibrate(self, X_cal, Y_cal):
        mean, spread = self.predict(X_cal)
        self.k = np.quantile(np.abs(np.asarray(Y_cal) - mean) / spread, self.level, axis=0)
        return self

    def predict_members(self, X):
        x = self.scaler.x(X)
        with torch.no_grad():
            return np.array([self.scaler.unscale_y(model.predict(x)) for model in self.members])

    def own_spread(self, model, X, n_samples=200):
        generator = torch.Generator().manual_seed(0)
        x = self.scaler.x(X)
        with torch.no_grad():
            draws = [self.scaler.unscale_y(model.sample(x, torch.randn((1, model.latent), generator=generator))) for _ in range(n_samples)]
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
        s = self.scaler
        torch.save({"features": self.features, "targets": self.targets, "settings": self.settings, "n_members": self.n_members,
                    "first_seed": self.first_seed, "level": self.level, "k": self.k.tolist(), "epochs": self.epochs,
                    "scaler": {name: getattr(s, name).tolist() for name in ["x_mean", "x_scale", "y_mean", "y_scale"]},
                    "members": [model.state_dict() for model in self.members]}, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=True)
        ensemble = cls(saved["features"], saved["targets"], saved["settings"], saved["n_members"], saved["first_seed"], saved["level"])
        ensemble.k, ensemble.epochs = np.array(saved["k"]), saved["epochs"]
        ensemble.scaler = Scaler()
        for name, value in saved["scaler"].items():
            setattr(ensemble.scaler, name, np.array(value))
        for state in saved["members"]:
            model = CVAE(len(ensemble.features), len(ensemble.targets), **ensemble.settings)
            model.load_state_dict(state)
            ensemble.members.append(model.eval())
        return ensemble
