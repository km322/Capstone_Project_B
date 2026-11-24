"""Figures for the report. One palette for the whole project (validated for colour-vision deficiency with the dataviz
validator): the three fluxes keep the same colour in every figure, models are told apart by a fixed categorical order,
and grey is reserved for reference lines (TGLF, targets, perfect agreement). Series are labelled directly or by legend,
never by colour alone."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FLUX_COLORS = {"Q_i": "#2a78d6", "Q_e": "#eb6834", "Gamma_e": "#1baf7a"}
FLUX_LABELS = {"Q_i": "$Q_i$", "Q_e": "$Q_e$", "Gamma_e": r"$\Gamma_e$"}
MODEL_ORDER = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#d9a400", "#e34948"]
REFERENCE = "#8a8984"
INK = "#222222"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9993", "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, path):
    """Save as PDF for the report and PNG for the notebooks (GitHub renders PNG, not PDF)."""
    if fig._suptitle is not None:  # keep the figure title clear of the panel titles
        fig._suptitle.set_y(1.06)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def asinh_axes(ax, values, ticks=(-10, -1, 0, 1, 10, 100, 1000)):
    """Symmetric arcsinh axes (linear through 0, log-like above 1) on both x and y, spanning the values."""
    low, high = np.arcsinh(np.nanmin(values)), np.arcsinh(np.nanmax(values))
    pad = 0.05 * (high - low)
    shown = [t for t in ticks if low - pad <= np.arcsinh(t) <= high + pad]
    for which in "xy":
        getattr(ax, f"set_{which}scale")("asinh")
        getattr(ax, f"set_{which}lim")(np.sinh(low - pad), np.sinh(high + pad))
        getattr(ax, f"set_{which}ticks")(shown, [f"{t:g}" for t in shown])
        getattr(ax, f"{which}axis").set_minor_locator(plt.NullLocator())


def parity(path, Y_true, Y_pred, targets, title):
    """Predicted against TGLF for each flux, gB on arcsinh axes; the dashed line is perfect agreement."""
    fig, axes = plt.subplots(1, len(targets), figsize=(2.4 * len(targets), 2.5))
    for ax, j, t in zip(np.atleast_1d(axes), range(len(targets)), targets):
        true, pred = np.sinh(Y_true[:, j]), np.sinh(Y_pred[:, j])
        both = np.concatenate([true, pred])
        ax.plot([both.min(), both.max()], [both.min(), both.max()], "--", color=REFERENCE, lw=1)
        ax.scatter(true, pred, s=6, alpha=0.45, color=FLUX_COLORS[t], linewidths=0)
        asinh_axes(ax, both)
        ax.set_title(FLUX_LABELS[t])
        ax.set_xlabel("TGLF (gB)")
    np.atleast_1d(axes)[0].set_ylabel("surrogate (gB)")
    fig.suptitle(title, fontsize=9)
    save(fig, path)


def calibration(path, levels, observed, targets, title):
    """Observed against nominal coverage per flux; the dashed diagonal is honest error bars."""
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    ax.plot([0, 1], [0, 1], "--", color=REFERENCE, lw=1)
    for j, t in enumerate(targets):
        ax.plot(levels, observed[:, j], "-o", ms=3, color=FLUX_COLORS[t], label=FLUX_LABELS[t])
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed coverage")
    ax.set_title(title)
    ax.legend(loc="upper left")
    save(fig, path)


def model_bars(path, table, metric, targets, title, target_line=None):
    """Grouped bars: one group per flux, one bar per model (fixed model order)."""
    models = list(dict.fromkeys(table.index.get_level_values("model")))
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * len(models) * len(targets) / 1.5, 2.6))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        values = [table.loc[(model, t), metric] for t in targets]
        ax.bar(np.arange(len(targets)) + (i - (len(models) - 1) / 2) * width, values, width * 0.92, color=MODEL_ORDER[i % len(MODEL_ORDER)],
               label=model, edgecolor="white", linewidth=0.5)
    if target_line is not None:
        ax.axhline(target_line, ls="--", color=REFERENCE, lw=1)
    ax.set_xticks(range(len(targets)), [FLUX_LABELS[t] for t in targets])
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=min(3, len(models)), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, path)


def per_radius(path, radii, values, targets, ylabel, title, reference=None):
    """A metric against r/a for each flux (values: radii x targets)."""
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    if reference is not None:
        ax.axhline(reference, ls="--", color=REFERENCE, lw=1)
    for j, t in enumerate(targets):
        ax.plot(radii, values[:, j], "-o", ms=3, color=FLUX_COLORS[t], label=FLUX_LABELS[t])
    ax.set_xlabel("r/a")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    save(fig, path)


def learning_curve(path, curve, fits, targets, title):
    """Validation RMSE against training cases (log-log), with the fitted power law plus floor dashed."""
    fig, axes = plt.subplots(1, len(targets), figsize=(2.5 * len(targets), 2.5), sharey=True)
    for ax, t in zip(axes, targets):
        c = curve[curve["output"] == t].groupby("n")["RMSE (arcsinh)"].agg(["mean", "min", "max"])
        ax.fill_between(c.index, c["min"], c["max"], color=FLUX_COLORS[t], alpha=0.15, linewidth=0)
        ax.plot(c.index, c["mean"], "o", color=FLUX_COLORS[t], ms=4)
        if t in fits:
            a, b, floor = fits[t]
            n = np.geomspace(c.index.min(), c.index.max() * 4, 100)
            ax.plot(n, a * n ** -b + floor, "--", color=FLUX_COLORS[t], lw=1.2)
            ax.axhline(floor, ls=":", color=REFERENCE, lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training cases")
        ax.set_title(FLUX_LABELS[t])
    axes[0].set_ylabel("validation RMSE (arcsinh)")
    fig.suptitle(title, fontsize=9)
    save(fig, path)
