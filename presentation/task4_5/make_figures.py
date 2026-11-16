"""Figures for the Task 4 + 5 deck: one PNG per slide in figures/, 1760 pt wide (2x pixels), 880 pt tall or less for the square panels.

Reads the Task 4 tables, data/task4_d3d (profile answers, our TGLF outputs, nbasis_study) and task5/ketan/results/*.csv.
No training. Run: /opt/homebrew/anaconda3/bin/python make_figures.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
from fontTools.ttLib import TTCollection

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerLine2D, HandlerTuple
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "task5" / "ketan"))
from surrogate import FLUX_COLORS, PROFILE_DIR, RESULTS, TARGETS, coverage_curve, drop_negative_q, load_team, load_team_a, read_answers

TASK4 = ROOT / "data" / "task4_d3d"
OUT = Path(__file__).resolve().parent / "figures"
SIZE = (1760 / 72, 880 / 72)
DPI = 144
INK, MUTED, GRID = "#222222", "#6b6a66", "#e6e5e1"
COLORS = {"cloud": "#b8b7b2", "baseline": "#8a8984", "Team A": "#7a5cc4"}
LABELS = {"Q_e": r"$Q_\mathregular{e}$", "Q_i": r"$Q_\mathregular{i}$", "Gamma_e": r"$\Gamma_\mathregular{e}$"}
TICKS = {"Q_e": [0, 1, 3, 10, 30, 100, 300], "Q_i": [0, 1, 3, 10, 30, 100, 300], "Gamma_e": [-10, -3, -1, 0, 1, 3, 10]}
MODELS = {"linear": "linear", "poly": "poly ridge", "poly_radius": "poly ridge per radius", "cvae": "CVAE ensemble"}
SETS = {"validation": ("validation", "o", "-"), "team_a": ("Team A", "s", "--"), "test_radii": ("12 test radii", "^", "none")}
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
RNG = np.random.default_rng(0)


def medium_face():
    """Register Helvetica Neue Medium (the slide titles' face); matplotlib reads only the first face of the system .ttc."""
    path = Path(tempfile.gettempdir()) / "HelveticaNeue-Medium.ttf"
    if not path.exists():
        next(f for f in TTCollection("/System/Library/Fonts/HelveticaNeue.ttc") if f["name"].getDebugName(6) == "HelveticaNeue-Medium").save(path)
    font_manager.fontManager.addfont(path)


medium_face()
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 18, "axes.labelsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#bdbcb7", "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8, "axes.labelpad": 10,
    "lines.linewidth": 3, "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 18,
    "mathtext.fontset": "custom", "mathtext.rm": "Helvetica Neue", "mathtext.it": "Helvetica Neue:italic",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def figure(nrows=1, ncols=1, **kwargs):
    """A figure filling the slide's image area."""
    return plt.subplots(nrows, ncols, figsize=SIZE, layout="constrained", **kwargs)


def squares(n=3, side=470, left=102, gap=110, bottom=66, top=68):
    """A figure of n square panels side by side, placed by hand so every panel and gap is the same size (in points).

    The figure is only as tall as the panels need, so the slide places it under the title like the full-size figures.
    """
    width, height = SIZE[0] * 72, bottom + side + top
    fig = plt.figure(figsize=(SIZE[0], height / 72))
    return fig, [fig.add_axes([(left + i * (side + gap)) / width, bottom / height, side / width, side / height]) for i in range(n)]


def save(fig, name):
    if fig.get_layout_engine() is not None:
        fig.get_layout_engine().set(w_pad=0.15, h_pad=0.15, wspace=0.06, hspace=0.06)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    Image.open(OUT / name).convert("RGB").save(OUT / name)
    print("wrote", name)


def arcsinh_axis(ax, which, ticks, values, pad=0.05):
    """arcsinh axis (log-like above 1, linear through 0) spanning the values, with plain tick labels."""
    low, high = np.arcsinh(np.min(values)), np.arcsinh(np.max(values))
    margin = pad * (high - low)
    getattr(ax, f"set_{which}scale")("asinh")
    shown = [t for t in ticks if low - margin <= np.arcsinh(t) <= high + margin]
    getattr(ax, f"set_{which}ticks")(shown, [f"{t:g}" for t in shown])
    getattr(ax, f"set_{which}lim")(np.sinh(low - margin), np.sinh(high + margin))
    getattr(ax, f"{which}axis").set_minor_locator(plt.NullLocator())


def gbflux(case):
    """Q_e, Q_i, Gamma_e from a case folder's out.tglf.gbflux (Gamma block, then Q block; electrons first)."""
    values = np.loadtxt(case / "tglf_sat2" / "out.tglf.gbflux")
    return {"Q_e": values[2], "Q_i": values[3], "Gamma_e": values[0]}


def read_cases(folder):
    return pd.DataFrame({case.name: gbflux(case) for case in sorted(folder.iterdir()) if case.is_dir()}).T


def jitter(x, width):
    return x + RNG.uniform(-width, width, len(x))


def label(ax, text, xy, xytext, ha="left"):
    """Direct label with a thin leader line."""
    ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va="center", fontsize=18, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1.2, "shrinkA": 4, "shrinkB": 6})


def flux_dots(**kwargs):
    """Legend handle: one dot per output color."""
    return tuple(Line2D([], [], ls="none", marker="o", ms=12, color=FLUX_COLORS[t], **kwargs) for t in TARGETS)


class FlushRight(HandlerLine2D):
    """Marker-only legend handles drawn flush with the right of their box, so every marker sits the same distance from its label."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        artists = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
        if orig_handle.get_linestyle() == "None":
            line = artists[0]
            line.set_xdata(np.full(3, width - xdescent - (line.get_markersize() + line.get_markeredgewidth()) / 2))
        return artists


HANDLERS = {tuple: HandlerTuple(ndivide=None, pad=0.3), Line2D: FlushRight()}


def key(where, handles, labels, ncol, **kwargs):
    """One-row key, frameless; tuples of handles draw side by side."""
    return where.legend(handles, labels, ncol=ncol, fontsize=20, columnspacing=2.2, handletextpad=0.6, handler_map=HANDLERS, **kwargs)


def predictions(name):
    return pd.read_csv(RESULTS / f"predictions_{name}.csv", index_col="case")


def inside(p, target, model):
    """Whether TGLF falls inside a model's 90% bar (the bars are symmetric on the arcsinh scale)."""
    y = np.arcsinh(p[f"{target}_true"])
    if model == "cvae":
        return (y - p[f"{target}_cvae_asinh"]).abs() <= p[f"{target}_cvae_half_asinh"]
    low = np.arcsinh(p[f"{target}_{model}"] - p[f"{target}_{model}_err_lo"])
    high = np.arcsinh(p[f"{target}_{model}"] + p[f"{target}_{model}_err_hi"])
    return (y >= low - 1e-12) & (y <= high + 1e-12)


def profile_check():
    """Task 4: our local TGLF on the 13 radii against the given answers, with the database cloud behind."""
    answers, _ = read_answers(PROFILE_DIR / "d3d_profile_answers.dat")
    ours = pd.DataFrame({r: gbflux(PROFILE_DIR / r) for r in answers.index}).T
    team, _ = drop_negative_q(load_team())
    fig, axes = figure(1, 3)
    for ax, target in zip(axes, TARGETS):
        ax.scatter(jitter(team["r_over_a"].values, 0.016), team[target], s=9, color=FLUX_COLORS[target], alpha=0.18, lw=0)
        ax.plot(answers["r_over_a"], ours[target], "-", color=INK, lw=2, zorder=3)
        ax.plot(answers["r_over_a"], answers[target], "o", ms=17, mfc="none", mec=INK, mew=2, zorder=4)
        ax.plot(answers["r_over_a"], ours[target], "o", ms=7, color=INK, zorder=5)
        arcsinh_axis(ax, "y", TICKS[target], np.concatenate([team[target], answers[target]]))
        ax.set_xlabel("r/a")
        ax.set_ylabel(f"{LABELS[target]} (gB)")
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    key(fig, [Line2D([], [], ls="none", marker="o", ms=7, color=INK), Line2D([], [], ls="none", marker="o", ms=17, mfc="none", mec=INK, mew=2),
              flux_dots(alpha=0.5)], ["our TGLF", "given answers", f"{len(team):,} database cases"], 3, loc="outside upper center")
    save(fig, "01_profile_check.png")


def database_inputs():
    """Task 4: the five varied inputs against r/a, our database and Team A's side by side around the base profile."""
    (team, _), (team_a, _) = drop_negative_q(load_team()), drop_negative_q(load_team_a())
    _, base = read_answers(PROFILE_DIR / "d3d_profile_answers.dat")
    columns = [("RLTS_1", "RLTS_e", "RLTS_1"), ("RLTS_2", "RLTS_i", "RLTS_2"), ("RLNS_1", "RLNS_i", "RLNS"),
               ("TAUS_2", "TAUS_i", "TAUS_2"), ("XNUE", "XNUE", "XNUE")]
    fig, axes = figure(2, 3, sharex=True)
    spare = axes[0, 2]
    for ax, (name, ours, answer) in zip([axes[0, 0], axes[0, 1], *axes[1]], columns):
        ax.scatter(jitter(team["r_over_a"].values - 0.0105, 0.0065), team[ours], s=4, color=COLORS["baseline"], alpha=0.3, lw=0)
        ax.scatter(jitter(team_a["r_over_a"].values + 0.0105, 0.0065), team_a[ours], s=4, color=COLORS["Team A"], alpha=0.4, lw=0)
        ax.plot(base["r_over_a"], base[answer], "o-", color=INK, ms=6, lw=2)
        ax.set_ylabel(name)
        if name == "XNUE":
            ax.set_yscale("log")
            ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"])
            ax.yaxis.set_minor_locator(plt.NullLocator())
    for ax in axes[1]:
        ax.set_xlabel("r/a")
    axes[0, 0].set_xticks([0.2, 0.4, 0.6, 0.8])
    spare.axis("off")
    spare.legend(handles=[
        Line2D([], [], ls="none", marker="o", ms=12, color=COLORS["baseline"], label=f"our team, {len(team):,} cases"),
        Line2D([], [], ls="none", marker="o", ms=12, color=COLORS["Team A"], label=f"Team A, {len(team_a):,} (held out)"),
        Line2D([], [], marker="o", ms=8, lw=2, color=INK, label="base profile"),
    ], loc="center", fontsize=20, handletextpad=0.6, labelspacing=1.1, handler_map=HANDLERS)
    fig.align_ylabels(axes[:, 0])
    save(fig, "02_database_inputs.png")


def nbasis():
    """Task 4: the 13 profile radii rerun at scan_db's NBASIS 4 / 2 against the given 12 / 12 (log y, so a constant ratio is a constant gap)."""
    answers, _ = read_answers(PROFILE_DIR / "d3d_profile_answers.dat")
    scan_profile = read_cases(TASK4 / "nbasis_study" / "scan_profile").loc[answers.index]
    fig, axes = figure(1, 3)
    for ax, target in zip(axes, TARGETS):
        ax.axvspan(0.175, 0.375, color="#f3f2ee", lw=0, zorder=0)
        ax.plot(answers["r_over_a"], answers[target], "o-", color=FLUX_COLORS[target], ms=10)
        ax.plot(answers["r_over_a"], scan_profile[target], "s--", color=INK, ms=9, lw=2.5)
        values = np.concatenate([scan_profile[target], answers[target]])
        if target == "Gamma_e":
            ax.set_yticks([-1, -0.5, 0, 0.5, 1], ["-1", "-0.5", "0", "0.5", "1"])
        else:
            low, high = np.log10(values.min()), np.log10(values.max())
            ax.set_yscale("log")
            ax.set_ylim(10 ** (low - 0.08 * (high - low)), 10 ** (high + 0.05 * (high - low)))
            ax.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
            ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(0.175, 0.825)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("r/a")
        ax.set_ylabel(f"{LABELS[target]} (gB)")
        ax.text(0.275, 0.02, "core", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=18, color=MUTED)
    q_i = answers["Q_i"]
    label(axes[1], "NBASIS 12 / 12\n(database setting)", (0.35, q_i["r035"]), (0.43, 25))
    label(axes[1], "13 radii rerun at 4 / 2\n(scan_db's setting)", (0.30, scan_profile.loc["r030", "Q_i"]), (0.43, 0.5))
    axes[0].text(0.05, 0.97, "Task 2-3 surrogates (scan_db, 4 / 2)\nlearned a different TGLF in the core\nthan this database (12 / 12)",
                 transform=axes[0].transAxes, ha="left", va="top", fontsize=18, color=INK, linespacing=1.4)
    save(fig, "03_nbasis.png")


def accuracy():
    """Task 5: error per output and model on validation, Team A and the 12 test radii: median (tick) to RMSE (marker), against TGLF's ~5% noise."""
    rows, offsets = list(MODELS), dict(zip(SETS, [-0.24, 0, 0.24]))
    sets = {name: predictions(name) for name in SETS}
    fig, axes = figure(1, 3, sharey=True)
    for ax, target in zip(axes, TARGETS):
        if target != "Gamma_e":
            ax.axvline(0.05, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
            ax.text(0.054, -0.6, "TGLF noise ~5% (brief)", fontsize=18, color=MUTED, va="center", ha="left",
                    bbox={"fc": "white", "ec": "none", "pad": 2}, zorder=2)
        for i, model in enumerate(rows):
            color = FLUX_COLORS[target] if model == "cvae" else COLORS["baseline"]
            for name, (_, marker, _) in SETS.items():
                p, y = sets[name], i + offsets[name]
                prediction = p[f"{target}_cvae_asinh"] if model == "cvae" else np.arcsinh(p[f"{target}_{model}"])
                error = (np.arcsinh(p[f"{target}_true"]) - prediction).abs()
                median, rmse = error.median(), np.sqrt((error ** 2).mean())
                ax.plot([median, rmse], [y, y], color=color, lw=2, zorder=2)
                ax.plot(median, y, "|", ms=13, mew=2.5, color=color, zorder=3)
                ax.plot(rmse, y, marker, ms=13, color=color, mfc="white" if name == "team_a" else color, mew=2.5, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.007, 0.8)
        ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel(f"{LABELS[target]} error (arcsinh)")
        ax.grid(axis="y", visible=False)
        for i in range(len(rows) - 1):
            ax.axhline(i + 0.5, color=GRID, lw=1)
    axes[0].set_yticks(range(len(rows)), [MODELS[m] for m in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.75)
    key(fig, [Line2D([], [], ls="none", marker=marker, ms=13, color=MUTED, mfc="white" if name == "team_a" else MUTED, mew=2.5)
              for name, (_, marker, _) in SETS.items()] + [Line2D([], [], color=MUTED, lw=2, marker="|", ms=13, mew=2.5)],
        [label_ for label_, _, _ in SETS.values()] + ["median (tick) to RMSE (marker)"], 4, loc="outside upper center")
    save(fig, "04_accuracy.png")


def parity():
    """Task 5: CVAE and the best baseline against TGLF on Team A's held-out cases."""
    p = predictions("team_a")
    fig, axes = squares()
    for ax, target in zip(axes, TARGETS):
        truth, cvae, baseline = p[f"{target}_true"], p[f"{target}_cvae"], p[f"{target}_poly_radius"]
        shown = np.concatenate([truth, cvae])
        arcsinh_axis(ax, "x", TICKS[target], shown, pad=0.03)
        arcsinh_axis(ax, "y", TICKS[target], shown, pad=0.03)
        low, high = ax.get_ylim()
        outside = ((baseline < low) | (baseline > high)).sum()
        ax.plot([low, high], [low, high], color=MUTED, lw=1.5, zorder=1)
        ax.scatter(truth, baseline.clip(low, high), s=10, color=COLORS["baseline"], alpha=0.3, lw=0, zorder=2, clip_on=False)
        ax.scatter(truth, cvae, s=10, color=FLUX_COLORS[target], alpha=0.45, lw=0, zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"TGLF {LABELS[target]} (gB)")
        ax.set_ylabel(f"predicted {LABELS[target]} (gB)")
        if outside:
            ax.text(0.97, 0.03, f"{outside} baseline points beyond\nthe axes, drawn on the edge", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=18, color=MUTED, linespacing=1.3)
    key(axes[1], [flux_dots(), Line2D([], [], ls="none", marker="o", ms=12, color=COLORS["baseline"])],
        ["CVAE ensemble", "best baseline (poly ridge per radius)"], 2, loc="lower center", bbox_to_anchor=(0.5, 1.03))
    save(fig, "05_parity_team_a.png")


def test_radii():
    """Task 5: the 12 test radii, TGLF against the CVAE with its 90% bar, and each miss in bar units."""
    p = predictions("test_radii")
    answers, _ = read_answers(PROFILE_DIR / "d3d_profile_answers.dat")
    fig, axes = figure(2, 3, sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    for top, bottom, target in zip(axes[0], axes[1], TARGETS):
        top.plot(answers["r_over_a"], answers[target], "o", color=COLORS["cloud"], ms=10)
        top.errorbar(p["r_over_a"], p[f"{target}_cvae"], yerr=[p[f"{target}_cvae_err_lo"], p[f"{target}_cvae_err_hi"]], fmt="none",
                     ecolor=FLUX_COLORS[target], elinewidth=3, capsize=6, capthick=3)
        top.plot(p["r_over_a"], p[f"{target}_cvae"], "_", color=FLUX_COLORS[target], ms=18, mew=3)
        top.plot(p["r_over_a"], p[f"{target}_true"], "o", color=INK, ms=7)
        shown = np.concatenate([answers[target], p[f"{target}_true"], p[f"{target}_cvae"] - p[f"{target}_cvae_err_lo"],
                                p[f"{target}_cvae"] + p[f"{target}_cvae_err_hi"]])
        if target == "Gamma_e":
            top.set_yticks([-1, -0.5, 0, 0.5, 1], ["-1", "-0.5", "0", "0.5", "1"])
        else:
            arcsinh_axis(top, "y", TICKS[target], shown)
        top.set_ylabel(f"{LABELS[target]} (gB)")
        z = (np.arcsinh(p[f"{target}_true"]) - p[f"{target}_cvae_asinh"]) / p[f"{target}_cvae_half_asinh"]
        out = z.abs() > 1
        bottom.axhspan(-1, 1, color="#ebeae6", lw=0)
        bottom.plot(p["r_over_a"][~out], z[~out], "o", color=FLUX_COLORS[target], ms=10)
        bottom.plot(p["r_over_a"][out], z[out], "o", color=FLUX_COLORS[target], mfc="white", mew=2.5, ms=11)
        bottom.set_ylim(-2.6, 2.8)
        bottom.set_yticks([-2, -1, 0, 1, 2])
        bottom.set_xlabel("r/a")
        bottom.set_xticks([0.2, 0.4, 0.6, 0.8])
        bottom.text(0.98, 0.05, f"{(~out).sum()} of {len(p)} inside the bar", transform=bottom.transAxes, ha="right", va="bottom", fontsize=18, color=INK)
    axes[1, 0].set_ylabel("miss / half-width")
    q_i, row = answers["Q_i"], p.loc["r0375"]
    label(axes[0, 1], "TGLF, test radius", (0.375, row["Q_i_true"]), (0.22, 22))
    label(axes[0, 1], "CVAE, 90% bar", (0.385, row["Q_i_cvae"]), (0.47, 7.5))
    label(axes[0, 1], "TGLF, database radius", (0.20, q_i["r020"]), (0.25, q_i["r020"]))
    fig.align_ylabels(axes[:, 0])
    save(fig, "06_test_radii.png")


def coverage_curves():
    """Task 5: observed against nominal coverage, reading each calibrated 90% bar as 1.645 Gaussian sigmas (surrogate.coverage_curve)."""
    observed = {}
    for name in SETS:
        p = predictions(name)
        Y = np.arcsinh(p[[f"{t}_true" for t in TARGETS]].values)
        observed[name] = coverage_curve(Y, p[[f"{t}_cvae_asinh" for t in TARGETS]].values, p[[f"{t}_cvae_half_asinh" for t in TARGETS]].values, LEVELS)
    ticks, percents = [0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"]
    fig, axes = figure(1, 3, sharey=True)
    for j, (ax, target) in enumerate(zip(axes, TARGETS)):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5)
        ax.axvline(0.9, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        for name, (_, marker, ls) in SETS.items():
            ax.plot(LEVELS, observed[name][:, j], marker=marker, ls=ls, color=FLUX_COLORS[target], ms=11, lw=2.5,
                    mfc="white" if name == "team_a" else FLUX_COLORS[target], mew=2.5)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.03, 1.02)
        ax.set_xticks(ticks, percents)
        ax.set_xlabel(f"{LABELS[target]} nominal coverage")
    axes[0].set_yticks(ticks, percents)
    axes[0].set_ylabel("observed coverage")
    axes[0].text(0.86, 0.04, "only the 90% bar (dashed) is calibrated;\nother levels rescale it as a Gaussian", transform=axes[0].transAxes,
                 ha="right", va="bottom", fontsize=18, color=MUTED, linespacing=1.3)
    key(fig, [Line2D([], [], ls=ls, lw=2.5, marker=marker, ms=12, color=MUTED, mfc="white" if name == "team_a" else MUTED, mew=2.5)
              for name, (_, marker, ls) in SETS.items()] + [Line2D([], [], color=MUTED, lw=1.5)],
        [label_ for label_, _, _ in SETS.values()] + ["honest"], 4, loc="outside upper center")
    save(fig, "07_coverage_curve.png")


def coverage_per_radius():
    """Task 5: 90% coverage per radius on Team A, CVAE against the best baseline's constant bar (poly ridge per radius)."""
    p = predictions("team_a")
    n = int(p["r_over_a"].value_counts().median())
    band = binom.ppf([0.05, 0.95], n, 0.9) / n
    fig, axes = figure(1, 3, sharey=True)
    for ax, target in zip(axes, TARGETS):
        ax.axhspan(*band, color="#ebeae6", lw=0)
        ax.axhline(0.9, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        outside = {}
        for model, color, marker in [("poly_radius", COLORS["baseline"], "D"), ("cvae", FLUX_COLORS[target], "o")]:
            cov = inside(p, target, model).groupby(p["r_over_a"]).mean()
            outside[model] = ((cov < band[0]) | (cov > band[1])).sum()
            ax.plot(cov.index, cov.values, marker=marker, color=color, ms=10 if marker == "o" else 9)
        ax.set_ylim(0.35, 1.02)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["40%", "50%", "60%", "70%", "80%", "90%", "100%"])
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("r/a")
        ax.text(0.03, 0.015, LABELS[target], transform=ax.transAxes, fontsize=26, color=INK, va="bottom")
        ax.text(0.03, 0.11, f"outside the range at\nCVAE {outside['cvae']}, baseline {outside['poly_radius']} of {len(cov)} radii",
                transform=ax.transAxes, fontsize=18, color=INK, va="bottom", linespacing=1.3)
    axes[0].set_ylabel(f"90% coverage, Team A ({n} per radius)")
    key(fig, [flux_dots(), Line2D([], [], marker="D", ms=9, color=COLORS["baseline"]), plt.Rectangle((0, 0), 1, 1, color="#ebeae6")],
        ["CVAE ensemble", "best baseline (poly ridge per radius), constant bar", "honest 5 to 95% range"], 3, loc="outside upper center")
    save(fig, "08_coverage_per_radius.png")


def error_per_radius():
    """Task 5: CVAE RMSE (top) and median error (bottom) per radius and output, on validation and Team A."""
    fig, axes = figure(2, 2, sharex=True, sharey="row", gridspec_kw={"height_ratios": [2.2, 1]})
    for top, bottom, (name, title) in zip(axes[0], axes[1], [("validation", "validation"), ("team_a", "Team A")]):
        p = predictions(name)
        for target in TARGETS:
            error = (np.arcsinh(p[f"{target}_true"]) - p[f"{target}_cvae_asinh"]).abs()
            rmse = (error ** 2).groupby(p["r_over_a"]).mean() ** 0.5
            median = error.groupby(p["r_over_a"]).median()
            top.plot(rmse.index, rmse.values, "o-", color=FLUX_COLORS[target], ms=9)
            top.text(rmse.index[-1] + 0.015, rmse.values[-1], LABELS[target], fontsize=22, va="center", color=INK)
            bottom.plot(median.index, median.values, "o-", color=FLUX_COLORS[target], ms=7, lw=2)
        top.text(0.03, 0.95, f"{title} ({len(p):,} cases)", transform=top.transAxes, fontsize=22, va="top", color=INK)
        bottom.set_xlim(0.18, 0.86)
        bottom.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        bottom.set_xlabel("r/a")
    p = predictions("validation")
    squared = (np.arcsinh(p["Q_i_true"]) - p["Q_i_cvae_asinh"]) ** 2
    spike = squared[p["r_over_a"] == 0.65]
    label(axes[0, 0], f"one case: {spike.max() / spike.sum():.0%} of this\npoint's squared error", (0.65, spike.mean() ** 0.5), (0.36, 0.27))
    axes[0, 0].set_ylim(0, None)
    axes[1, 0].set_ylim(0, 0.05)
    axes[1, 0].set_yticks([0, 0.02, 0.04])
    axes[0, 0].set_ylabel("RMSE per radius (arcsinh)")
    axes[1, 0].set_ylabel("median |error|")
    fig.align_ylabels(axes[:, 0])
    save(fig, "09_error_per_radius.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for stale in OUT.glob("*.png"):
        stale.unlink()
    for make in [profile_check, database_inputs, nbasis, accuracy, parity, test_radii, coverage_curves, coverage_per_radius,
                 error_per_radius]:
        make()
