"""Task 4: our TGLF database for DIII-D discharge 128913, summarized and checked.

The 20,000 runs (Ketan 13,000, Jaden 7,000) multiply five profile quantities at each of 13 radii by random factors
(f_Te, f_Ti, f_n in 0.6-1.4, f_tau in 0.75-1.25, f_nu in 0.5-2). Generating them needs TGLF (src/tglf/, README
'Regenerating the TGLF data'); this target only reads the tables.

Outputs (results/task4/): summary.csv, per_radius.csv, factor_ranges.csv, answers_check.csv, scan_box.csv,
coverage_of_inputs.pdf.
"""

import numpy as np
import pandas as pd

from ..data.load import load_database, load_radii, load_scan_db, load_team
from ..features.features import FACTORS, SCAN_FEATURES, TARGETS, make_features
from ..viz import plots
from .common import save_table


def run(cfg):
    out = cfg.out("task4")
    team = load_team(cfg)
    summary = pd.Series({
        "runs": len(team),
        **{f"runs by {m}": int((team["member"] == m).sum()) for m in sorted(team["member"].unique())},
        "radii": team["radius"].nunique(),
        "Q_e < 0 or Q_i < 0 (dropped in Task 5)": int(((team["Q_e"] < 0) | (team["Q_i"] < 0)).sum()),
        "Gamma_e < 0 (inward particle flux)": int((team["Gamma_e"] < 0).sum()),
        "NBASIS_MAX / NBASIS_MIN": "/".join(str(int(v)) for v in team[["NBASIS_MAX", "NBASIS_MIN"]].iloc[0]),
    }, name="value")
    save_table(summary.to_frame(), out, "summary")
    print("  " + "; ".join(f"{k}: {v}" for k, v in summary.items()))
    per_radius = team.groupby("r_over_a").agg(runs=("case", "size"), **{f"median {t}": (t, "median") for t in TARGETS})
    save_table(per_radius, out, "per_radius")
    save_table(team[FACTORS].describe().T[["min", "max", "mean"]], out, "factor_ranges")

    # Our TGLF build against the mentors' answers at the 13 profile radii.
    answers_path = cfg.processed / "d3d_profile_answers.csv"
    if answers_path.is_file():
        db = load_database(cfg)
        training, _, _ = load_radii(cfg, db)
        answers = pd.read_csv(answers_path, index_col="radius")
        rel = (training[TARGETS] / answers.loc[training.index, TARGETS] - 1).abs()
        save_table(rel.assign(r_over_a=training["r_over_a"]), out, "answers_check")
        print(f"  our TGLF vs the mentors' answers at {len(rel)} radii: largest relative difference {rel.values.max():.1e}")

    # How much of the DIII-D database lies inside the 5,000-run scan's input box (Task 2-3 training range)?
    scan = make_features(load_scan_db(cfg), SCAN_FEATURES)
    d3d = make_features(team, SCAN_FEATURES)
    low, high = scan.min(), scan.max()
    outside = pd.DataFrame({"share below": (d3d < low).mean(), "share above": (d3d > high).mean(), "scan min": low, "scan max": high,
                            "D3D min": d3d.min(), "D3D max": d3d.max()})
    inside = float(((d3d >= low) & (d3d <= high)).all(axis=1).mean())
    outside.loc["all inputs inside"] = [np.nan, np.nan, np.nan, np.nan, np.nan, inside]
    save_table(outside, out, "scan_box")
    print(f"  share of runs inside the scan box in every input: {inside:.1%}")

    fig, axes = plots.plt.subplots(1, 3, figsize=(7.5, 2.4), sharey=True)
    for ax, col in zip(axes, ["RLTS_e", "RLNS_i", "SHEAR"]):
        ax.scatter(team["r_over_a"], team[col], s=10, alpha=0.2, color="#2a78d6", linewidths=0)
        ax.axhspan(low[col], high[col], color=plots.REFERENCE, alpha=0.12, linewidth=0)
        ax.set_xlabel("r/a")
        ax.set_title(col)
    axes[0].set_ylabel("input value")
    fig.suptitle("Task 4: our DIII-D 128913 runs (blue) against the Task 2 training range (grey band)", fontsize=9)
    plots.save(fig, out / "coverage_of_inputs.pdf")
