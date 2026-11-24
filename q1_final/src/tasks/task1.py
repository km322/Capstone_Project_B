"""Task 1: the SAT3 database as one table (TGLF-SAT2 side of the 43 cases), with checks and a summary.

Outputs (results/task1/): sat3_table.csv, varied_inputs.csv, flux_summary.csv, sat3_fluxes.pdf.
"""

import numpy as np
import pandas as pd

from ..data.load import load_sat3
from ..features.features import TARGETS
from ..viz import plots
from .common import save_table

INPUTS = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "XNUE", "Q_LOC", "SHEAR", "KAPPA_LOC", "DRMAJDX_LOC", "RMIN_LOC", "MASS_i"]
ISOTOPES = {"H": "#2a78d6", "D": "#eb6834", "T": "#1baf7a"}


def run(cfg):
    out = cfg.out("task1")
    sat3 = load_sat3(cfg)
    save_table(sat3, out, "sat3_table")
    checks = {
        "cases": len(sat3),
        "species 1 is the electron": bool((sat3["ZS_e"] < 0).all()),
        "missing values": int(sat3[INPUTS + TARGETS].isna().sum().sum()),
        "negative Q_i / Q_e / Gamma_e": "/".join(str(int((sat3[t] < 0).sum())) for t in ["Q_i", "Q_e", "Gamma_e"]),
        "ion particle flux equals electron (ambipolar)": bool(np.allclose(sat3["Gamma_i"], sat3["Gamma_e"], rtol=1e-3, atol=1e-6)),
        "max |Pi| / max |Q| (no rotation)": float(sat3[["Pi_e", "Pi_i"]].abs().max().max() / sat3[["Q_e", "Q_i"]].abs().max().max()),
    }
    print("  " + "; ".join(f"{k}: {v}" for k, v in checks.items()))
    save_table(pd.Series(checks, name="value").to_frame(), out, "checks")
    varied = pd.DataFrame({"values": [", ".join(f"{v:g}" for v in sorted(sat3[c].unique())) for c in INPUTS],
                           "distinct": [sat3[c].nunique() for c in INPUTS]}, index=pd.Index(INPUTS, name="input"))
    save_table(varied, out, "varied_inputs")
    summary = sat3.groupby("isotope")[TARGETS].describe().T
    save_table(summary, out, "flux_summary")

    fig, axes = plots.plt.subplots(1, 3, figsize=(7.5, 2.5))
    for ax, t in zip(axes, TARGETS):
        for iso, color in ISOTOPES.items():
            part = sat3[sat3["isotope"] == iso]
            ax.scatter(part["RLTS_i"], part[t], s=18, color=color, label=iso, edgecolors="white", linewidths=0.6)
        ax.set_yscale("asinh")
        ax.set_xlabel("$a/L_{T_i}$")
        ax.set_title(plots.FLUX_LABELS[t] + " (gB)")
    axes[0].legend(title="main ion")
    fig.suptitle("SAT3 database, TGLF-SAT2 fluxes against the ion temperature gradient", fontsize=9)
    plots.save(fig, out / "sat3_fluxes.pdf")
