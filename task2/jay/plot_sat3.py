"""SAT3 Task 1, Step 3: summary plots from sat3_tglf_table.csv.

Usage:  python plot_sat3.py            (run after load_sat3.py, in the same folder)
Writes: plots/*.png and prints the numbers you need for the write-up.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("plots")
OUT.mkdir(exist_ok=True)
ION_COLOR = {"H": "#2a78d6", "D": "#eb6834", "T": "#1baf7a"}
INK, GRID = "#333333", "#e8e8e8"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": "#bbbbbb",
                     "xtick.color": "#555555", "ytick.color": "#555555", "figure.dpi": 130})


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


df = pd.read_csv("sat3_tglf_table.csv")
if "parse_issues" in df:
    bad = df.parse_issues.notna()
    if bad.any():
        print(f"Skipping {bad.sum()} case(s) that failed to parse: {list(df.case[bad])}")
    df = df[~bad].copy()
df["ion"] = df.species_type_2
print(f"{len(df)} cases loaded\n")

# inputs that actually vary across the 43 cases
CAND = ["XNUE", "RMIN_LOC", "DRMAJDX_LOC", "KAPPA_LOC", "Q_LOC", "Q_PRIME_LOC",
        "MASS_2", "TAUS_1", "TAUS_2", "AS_1", "AS_2", "RLTS_1", "RLTS_2", "RLNS_1", "RLNS_2"]
varying = [c for c in CAND if c in df and df[c].nunique() > 1]
print("Varying inputs:", varying)
FLUX = ["Q_i", "Q_e", "Gamma_e"]

# ---- 1. histograms ----
cols = varying + FLUX
ncol = 4
nrow = int(np.ceil(len(cols) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.3 * nrow), squeeze=False)
for ax, c in zip(axes.flat, cols):
    x = df[c]
    if c in ("Q_i", "Q_e") and (x > 0).all():
        bins = np.logspace(np.log10(x.min()), np.log10(x.max()), 15)
        ax.set_xscale("log")
        ax.set_xlabel(f"{c} (gyro-Bohm, log axis)")
    else:
        bins = 15
        ax.set_xlabel(c)
    ax.hist(x, bins=bins, color=ION_COLOR["H"], edgecolor="white", linewidth=0.5)
    ax.set_ylabel("cases")
    style(ax)
for ax in axes.flat[len(cols):]:
    ax.axis("off")
fig.suptitle("SAT3 cases: varying inputs and TGLF fluxes")
fig.tight_layout()
fig.savefig(OUT / "1_histograms.png")
plt.close(fig)
for q in ("Q_i", "Q_e"):
    pos = df[q][df[q] > 0]
    print(f"{q}: {df[q].min():.3g} .. {df[q].max():.3g}"
          + (f"  = {np.log10(pos.max() / pos.min()):.1f} decades" if len(pos) > 1 else ""))

# ---- 2. correlation heatmap ----
cm = df[varying + FLUX].corr()
fig, ax = plt.subplots(figsize=(0.55 * len(cm) + 2, 0.5 * len(cm) + 1.5))
im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
ax.set_yticks(range(len(cm)), cm.columns)
for i in range(len(cm)):
    for j in range(len(cm)):
        v = cm.iat[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else INK)
fig.colorbar(im, ax=ax, label="Pearson correlation", shrink=0.8)
ax.set_title(f"Correlation: varying inputs and fluxes ({len(df)} cases)")
fig.tight_layout()
fig.savefig(OUT / "2_correlation.png")
plt.close(fig)
print("\nStrongest correlations with Q_i:")
print(cm["Q_i"].drop(FLUX).abs().sort_values(ascending=False).head(5)
      .map(lambda a: f"{a:.2f}").to_string())
pairs = [(a, b, cm.at[a, b]) for i, a in enumerate(varying) for b in varying[i + 1:]
         if abs(cm.at[a, b]) > 0.7]
print("Inputs correlated with each other (|r| > 0.7):",
      ", ".join(f"{a}~{b} ({r:+.2f})" for a, b, r in pairs) or "none")

# ---- 3. flux vs drive ----
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (q, g) in zip(axes, [("Q_i", "RLTS_2"), ("Q_e", "RLTS_1")]):
    for ion in ("H", "D", "T"):
        s = df[df.ion == ion]
        ax.scatter(s[g], s[q], s=36, color=ION_COLOR[ion], edgecolor="white",
                   linewidth=1, label=ion, zorder=2)
    if (df[q] > 0).all():
        ax.set_yscale("log")
    ax.set_xlabel(f"{g} (normalized temperature gradient)")
    ax.set_ylabel(f"{q} (gyro-Bohm)")
    ax.set_title(f"{q} vs. {g}")
    style(ax)
axes[0].legend(title="main ion", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "3_flux_vs_drive.png")
plt.close(fig)

# ---- 4. isotope effect ----
trip = df.groupby("letter").filter(lambda g: g.MASS_2.nunique() >= 2)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
rows = []
for L, g in trip.groupby("letter"):
    g = g.sort_values("MASS_2")
    ax.plot(g.MASS_2, g.Q_i, marker="o", ms=6, lw=2, color="#8a8a8a", zorder=2)
    ax.annotate(L, (g.MASS_2.iloc[-1], g.Q_i.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)
    if (g.Q_i > 0).all():
        slope = np.polyfit(np.log(g.MASS_2), np.log(g.Q_i), 1)[0]
        rows.append({"letter": L, "Q_i ~ mass^": round(slope, 3)})
if (trip.Q_i > 0).all():
    ax.set_yscale("log")
ax.set_xticks([0.5, 1.0, 1.5], ["H (0.5)", "D (1.0)", "T (1.5)"])
ax.set_xlim(0.4, 1.65)
ax.set_xlabel("main ion mass")
ax.set_ylabel("Q_i (gyro-Bohm)")
ax.set_title("Isotope effect in TGLF: one line per letter")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "4_isotope.png")
plt.close(fig)
if rows:
    iso = pd.DataFrame(rows)
    print("\nIsotope scaling, Q_i ~ mass^alpha (alpha > 0: heavier fuel -> MORE transport):")
    print(iso.to_string(index=False))

# ---- 5. electron vs ion heating ----
df["Qe_over_Qi"] = df.Q_e / df.Q_i
r = df.Qe_over_Qi[(df.Qe_over_Qi > 0) & np.isfinite(df.Qe_over_Qi)]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(r, bins=np.logspace(np.log10(r.min()), np.log10(r.max()), 15) if len(r) > 1 else 10,
        color=ION_COLOR["H"], edgecolor="white", linewidth=0.5)
ax.set_xscale("log")
ax.axvline(1, color=INK, lw=1, ls="--")
ax.text(1, ax.get_ylim()[1] * 0.95, "  Q_e = Q_i", va="top", color=INK, fontsize=8)
ax.set_xlabel("Q_e / Q_i (log axis)")
ax.set_ylabel("cases")
ax.set_title("Electron vs. ion heat flux")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "5_Qe_over_Qi.png")
plt.close(fig)
dom = df[df.Qe_over_Qi > 1].sort_values("Qe_over_Qi", ascending=False)
print(f"\nElectron-dominated cases (Q_e > Q_i): {len(dom)}")
if len(dom):
    print(dom[["case", "Q_e", "Q_i", "Qe_over_Qi"]].round(3).to_string(index=False))

print(f"\nPlots saved in {OUT}/")
