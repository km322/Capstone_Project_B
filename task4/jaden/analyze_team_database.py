#!/usr/bin/env python3
"""Combine the Task 4 team tables and make the PDF-requested comparisons."""
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MY_DB = HERE / "d3d_mydb_20261110"
JADEN_DBS = [MY_DB, HERE / "d3d_mydb_20261111"]
KETAN_TABLE = HERE.parent / "ketan" / "d3d_db_table.csv"
SCAN_TABLE = REPO / "task2" / "jaden" / "scan_db_tglf_table.csv"
PROFILE_ANSWERS = (
    REPO / "data" / "datasets" / "Task4_DIIID_Database" / "task4_d3d"
    / "d3d_profile" / "d3d_profile_answers.dat"
)

TEAM_COLUMNS = [
    "case", "member", "source_db", "NS", "XNUE", "RMIN_LOC", "KAPPA_LOC", "Q_LOC",
    "Q_PRIME_LOC", "DRMAJDX_LOC", "RMAJ_LOC", "S_KAPPA_LOC", "DELTA_LOC",
    "S_DELTA_LOC", "NBASIS_MAX", "NBASIS_MIN", "MASS_e", "ZS_e", "TAUS_e",
    "AS_e", "RLTS_e", "RLNS_e", "Gamma_e", "Q_e", "MASS_i", "ZS_i",
    "TAUS_i", "AS_i", "RLTS_i", "RLNS_i", "Gamma_i", "Q_i", "SHEAR",
    "radius", "r_over_a", "f_Te", "f_Ti", "f_n", "f_tau", "f_nu",
]
FEATURES = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "XNUE", "RMIN_LOC"]
FLUXES = {"Q_i": "#2a78d6", "Q_e": "#eb6834", "Gamma_e": "#1baf7a"}


def normalize_jaden(table, source_db):
    result = pd.DataFrame(index=table.index)
    result["case"] = source_db + "_" + table["case"].astype(str)
    result["member"] = "jaden"
    result["source_db"] = source_db
    direct = [
        "NS", "XNUE", "RMIN_LOC", "KAPPA_LOC", "Q_LOC", "Q_PRIME_LOC",
        "DRMAJDX_LOC", "RMAJ_LOC", "S_KAPPA_LOC", "DELTA_LOC",
        "S_DELTA_LOC", "NBASIS_MAX", "NBASIS_MIN",
    ]
    for column in direct:
        result[column] = table[column]
    for old_species, new_species in [(1, "e"), (2, "i")]:
        for old, new in [("MASS", "MASS"), ("ZS", "ZS"), ("TAUS", "TAUS"),
                         ("AS", "AS"), ("RLTS", "RLTS"), ("RLNS", "RLNS")]:
            result[f"{new}_{new_species}"] = table[f"{old}_{old_species}"]
        result[f"Gamma_{new_species}"] = table[f"Gamma_{new_species}"]
        result[f"Q_{new_species}"] = table[f"Q_{new_species}"]
    result["SHEAR"] = result["Q_PRIME_LOC"] * (result["RMIN_LOC"] / result["Q_LOC"]) ** 2
    for column in ["radius", "r_over_a", "f_Te", "f_Ti", "f_n", "f_tau", "f_nu"]:
        result[column] = table[column]
    return result[TEAM_COLUMNS]


def make_flux_plot():
    rows = []
    for line in PROFILE_ANSWERS.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            fields = line.split()
            if len(fields) == 5:
                rows.append(fields)
    profile = pd.DataFrame(rows, columns=["radius", "r_over_a", "Q_e", "Q_i", "Gamma_e"])
    for column in ["r_over_a", "Q_e", "Q_i", "Gamma_e"]:
        profile[column] = profile[column].astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, flux in zip(axes, ["Q_i", "Q_e", "Gamma_e"]):
        ax.plot(profile["r_over_a"], profile[flux], "o-", color=FLUXES[flux], lw=2)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xlabel="r/a", ylabel=f"{flux} (gyro-Bohm units)", title=flux)
        ax.grid(alpha=0.3)
    fig.suptitle("DIII-D #128913 baseline flux profile")
    fig.tight_layout()
    fig.savefig(MY_DB / "d3d_flux_profile.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ketan = pd.read_csv(KETAN_TABLE)
    ketan["source_db"] = "ketan"
    ketan = ketan[TEAM_COLUMNS]
    jaden_tables = [
        normalize_jaden(pd.read_csv(database / "d3d_db_table.csv"), database.name)
        for database in JADEN_DBS
    ]

    # Keep a copy of Ketan's original individual table beside the combined table.
    shutil.copy2(KETAN_TABLE, MY_DB / "ketan_d3d_db_table.csv")
    team = pd.concat([ketan, *jaden_tables], ignore_index=True)
    duplicate_key = ["RMIN_LOC", "RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "XNUE"]
    duplicated = team.duplicated(duplicate_key, keep=False)
    duplicates = team.loc[duplicated].sort_values(duplicate_key)
    duplicates.to_csv(MY_DB / "duplicate_cases.csv", index=False)
    team.to_csv(MY_DB / "team_d3d_db_table.csv", index=False)

    scan = pd.read_csv(SCAN_TABLE)
    out_of_range = pd.DataFrame(index=team.index)
    stats = []
    for feature in FEATURES:
        low, high = scan[feature].min(), scan[feature].max()
        out_of_range[feature] = (team[feature] < low) | (team[feature] > high)
        stats.append({
            "feature": feature,
            "scan_db_min": low,
            "scan_db_max": high,
            "team_min": team[feature].min(),
            "team_max": team[feature].max(),
            "share_outside_scan_db_range": out_of_range[feature].mean(),
        })
    stats.append({
        "feature": "all_features",
        "scan_db_min": np.nan,
        "scan_db_max": np.nan,
        "team_min": np.nan,
        "team_max": np.nan,
        "share_outside_scan_db_range": (~out_of_range.any(axis=1)).mean(),
    })
    pd.DataFrame(stats).to_csv(MY_DB / "scan_db_range_summary.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feature in zip(axes.flat, FEATURES):
        both = np.concatenate([scan[feature].to_numpy(), team[feature].to_numpy()])
        if feature == "XNUE":
            positive = both[both > 0]
            bins = np.geomspace(positive.min(), positive.max(), 36)
            ax.set_xscale("log")
        else:
            bins = np.linspace(both.min(), both.max(), 36)
        ax.hist(scan[feature], bins=bins, density=True, color="#b8b7b2", label="scan_db")
        ax.hist(team[feature], bins=bins, density=True, color="#2a78d6", alpha=0.65,
                label="Team DIII-D")
        ax.set_xlabel(feature)
        ax.set_yticks([])
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Team DIII-D inputs compared with scan_db")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(MY_DB / "input_histograms_vs_scan_db.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    make_flux_plot()
    jaden_count = sum(len(table) for table in jaden_tables)
    print(f"Combined {len(ketan)} Ketan + {jaden_count} Jaden rows = {len(team)} team rows")
    print(f"Duplicate cases across team tables: {int(duplicated.sum())} rows involved")
    print(f"All-input share inside scan_db min/max ranges: {(~out_of_range.any(axis=1)).mean():.1%}")
    print(f"Outputs saved under {MY_DB}")


if __name__ == "__main__":
    main()
