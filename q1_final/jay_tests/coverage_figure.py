"""Redraw report Figure 2 (coverage.pdf) with Jay's GP beside Ketan's CVAE and Jaden's MLP ensembles.

Run gp_common_split.py --ood first; it writes gp_ood.csv. Ketan's numbers are the printed ones in
task3/ketan/task3_uncertainty.ipynb; Jaden's come from task3/jaden/outputs/.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RUNS = 30  # per out-of-range set
LABELS = {
    "test (inside)": "inside range (test set)", "ood_XNUE": r"collision rate $\nu_{ei}$", "ood_RLN": r"density gradient $a/L_n$",
    "ood_DRMAJDX_LOC": r"Shafranov shift $dR_0/dr$", "ood_Q_LOC": r"safety factor $q$", "ood_TAUS_2": r"temperature ratio $T_i/T_e$",
    "ood_RLTS_1": r"electron temperature gradient $a/L_{Te}$", "ood_KAPPA_LOC": r"elongation $\kappa$",
    "ood_RLTS_2": r"ion temperature gradient $a/L_{Ti}$", "ood_RMIN_LOC": r"minor radius $r/a$"}
SHORT = {"test (inside)": "test", "ood_XNUE": r"$\nu_{ei}$", "ood_RLN": r"$a/L_n$", "ood_DRMAJDX_LOC": r"$dR_0/dr$", "ood_Q_LOC": "$q$",
         "ood_TAUS_2": r"$T_i/T_e$", "ood_RLTS_1": r"$a/L_{Te}$", "ood_KAPPA_LOC": r"$\kappa$", "ood_RLTS_2": r"$a/L_{Ti}$", "ood_RMIN_LOC": "$r/a$"}
# set: (coverage, error vs test, bar vs test)
KETAN = {"test (inside)": (.87, 1.00, 1.00), "ood_KAPPA_LOC": (.86, 2.27, 2.05), "ood_TAUS_2": (.76, 2.10, 1.61), "ood_XNUE": (.66, 1.72, 1.15),
         "ood_DRMAJDX_LOC": (.70, 1.71, 1.92), "ood_Q_LOC": (.72, 1.40, 1.42), "ood_RLTS_1": (.79, 1.23, 1.44), "ood_RLN": (.68, 1.15, 1.28),
         "ood_RLTS_2": (.89, .95, 1.04), "ood_RMIN_LOC": (.92, .40, .72)}


def jaden_coverage():
    ood = pd.read_csv(REPO / "task3/jaden/outputs/ood_metrics.csv").groupby("dataset")["interval_coverage"].mean()
    test = pd.read_csv(REPO / "task3/jaden/outputs/test_uncertainty_metrics.csv")
    col = next(c for c in test.columns if "coverage" in c.lower())
    return {"test (inside)": test[col].mean(), **ood.to_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gp", default=str(ROOT / "jay_tests/gp_outputs/gp_ood.csv"))
    ap.add_argument("--out", default=str(ROOT / "report/figure/coverage.pdf"))
    args = ap.parse_args()
    gp = pd.read_csv(args.gp, index_col="set")
    short = gp[(gp.index != "test (inside)") & (gp["runs"] != RUNS)]
    if len(short) or len(gp) != len(LABELS):
        raise SystemExit(f"need all 9 out-of-range sets with {RUNS} runs each, as Ketan and Jaden used; got {gp['runs'].to_dict()}")
    cov = {"CVAE": {s: v[0] for s, v in KETAN.items()}, "MLP": jaden_coverage(), "GP": gp["coverage"].to_dict()}
    style = {"CVAE": ("#2a78d6", "o", "Ketan, 10-CVAE ensemble"), "MLP": ("#1baf7a", "o", "Jaden, 10-MLP ensemble"),
             "GP": ("#eb6834", "D", "Jay, Gaussian process")}

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.1), width_ratios=[1.65, 1], layout="constrained")
    sets = list(LABELS)
    y = {s: -i - (0.5 if i else 0) for i, s in enumerate(sets)}
    for s in sets:
        v = [100 * cov[m][s] for m in style]
        a.plot([min(v), max(v)], [y[s]] * 2, color="#e6e6e2", lw=4, zorder=1)
        for i, (m, val) in enumerate(zip(style, v)):
            a.text(106 + 10 * i, y[s], f"{val:.0f}%", ha="center", va="center", clip_on=False)
    for i, (m, (c, mark, label)) in enumerate(style.items()):
        a.scatter([100 * cov[m][s] for s in sets], [y[s] for s in sets], color=c, marker=mark, s=16, label=label, zorder=3)
        a.text(106 + 10 * i, 1, m, ha="center", clip_on=False)
    a.axvline(90, color="#444", ls="--", lw=1)
    a.set(yticks=list(y.values()), yticklabels=list(LABELS.values()), xlabel="coverage of 90% interval (%)")
    low = min(100 * min(c.values()) for c in cov.values())
    a.set_xlim(min(60, 10 * int(low // 10)), 100)
    a.set_title("(a)", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    pts = {"CVAE": {s: (v[2], v[1]) for s, v in KETAN.items()}, "GP": {s: tuple(gp.loc[s, ["bar vs test", "error vs test"]]) for s in sets}}
    for m, p in pts.items():
        b.scatter(*zip(*p.values()), color=style[m][0], marker=style[m][1], s=14)
        for s, xy in p.items():
            b.annotate(SHORT[s], xy, xytext=(3, 2), textcoords="offset points", fontsize=5.5, color=style[m][0])
    top = max(max(xy) for p in pts.values() for xy in p.values()) * 1.1
    b.plot([.3, top], [.3, top], color="#888", ls="--", lw=1)
    b.set(xlabel="bar width vs test set (×)", ylabel="RMSE vs test set (×)")
    b.set_title("(b)", loc="left")
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
