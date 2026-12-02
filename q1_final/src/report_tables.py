"""Write the report's Task 5-7 tables (report/table/*.tex) from results/<task>/*.csv, so their numbers come from the
build, except the Bootstrapped MLPs row of task5_comparison.tex, which is read from ../task7/jay/results/ladder.csv
(Jay's Task 7 notebook). Called by `python run.py report`; a table whose results are missing keeps its committed copy."""

from pathlib import Path

import pandas as pd

FLUX = {"Q_i": "$Q_i$", "Q_e": "$Q_e$", "Gamma_e": r"$\Gamma_e$"}
ORDER = ["Q_i", "Q_e", "Gamma_e"]
MODELS = {"CVAE ensemble": "CVAE ensemble (10)", "radial_moe": "Radial mixture of experts", "nystrom_gp": r"Nystr\"om Gaussian process",
          "quantile_boost": "Gradient-boosted quantiles", "radius_poly2_ridge": "Per-radius quadratic ridge", "poly2_ridge": "Quadratic ridge"}
SETS = {"validation": "Validation", "Team A": "Team A's runs", "varied test": "Varied runs at 12 new radii",
        "test radii": "Base profile, 12 new radii", "profile radii": "Base profile, 13 training radii"}


def _header(groups):
    """Two-row header: a group label over the three fluxes, for each group."""
    top = " & ".join(rf"\multicolumn{{3}}{{c}}{{{g}}}" for g in groups)
    rules = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(groups)))
    sub = " & ".join(" & ".join(FLUX[t] for t in ORDER) for _ in groups)
    return top, rules, sub


def _wrap(first_col, groups, body):
    top, rules, sub = _header(groups)
    cols = "l" + "r" * 3 * len(groups)
    return "\n".join([r"\footnotesize", rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}", r"\toprule",
                      rf" & {top} \\", rules, rf"{first_col} & {sub} \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular*}", ""])


def task5_comparison(results):
    m = pd.read_csv(results / "task5" / "metrics.csv")
    v = m[m["set"] == "validation"].set_index(["model", "output"])
    body = []
    for model, label in MODELS.items():
        rmse = [f"{v.loc[(model, t), 'RMSE (arcsinh)']:.3f}" for t in ORDER]
        cov = [f"{100 * v.loc[(model, t), '90% coverage']:.1f}" for t in ORDER]
        cells = [label] + rmse + cov
        if model == "CVAE ensemble":
            cells = [rf"\textbf{{{c}}}" for c in cells]
        body.append(" & ".join(cells) + r" \\")
        if model == "CVAE ensemble":
            body.append(" & ".join(jay_mlp_cells()) + r" \\")
    return _wrap("Model", ["RMSE (arcsinh)", r"90\% coverage (\%)"], body)


def jay_mlp_cells():
    """Jay's bootstrapped MLPs on the same one-discharge split; scored in task7/jay, outside this build."""
    path = Path(__file__).resolve().parents[2] / "task7" / "jay" / "results" / "ladder.csv"
    lad = pd.read_csv(path).set_index(["model", "set"])
    if ("Part A", "128913 validation") not in lad.index:
        raise FileNotFoundError(2, "no Part A / 128913 validation row", str(path))
    r = lad.loc[("Part A", "128913 validation")]
    return ["Bootstrapped MLPs (8)"] + [f"{r[f'RMSE {t}']:.3f}" for t in ORDER] + [f"{100 * r[f'cover {t}']:.1f}" for t in ORDER]


def task5_by_set(results):
    m = pd.read_csv(results / "task5" / "metrics.csv")
    c = m[m["model"] == "CVAE ensemble"].set_index(["set", "output"])
    n = pd.read_csv(results / "task5" / "set_sizes.csv", index_col="set")["cases"]
    body = [" & ".join([f"{label} ({n[s]:,})"] + [f"{c.loc[(s, t), 'RMSE (arcsinh)']:.3f}" for t in ORDER]
                       + [f"{100 * c.loc[(s, t), '90% coverage']:.0f}" for t in ORDER]) + r" \\" for s, label in SETS.items()]
    return _wrap("Evaluation set", ["RMSE (arcsinh)", r"90\% coverage (\%)"], body)


def task6_fits(results):
    f = pd.read_csv(results / "task6" / "fits.csv", index_col=0)
    s = pd.read_csv(results / "task6" / "tglf_spread.csv", index_col=0)
    rows = [("Validation RMSE, all 13,886 runs", lambda t: f"{f.loc[t, 'RMSE at full size']:.3f}"),
            ("Power-law exponent $b$", lambda t: f"{f.loc[t, 'b']:.2f}"),
            ("Floor $c$ of $c + aN^{-b}$", lambda t: f"{f.loc[t, 'floor c']:.3f}"),
            ("Runs to halve the RMSE (power law)", lambda t: f"{f.loc[t, 'cases to halve (power law)'] / 1e3:.0f}k"),
            (r"TGLF, NBASIS 16 vs 12: RMSE", lambda t: f"{s.loc[t, 'TGLF NBASIS 16 vs 12, RMSE (arcsinh)']:.3f}"),
            (r"TGLF, NBASIS 16 vs 12: median change (\%)", lambda t: f"{s.loc[t, 'TGLF median relative change (%)']:.1f}")]
    body = [" & ".join([label] + [fmt(t) for t in ORDER]) + r" \\" for label, fmt in rows]
    return "\n".join([r"\footnotesize", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule",
                      " & ".join(["Quantity (arcsinh scale)"] + [FLUX[t] for t in ORDER]) + r" \\", r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular*}", ""])


def task7_ladder(results):
    lad = pd.read_csv(results / "task7" / "ladder.csv").set_index(["model", "set"])
    labels = {"task5": "Task 5 model (6 inputs)", "wider": "+ wider factor ranges", "wider + q, s": r"+ $q$, $\hat s$ varied and as inputs",
              "+ shape": "+ general set, shape inputs (18)"}
    body = []
    for model, label in labels.items():
        if (model, "second, 13 radii") not in lad.index:
            continue
        a, b = lad.loc[(model, "second, 13 radii")], lad.loc[(model, "second varied")]
        body.append(" & ".join([label] + [f"{a[f'RMSE {t}']:.2f}" for t in ORDER] + [f"{100 * b[f'coverage {t}']:.0f}" for t in ORDER]) + r" \\")
    return _wrap("Model", ["RMSE, 13 radii of 193870", r"Coverage, 517 varied runs (\%)"], body)


TABLES = {"task5_comparison.tex": task5_comparison, "task5_by_set.tex": task5_by_set, "task6_fits.tex": task6_fits,
          "task7_ladder.tex": task7_ladder}


def write_all(results, table_dir):
    for name, make in TABLES.items():
        try:
            (table_dir / name).write_text(make(results))
            print(f"  table/{name}")
        except FileNotFoundError as error:
            print(f"  table/{name}: kept committed copy ({error.filename} missing)")
