"""Small helpers shared by the task scripts: saving tables (CSV + LaTeX for the report) and timing."""

import time
from contextlib import contextmanager

import numpy as np


def save_table(df, out_dir, name, latex=False, float_format="%.3f", index=True):
    """Write df to <out_dir>/<name>.csv and, when latex, a booktabs table body to <out_dir>/<name>.tex."""
    df.to_csv(out_dir / f"{name}.csv", index=index)
    if latex:
        text = df.to_latex(float_format=float_format.__mod__, index=index, na_rep="--", escape=True)
        (out_dir / f"{name}.tex").write_text(text)
    return df


def slashed(values, fmt=".3f"):
    """Values as 'a / b / c' for printed summaries."""
    return " / ".join(f"{v:{fmt}}" for v in np.asarray(values).ravel())


@contextmanager
def timer(label):
    start = time.perf_counter()
    yield
    print(f"  {label}: {time.perf_counter() - start:.1f} s", flush=True)


def train_options(cfg):
    return dict(cfg.params["train"])
