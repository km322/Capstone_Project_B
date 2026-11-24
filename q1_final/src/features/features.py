"""Model inputs, arcsinh targets and the train / calibration / validation splits."""

import numpy as np
from sklearn.model_selection import train_test_split

TARGETS = ["Q_e", "Q_i", "Gamma_e"]
# Tasks 2-3: the 11 inputs of the 5,000-run scan.
SCAN_FEATURES = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "log10_XNUE", "Q_LOC", "SHEAR", "KAPPA_LOC", "DRMAJDX_LOC", "RMIN_LOC",
                 "MASS_i"]
# Tasks 5-7: the five varied DIII-D inputs plus radius.
D3D_INPUTS = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "XNUE", "RMIN_LOC"]
D3D_FEATURES = ["RLTS_e", "RLTS_i", "RLNS_i", "TAUS_i", "log10_XNUE", "RMIN_LOC"]
FACTORS = ["f_Te", "f_Ti", "f_n", "f_tau", "f_nu"]
# Task 7: the shape and plasma inputs that differ between discharges.
SHAPE = ["Q_LOC", "SHEAR", "RMAJ_LOC", "KAPPA_LOC", "S_KAPPA_LOC", "DELTA_LOC", "S_DELTA_LOC", "DRMAJDX_LOC", "log10_BETAE", "ZEFF",
         "VEXB_SHEAR", "MASS_i"]


def make_features(t, features):
    """The columns named in features, with XNUE and BETAE also available as log10."""
    X = t.copy()
    X["log10_XNUE"] = np.log10(X["XNUE"])
    if "BETAE" in X:
        X["log10_BETAE"] = np.log10(X["BETAE"])
    return X[list(features)]


def make_targets(t, targets=TARGETS):
    """arcsinh of the fluxes: linear near zero, logarithmic for large values, defined for negative fluxes."""
    return np.arcsinh(t[list(targets)].to_numpy(dtype=float))


def drop_negative_q(t):
    """Remove runs with a negative heat flux (the Task 5 brief's bad cases); return the rest and how many were removed."""
    bad = (t["Q_e"] < 0) | (t["Q_i"] < 0)
    return t[~bad].copy(), int(bad.sum())


def split_scan(index, seed=0):
    """Tasks 2-3: 70% train / 15% validation (stopping, tuning, calibration) / 15% test."""
    train, rest = train_test_split(index, test_size=0.30, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed)
    return train, val, test


def split_d3d(t, seed=0):
    """Tasks 5-7: 70% train / 10% calibration (stopping, calibration) / 20% validation, stratified by radius when every run
    has a named radius."""
    by_radius = "radius" in t and t["radius"].notna().all()
    train, rest = train_test_split(t.index, test_size=0.30, stratify=t["radius"] if by_radius else None, random_state=seed)
    cal, val = train_test_split(rest, test_size=2 / 3, stratify=t.loc[rest, "radius"] if by_radius else None, random_state=seed)
    return train, cal, val


def inside_box(X, low, high):
    """True for rows whose every feature lies within [low, high]."""
    return ((X >= low) & (X <= high)).all(axis=1)
