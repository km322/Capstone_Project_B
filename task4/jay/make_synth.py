"""FAKE data shaped like the Task 4 database and the d3d_profile_* folders.
Only for testing the notebook runs. The 'TGLF' here is a made-up formula."""
import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1]
rng = np.random.default_rng(1)
R13 = np.linspace(0.2, 0.8, 13)
R12 = 0.5 * (R13[1:] + R13[:-1])


def base(r, shot=1):
    if shot == 1:
        q = 1.2 + 3.0 * r ** 2
        return dict(RMIN_LOC=r, RLTS_1=2 + 4 * r, RLTS_2=1.8 + 4.5 * r, RLNS_1=0.5 + 2 * r,
                    TAUS_2=1.1 - 0.4 * r, XNUE=0.05 * np.exp(4 * r), Q_LOC=q,
                    Q_PRIME_LOC=6.0 * r * (q / r) ** 2 * r / q / 1.0, KAPPA_LOC=1.3 + 0.2 * r)
    q = 1.0 + 4.2 * r ** 2.2          # second discharge: different q profile, steeper gradients
    return dict(RMIN_LOC=r, RLTS_1=2.6 + 5.5 * r, RLTS_2=2.0 + 5.8 * r, RLNS_1=0.3 + 2.8 * r,
                TAUS_2=0.9 - 0.3 * r, XNUE=0.03 * np.exp(5 * r), Q_LOC=q,
                Q_PRIME_LOC=9.2 * r * (q / r) ** 2 * r / q, KAPPA_LOC=1.3 + 0.2 * r)


def tglf(d):
    r, q = d["RMIN_LOC"], d["Q_LOC"]
    s = d["Q_PRIME_LOC"] * (r / q) ** 2
    crit_i = (1.0 + 0.6 * d["TAUS_2"]) * (1 + 0.3 * s) / (0.6 + 0.25 * q)
    gi = np.maximum(d["RLTS_2"] - crit_i, 0.02)
    ge = np.maximum(d["RLTS_1"] + 0.4 * d["RLNS_1"] - 1.5 * (1 + 0.2 * s), 0.05)
    nu = np.log10(d["XNUE"])
    Qi = 0.8 * q ** 1.5 * gi ** 1.5 * (1 - 0.15 * nu)
    Qe = 0.5 * q * ge ** 1.3 * (1 + 0.3 * gi) * np.exp(-0.2 * nu)
    G = 0.15 * (d["RLNS_1"] - 1.2 - 0.3 * nu) * np.sqrt(Qi + Qe)
    noise = lambda: rng.normal(0, 0.03)
    return Qi * np.exp(noise()), Qe * np.exp(noise()), G + 0.02 * rng.normal()


def vary(b, n):
    rows = []
    for _ in range(n):
        d = dict(b)
        for k in ["RLTS_1", "RLTS_2", "RLNS_1"]:
            d[k] = b[k] * rng.uniform(0.6, 1.4)
        d["TAUS_2"] = b["TAUS_2"] * rng.uniform(0.75, 1.25)
        d["XNUE"] = b["XNUE"] * 10 ** rng.uniform(-0.5, 0.5)
        rows.append(d)
    return rows


def table(radii, n, shot=1, vary_q=False):
    rows = []
    for r in radii:
        for d in vary(base(r, shot), n):
            if vary_q:
                d["Q_LOC"] *= rng.uniform(0.7, 1.4)
                d["Q_PRIME_LOC"] *= rng.uniform(0.6, 1.6)
            d["Q_i"], d["Q_e"], d["Gamma_e"] = tglf(d)
            rows.append(d)
    df = pd.DataFrame(rows)
    df.insert(0, "case", [f"c{i:05d}" for i in range(len(df))])
    return df


def write_dir(d, radii, shot):
    os.makedirs(d, exist_ok=True)
    ans = []
    for i, r in enumerate(radii):
        b = base(r, shot)
        sub = os.path.join(d, f"r{i:02d}")
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, "input.tglf"), "w") as fh:
            fh.write("# fake input.tglf\nNS=3\n")
            for k, v in b.items():
                fh.write(f"{k}={v:.6g}\n")
        qi, qe, g = tglf(b)
        ans.append((r, qe, qi, g))
    with open(os.path.join(d, os.path.basename(d) + "_answers.dat"), "w") as fh:
        fh.write("# r/a  Q_e  Q_i  Gamma_e\n")
        for a in ans:
            fh.write("  ".join(f"{x:.6g}" for x in a) + "\n")


os.makedirs(out, exist_ok=True)
db = table(R13, 150)
db.loc[db.sample(15, random_state=0).index, "Q_e"] = -0.1      # a few bad runs
db.to_csv(os.path.join(out, "team_database.csv"), index=False)
table(R12, 25).to_csv(os.path.join(out, "d3d_profile_test_varied.csv"), index=False)
write_dir(os.path.join(out, "d3d_profile_test"), R12, 1)
write_dir(os.path.join(out, "d3d_profile_second"), R13, 2)

# Part C stand-ins: wider factor ranges, and wider + varied q/shear
def wide(radii, n, vary_q):
    rows = []
    for r in radii:
        b = base(r, 1)
        for _ in range(n):
            d = dict(b)
            for k in ["RLTS_1", "RLTS_2", "RLNS_1"]:
                d[k] = b[k] * rng.uniform(0.5, 2.0)
            d["TAUS_2"] = b["TAUS_2"] * rng.uniform(0.6, 1.3)
            d["XNUE"] = b["XNUE"] * 10 ** rng.uniform(-1, 0.6)
            if vary_q:
                d["Q_LOC"] *= rng.uniform(0.6, 1.6)
                d["Q_PRIME_LOC"] *= rng.uniform(0.5, 2.0)
            d["Q_i"], d["Q_e"], d["Gamma_e"] = tglf(d)
            rows.append(d)
    return pd.DataFrame(rows)

wide(R13, 150, False).to_csv(os.path.join(out, "db_wide.csv"), index=False)
wide(R13, 150, True).to_csv(os.path.join(out, "db_wide_qs.csv"), index=False)
print("wrote fake data to", out)
