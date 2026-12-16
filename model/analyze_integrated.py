# Author: Ketney Otto
"""Frequency with which the integrated scenarios S10 and S11 fail to improve water use, organic load and excess load
together, reported separately for trajectories in which the baseline has no excess load above the fixed threshold
(threshold family C, kappa = 2: nothing to reduce, so the third criterion cannot be met) and for trajectories with
excess load. Main experiment (reference model M0) and structural experiment (M0-M4; K = 200, R = 10).
The criterion is the one of the decision-robustness analysis: relative reduction of SFWC, SCL and EOL_C by more than 1 %.

Output: results/Statistical/integrated_failure_modes.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Statistical"
TOL = 0.01
COLS = ["config", "k", "r", "scenario", "SFWC", "SCL", "C_EOL_k2.0"]


def rows_for(df, label):
    out = []
    for c in ["B1", "B2", "B3"]:
        g = df[df.config == c]
        b = g[g.scenario == "S0"].set_index(["k", "r"])
        has_excess = b["C_EOL_k2.0"] > 1e-12
        for s in ("S10", "S11"):
            x = g[g.scenario == s].set_index(["k", "r"]).loc[b.index]
            w = (x["SFWC"] / b["SFWC"] - 1.0) < -TOL
            l = (x["SCL"] / b["SCL"] - 1.0) < -TOL
            e = ((x["C_EOL_k2.0"] / b["C_EOL_k2.0"].where(has_excess)) - 1.0) < -TOL        # False where there is no baseline excess
            allthree = w & l & e
            n = len(b); n_ex = int(has_excess.sum())
            out.append(dict(experiment=label, config=c, scenario=s, n_trajectories=n,
                            share_without_baseline_excess=1.0 - n_ex / n,
                            P_all_three=float(allthree.mean()),
                            P_not_all_three=float(1.0 - allthree.mean()),
                            P_water_and_load_improved=float((w & l).mean()),
                            n_with_excess=n_ex,
                            P_all_three_given_excess=float(allthree[has_excess].mean()) if n_ex else np.nan,
                            P_fail_water_given_excess=float((~w[has_excess]).mean()) if n_ex else np.nan,
                            P_fail_load_given_excess=float((~l[has_excess]).mean()) if n_ex else np.nan,
                            P_fail_excess_given_excess=float((~e[has_excess]).mean()) if n_ex else np.nan,
                            n_without_excess=n - n_ex,
                            P_water_and_load_given_no_excess=float((w & l)[~has_excess].mean()) if n - n_ex else np.nan))
    return out


def main():
    rows = []
    df = pd.concat([pd.read_parquet(RAW / f"mc_main_{c}.parquet", columns=COLS) for c in ["B1", "B2", "B3"]], ignore_index=True)
    rows += rows_for(df, "main (M0)")
    for m in ["M0", "M1", "M2", "M3", "M4"]:
        df = pd.concat([pd.read_parquet(RAW / f"mc_struct_{m}_{c}.parquet", columns=COLS) for c in ["B1", "B2", "B3"]], ignore_index=True)
        rows += rows_for(df, f"structural {m}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "integrated_failure_modes.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["P_not_all_three", "P_water_and_load_improved"]).round(4).to_string())


if __name__ == "__main__":
    main()
