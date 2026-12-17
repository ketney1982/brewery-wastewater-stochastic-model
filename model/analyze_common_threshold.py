# Author: Ketney Otto
"""Structural comparison with a common absolute threshold.

In the structural experiment (analyze_structural.py) the fixed threshold of family C is the nominal design load of each
structure, so a difference between M0 and M4 mixes the change of the load with the change of the threshold. Here the same
absolute threshold (kg COD/h, kappa = 2 times the nominal design load of M0, and in a second reading of M4) is applied to
every structure, with the same parameter draws, structural draws and random streams (K = 200, R = 10).

Inputs (results/Raw_Simulation): mc_struct_<M>_<B>   threshold of the evaluated structure (own)
                                 mc_thrM0_<M>_<B>    threshold of M0 for M1-M4 (M0 itself is mc_struct_M0)
                                 mc_thrM4_<M>_<B>    threshold of M4 for M0-M3 (M4 itself is mc_struct_M4)
Output (results/Statistical): common_threshold_levels.csv, common_threshold_effects.csv, common_threshold_decisions.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
from sbrew import simulate  # noqa: E402
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "Raw_Simulation"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "Statistical"
STRUCT = ["M0", "M1", "M2", "M3", "M4"]
CONFIGS = ["B1", "B2", "B3"]
TOL = 0.01
# (label, tag template): own threshold, threshold of M0, threshold of M4
BASES = {"own": "struct_{m}", "M0": "thrM0_{m}", "M4": "thrM4_{m}"}


def tag_for(basis: str, m: str) -> str:
    if basis in ("M0", "M4") and m == basis:
        return f"struct_{m}"                      # the structure that defines the threshold: identical to its own
    return BASES[basis].format(m=m)


def read(tag: str, c: str) -> pd.DataFrame:
    for p, rd in ((RAW / f"mc_{tag}_{c}.parquet", pd.read_parquet), (RAW / f"mc_{tag}_{c}.csv.gz", pd.read_csv)):
        if p.exists():
            return rd(p)
    raise FileNotFoundError(f"mc_{tag}_{c}")


def main():
    lv, ef, dec = [], [], []
    for basis in BASES:
        for m in STRUCT:
            for c in CONFIGS:
                df = read(tag_for(basis, m), c)
                b0 = df[df.scenario == "S0"].set_index(["k", "r"])
                lv.append(dict(threshold_basis=basis, structure=m, config=c,
                               threshold_kgh_k2=2.0 * simulate.nominal_design(c, m if basis == "own" else basis)["L_kgh"],
                               TCEP_day_mean=float(b0["C_TCEP_day_k2.0"].mean()), TCEP_int_mean=float(b0["C_TCEP_int_k2.0"].mean()),
                               TRMI_mean=float(b0["C_TRMI_k2.0"].mean()), EOL_median=float(b0["C_EOL_k2.0"].median()),
                               share_no_excess=float((b0["C_EOL_k2.0"] <= 0).mean()), n=len(b0)))
                for s in ["S6", "S8", "S9", "S10", "S11"]:
                    cur = df[df.scenario == s].set_index(["k", "r"])
                    rel = (cur["C_EOL_k2.0"] / b0["C_EOL_k2.0"].where(b0["C_EOL_k2.0"] > 1e-12) - 1.0).dropna()
                    dd = (cur["C_TCEP_day_k2.0"] - b0["C_TCEP_day_k2.0"])
                    ef.append(dict(threshold_basis=basis, structure=m, config=c, scenario=s,
                                   EOL_change_median=float(rel.median()), EOL_change_P2_5=float(rel.quantile(0.025)),
                                   EOL_change_P97_5=float(rel.quantile(0.975)),
                                   TCEP_day_change_pp=float(100.0 * dd.mean())))
                for s in ["S10", "S11"]:
                    cur = df[df.scenario == s].set_index(["k", "r"])
                    has = b0["C_EOL_k2.0"] > 1e-12
                    r_ = {q: (cur[q] - b0[q]) / b0[q].where(b0[q].abs() > 1e-12) for q in ["SFWC", "SCL", "C_EOL_k2.0"]}
                    allimp = (r_["SFWC"] < -TOL) & (r_["SCL"] < -TOL) & (r_["C_EOL_k2.0"] < -TOL)
                    dec.append(dict(threshold_basis=basis, structure=m, config=c, scenario=s,
                                    P_all_three=float(allimp.mean()), P_all_three_given_excess=float(allimp[has].mean()) if has.any() else np.nan))
                med = df.groupby("scenario")[["SFWC", "SCL", "C_TCEP_day_k2.0", "C_EOL_k2.0"]].median()
                for q in med.columns:
                    dec.append(dict(threshold_basis=basis, structure=m, config=c, scenario="best", indicator=q,
                                    best_scenario=med[q].drop("S0").idxmin()))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lv).to_csv(OUT / "common_threshold_levels.csv", index=False)
    pd.DataFrame(ef).to_csv(OUT / "common_threshold_effects.csv", index=False)
    pd.DataFrame(dec).to_csv(OUT / "common_threshold_decisions.csv", index=False)
    t = pd.DataFrame(lv)
    print(t.pivot_table(index=["threshold_basis", "structure"], columns="config", values="TCEP_day_mean").round(3).to_string())


if __name__ == "__main__":
    main()
