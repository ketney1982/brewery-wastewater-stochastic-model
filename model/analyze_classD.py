# Author: Ketney Otto
"""Dependence of the main conclusions on the engineering-assumption parameters (evidence class D).

For every class-D epistemic parameter the K epistemic draws of the main experiment are split into terciles of that
parameter (low, mid, high third of the prior range) and the paired effects and decision probabilities of the
scenarios are recomputed inside each tercile (all R realisations of the draws of the tercile). A conclusion that
survives in every tercile of every class-D parameter does not depend on where, within its prior range, any single
engineering assumption lies. The analysis uses only the trajectories already simulated (no new run) and does not
vary two parameters at the same time: interactions are covered by the full Latin hypercube, the structural
alternatives and the Morris screening.

Output: results/Statistical/classD_dependence.csv (long format: config, parameter, stratum, metric, value, n_draws)
        results/Statistical/classD_rank_stability.csv (agreement of the indicator-specific best scenario with the
        best scenario of the whole sample, by stratum)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
from sbrew import params  # noqa: E402

RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Statistical"
TOL = 0.01
PAR = params.load_yaml("parameters.yaml")
D_PARAMS = [k for k, v in PAR["epistemic"].items() if v["class"] == "D"]
VARS = ["SFWC", "SCL", "FWCOD", "TPAF15", "C_EOL_k2.0", "C_TCEP_day_k2.0", "TRMI_k2.0", "ferm_COD_share"]
RANK_IND = ["SFWC", "SCL", "FWCOD", "TPAF15", "C_TCEP_day_k2.0", "C_EOL_k2.0"]
STRATA = ["low", "mid", "high"]


def trajectory_metrics(g):
    """Per-trajectory (k, r) quantities from the long table of one configuration."""
    piv = {s: d.set_index(["k", "r"])[VARS] for s, d in g.groupby("scenario")}
    b = piv["S0"]
    rel = lambda s, v: piv[s][v] / b[v].where(b[v].abs() > 1e-12) - 1.0                      # noqa: E731
    m = pd.DataFrame(index=b.index)
    m["level_SCL_kg_hL"] = b["SCL"]; m["level_FWCOD_mgL"] = b["FWCOD"]; m["level_TPAF15"] = b["TPAF15"]
    m["level_TCEP_day_C"] = b["C_TCEP_day_k2.0"]; m["level_TRMI_A"] = b["TRMI_k2.0"]; m["level_ferm_COD_share"] = b["ferm_COD_share"]
    m["S3_dFWCOD"] = rel("S3", "FWCOD"); m["S3_dSCL"] = rel("S3", "SCL"); m["S3_dSFWC"] = rel("S3", "SFWC")
    m["S6_dSCL"] = rel("S6", "SCL"); m["S7_dSCL"] = rel("S7", "SCL"); m["S10_dSCL"] = rel("S10", "SCL")
    m["S8_dTPAF15"] = rel("S8", "TPAF15"); m["S9_dTPAF15"] = rel("S9", "TPAF15"); m["S9_dEOL_C"] = rel("S9", "C_EOL_k2.0")
    for s in ("S10", "S11"):
        x = pd.DataFrame({"SFWC": rel(s, "SFWC"), "SCL": rel(s, "SCL"), "EOL": rel(s, "C_EOL_k2.0")})
        m[f"P_all_{s}"] = ((x.SFWC < -TOL) & (x.SCL < -TOL) & (x.EOL.fillna(0) < -TOL)).astype(float)
        m[f"P_all_{s}_given_excess"] = np.where(b["C_EOL_k2.0"] > 1e-12, m[f"P_all_{s}"], np.nan)
    return m, piv, b


def best_scenarios(piv, b, idx):
    """Indicator-specific best scenario (lowest median of the indicator, as in the scenario ranking) for the trajectories idx."""
    out = {}
    med = pd.DataFrame({s: d.loc[idx, RANK_IND].median() for s, d in piv.items() if s != "S0"}).T
    for q in RANK_IND:
        out[q] = med[q].idxmin()
    return out


def main(tag="main", configs=("B1", "B2", "B3")):
    cols = ["config", "k", "r", "scenario"] + VARS + [f"theta_{p}" for p in D_PARAMS]
    df = pd.concat([pd.read_parquet(RAW / f"mc_{tag}_{c}.parquet", columns=cols) for c in configs], ignore_index=True)
    rows, rank_rows = [], []
    for c in configs:
        g = df[df.config == c]
        m, piv, b = trajectory_metrics(g)
        theta = g[g.scenario == "S0"].groupby("k")[[f"theta_{p}" for p in D_PARAMS]].first()
        best_all = best_scenarios(piv, b, m.index)
        for p in D_PARAMS:
            t = theta[f"theta_{p}"]
            strat = pd.qcut(t.rank(method="first"), 3, labels=STRATA)
            for s in STRATA:
                ks = strat.index[strat == s]
                sel = m[m.index.get_level_values("k").isin(ks)]
                for col in m.columns:
                    if col.startswith("P_all") or col.startswith("level_TCEP") or col.startswith("level_TRMI") or col.startswith("level_ferm"):
                        val = float(np.nanmean(sel[col]))
                    else:
                        val = float(np.nanmedian(sel[col]))
                    rows.append(dict(config=c, parameter=p, stratum=s, metric=col, value=val, n_draws=len(ks)))
                best = best_scenarios(piv, b, sel.index)
                for q in RANK_IND:
                    rank_rows.append(dict(config=c, parameter=p, stratum=s, indicator=q, best=best[q], best_whole_sample=best_all[q],
                                          same=bool(best[q] == best_all[q])))
    pd.DataFrame(rows).to_csv(OUT / "classD_dependence.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(OUT / "classD_rank_stability.csv", index=False)
    r = pd.DataFrame(rows)
    print(r[r.config == "B2"].pivot_table(index="metric", columns="stratum", values="value", aggfunc=["min", "max"]).round(3).to_string())
    rs = pd.DataFrame(rank_rows)
    print("rank stability (share of strata with the same best scenario):", rs.groupby("config").same.mean().round(3).to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
