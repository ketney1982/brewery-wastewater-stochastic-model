# Author: Ketney Otto
"""Structural uncertainty (audit J.1, J.4, J.5): compare the reference model M0 with the alternatives
M1 (unrepresented COD), M2 (collection-system attenuation), M3 (limited cellar crews and CIP stations)
and M4 (all three), using paired designs (K = 200, R = 10; identical parameter draws, structural draws
and random streams).

Outputs (results/Statistical):
  structural_levels.csv      baseline levels by structure (median, 2.5-97.5 %)
  structural_effects.csv     paired scenario effects by structure
  structural_decisions.csv   decision robustness and best scenario per indicator by structure
  structural_benchmark.csv   baseline benchmark descriptors by structure (for comparison with plant data)
  structural_attribution.csv fermentation share of load and of peak load by structure
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Statistical"
STRUCT = ["M0", "M1", "M2", "M3", "M4"]
TOL = 0.01
LEVELS = ["SFWC", "SCL", "FWCOD", "TPAF15", "TPAF60", "ferm_COD_share", "TCEP_day_k2.0", "C_TCEP_day_k2.0",
          "TRMI_k2.0", "Qmaxh_over_mean", "CV_comp24h", "mean_comp24h", "mean_comp8h", "CV_comp8h", "mean_grab4",
          "CV_grab4", "CV_daily_held36h", "postponed_brews"]
EFFECTS = [("S3", "FWCOD", "rel"), ("S3", "SCL", "rel"), ("S6", "SCL", "rel"), ("S7", "SCL", "rel"), ("S10", "SCL", "rel"),
           ("S8", "TPAF15", "rel"), ("S9", "TPAF15", "rel"), ("S9", "C_EOL_k2.0", "rel"), ("S9", "C_TCEP_day_k2.0", "diff"),
           ("S11", "C_EOL_k2.0", "rel"), ("S6", "TRMI_k2.0", "diff"), ("S11", "SCL", "rel")]
RANK_IND = ["SFWC", "SCL", "FWCOD", "TPAF15", "C_TCEP_day_k2.0", "C_EOL_k2.0"]


def load(m):
    return pd.concat([pd.read_parquet(RAW / f"mc_struct_{m}_{c}.parquet") for c in ["B1", "B2", "B3"]], ignore_index=True)


def main():
    lv, ef, dec, bm = [], [], [], []
    for m in STRUCT:
        df = load(m)
        base = df[df.scenario == "S0"].set_index(["config", "k", "r"])
        for c in ["B1", "B2", "B3"]:
            b0 = base.loc[c]
            for col in LEVELS:
                x = b0[col].to_numpy(float); x = x[np.isfinite(x)]
                lv.append(dict(structure=m, config=c, indicator=col, median=np.median(x), mean=np.mean(x),
                               P2_5=np.percentile(x, 2.5), P97_5=np.percentile(x, 97.5)))
            for s, col, kind in EFFECTS:
                cur = df[df.scenario == s].set_index(["config", "k", "r"]).loc[c][col]
                x = (cur / b0[col] - 1.0) if kind == "rel" else (cur - b0[col])
                x = x.to_numpy(float); x = x[np.isfinite(x)]
                ef.append(dict(structure=m, config=c, scenario=s, indicator=col, kind=kind, median=np.median(x),
                               P2_5=np.percentile(x, 2.5), P97_5=np.percentile(x, 97.5),
                               P_decrease=float(np.mean(x < 0))))
            med = df[df.config == c].groupby("scenario")[RANK_IND].median()
            for s in med.index:
                if s == "S0":
                    continue
                cur = df[(df.config == c) & (df.scenario == s)].set_index(["k", "r"])
                rel = {q: (cur[q] - b0[q]) / b0[q].where(b0[q].abs() > 1e-12) for q in ["SFWC", "SCL", "C_EOL_k2.0"]}
                allimp = (rel["SFWC"] < -TOL) & (rel["SCL"] < -TOL) & (rel["C_EOL_k2.0"].fillna(0) < -TOL)
                dec.append(dict(structure=m, config=c, scenario=s, P_all_three=float(allimp.mean())))
            for q in RANK_IND:
                best = med[q].drop("S0").idxmin()
                dec.append(dict(structure=m, config=c, scenario="best", indicator=q, best_scenario=best))
    pd.DataFrame(lv).to_csv(OUT / "structural_levels.csv", index=False)
    pd.DataFrame(ef).to_csv(OUT / "structural_effects.csv", index=False)
    pd.DataFrame(dec).to_csv(OUT / "structural_decisions.csv", index=False)
    att = pd.read_parquet(OUT / "peak_attribution.parquet")
    a = att.groupby(["config", "structure"])[["Lshare_all_fermentation", "Lshare_p95_fermentation", "Lshare_all_unrepresented",
                                              "Lshare_p95_unrepresented", "Qshare_all_fermentation"]].median().reset_index()
    a.to_csv(OUT / "structural_attribution.csv", index=False)
    e = pd.DataFrame(ef)
    print(e[(e.config == "B2")].pivot_table(index=["scenario", "indicator"], columns="structure", values="median").round(3).to_string())


if __name__ == "__main__":
    main()
