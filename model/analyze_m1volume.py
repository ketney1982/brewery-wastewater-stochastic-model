# Author: Ketney Otto
"""Sensitivity of the unrepresented-organic-load structures to the water that the omitted sources may carry.

In M1 and M4 the omitted COD (detergents, spent-grain and trub liquors, kieselguhr runs, bottle washing, lubricants) is
added as mass only. Here each kg of that COD is released with 1/c m3 of additional fresh water (a stream of concentration
c = 5, 10 or 20 g/L), with the timing of its mass; scenarios do not change it (run tags m1v<c> and m4v<c>, K = 200,
R = 10, same parameter draws, structural draws and random streams as struct_M1 / struct_M4).

Outputs (results/Statistical):
  m1_volume_levels.csv      baseline (S0) levels by case and configuration
  m1_volume_effects.csv     paired scenario effects, decision probabilities and best scenario by indicator
  m1_volume_benchmarks.csv  consistency of every benchmark comparison by case
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import run_benchmark as rb  # noqa: E402

RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Statistical"
TOL = 0.01
CONC = [5, 10, 20]
CASES = [("M0", "struct_M0", 0.0)] + [(f"M1", "struct_M1", 0.0)] + [(f"M1+{c}", f"m1v{c}", float(c)) for c in CONC] \
        + [("M4", "struct_M4", 0.0)] + [(f"M4+{c}", f"m4v{c}", float(c)) for c in CONC]
LEVELS = ["SFWC", "SWWG", "FWCOD", "SCL", "TPAF15", "C_TCEP_day_k2.0", "C_EOL_k2.0", "TRMI_k2.0", "Qmaxh_over_mean"]
EFFECTS = [("S3", "FWCOD", "rel"), ("S3", "SCL", "rel"), ("S6", "SCL", "rel"), ("S10", "SCL", "rel"), ("S8", "TPAF15", "rel"),
           ("S9", "TPAF15", "rel"), ("S9", "C_EOL_k2.0", "rel"), ("S11", "C_EOL_k2.0", "rel")]
RANK_IND = ["SFWC", "SCL", "FWCOD", "TPAF15", "C_TCEP_day_k2.0", "C_EOL_k2.0"]


def load(tag):
    return pd.concat([pd.read_parquet(RAW / f"mc_{tag}_{c}.parquet") for c in ["B1", "B2", "B3"]], ignore_index=True)


def main():
    lev, eff, bm = [], [], []
    best = {}
    for label, tag, conc in CASES:
        if not (RAW / f"mc_{tag}_B1.parquet").exists():
            continue
        df = load(tag)
        base = df[df.scenario == "S0"].set_index(["config", "k", "r"])
        data = {}
        for c in ["B1", "B2", "B3"]:
            b0 = base.loc[c]
            for col in LEVELS:
                x = b0[col].to_numpy(float); x = x[np.isfinite(x)]
                lev.append(dict(case=label, conc_gL=conc, config=c, indicator=col, median=np.median(x), mean=np.mean(x),
                                P2_5=np.percentile(x, 2.5), P97_5=np.percentile(x, 97.5)))
            for s, col, kind in EFFECTS:
                cur = df[df.scenario == s].set_index(["config", "k", "r"]).loc[c][col]
                x = (cur / b0[col].where(b0[col].abs() > 1e-12) - 1.0).to_numpy(float); x = x[np.isfinite(x)]
                eff.append(dict(case=label, conc_gL=conc, config=c, scenario=s, indicator=col, median=np.median(x),
                                P2_5=np.percentile(x, 2.5), P97_5=np.percentile(x, 97.5)))
            for s in ("S10", "S11"):
                cur = df[(df.config == c) & (df.scenario == s)].set_index(["k", "r"])
                rel = {q: (cur[q] - b0[q]) / b0[q].where(b0[q].abs() > 1e-12) for q in ["SFWC", "SCL", "C_EOL_k2.0"]}
                allimp = (rel["SFWC"] < -TOL) & (rel["SCL"] < -TOL) & (rel["C_EOL_k2.0"].fillna(0) < -TOL)
                has_ex = b0["C_EOL_k2.0"] > 1e-12
                eff.append(dict(case=label, conc_gL=conc, config=c, scenario=s, indicator="P_all_three", median=float(allimp.mean()),
                                P2_5=np.nan, P97_5=np.nan))
                eff.append(dict(case=label, conc_gL=conc, config=c, scenario=s, indicator="P_all_three_given_excess",
                                median=float(allimp[has_ex].mean()) if has_ex.any() else np.nan, P2_5=np.nan, P97_5=np.nan))
            med = df[df.config == c].groupby("scenario")[RANK_IND].median()
            for q in RANK_IND:
                b_ = med[q].drop("S0").idxmin()
                best[(label, c, q)] = b_
                eff.append(dict(case=label, conc_gL=conc, config=c, scenario="best", indicator=q, median=np.nan, P2_5=np.nan,
                                P97_5=np.nan, best=b_))
            data[c] = rb.prep(df[(df.config == c) & (df.scenario == "S0")].copy())
        for r in rb.compare(data, label):
            r["conc_gL"] = conc
            bm.append(r)
    pd.DataFrame(lev).to_csv(OUT / "m1_volume_levels.csv", index=False)
    e = pd.DataFrame(eff)
    # agreement of the indicator-specific best scenario with the reference model M0 (same experiment size)
    e["best_same_as_M0"] = [np.nan if r.scenario != "best" else bool(best.get(("M0", r.config, r.indicator)) == r.best) for r in e.itertuples()]
    e.to_csv(OUT / "m1_volume_effects.csv", index=False)
    b = pd.DataFrame(bm); b.to_csv(OUT / "m1_volume_benchmarks.csv", index=False)
    pt = b[~b.benchmark_id.str.startswith("BM_BAT")]
    print(pt.groupby(["structure", "set"]).consistent.agg(["sum", "count"]).to_string())
    print(e[(e.config == "B2") & e.indicator.isin(["P_all_three"])].pivot_table(index="scenario", columns="case", values="median").round(3).to_string())
    print(e[e.scenario == "best"].groupby("case").best_same_as_M0.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
