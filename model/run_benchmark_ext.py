# Author: Ketney Otto
"""Supplementary benchmarking against full texts supplied by the author on 15 December 2026.

These comparisons were specified AFTER the main Monte Carlo had been run and are reported as a
second, independent benchmark set (decision D48). The model, its priors and its outputs were not
changed. Raw results are not overwritten: output goes to benchmark_results_ext.csv (the same comparisons are part of
benchmark_results.csv, which also covers the structural alternatives).

Statistics (chosen to match what each source reports):
  BM14/BM15  DIRO2024  annual specific water use of a large brewery (2019, 2023)  -> SFWC, B3
  BM16       CHEN2022  mean influent COD after ~1.5 d holding, twice-weekly samples -> FWCOD, B1
                       (flow-weighted mean is the closest analogue of a held, mixed stream)
  BM17       CHEN2022  CV of the same samples (SD/mean) after a 36-h mixed holding tank -> CV_daily_held36h, B1
  BM18-20    BREF2019  peak flow 2.5-3.5 x average (Sec. 4.3.4)                      -> Qmaxh_over_mean
                       range observation: 'consistent' = model 95% interval overlaps the range
  BM21-26    BREF2019  Table 4.2 departmental specific wastewater volumes (literature
                       range and plant measurements), B2                              -> V_<area>_m3_per_hL
Output: results/Benchmarking/benchmark_results_ext.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"
BEN = ROOT / "results" / "Benchmarking"


def point(bid, src, rec, cfg, col, obs, x, note):
    x = x[np.isfinite(x)]
    lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
    return dict(benchmark_id=bid, source=src, record=rec, config=cfg, statistic=col, observed=obs,
                obs_low=np.nan, obs_high=np.nan, model_median=med, model_P2_5=lo, model_P97_5=hi,
                consistent=bool(lo <= obs <= hi), percentile_of_observed=float((x < obs).mean() * 100),
                ratio_median_to_obs=med / obs, n_trajectories=len(x), note=note)


def rng(bid, src, rec, cfg, col, a, b, x, note):
    x = x[np.isfinite(x)]
    lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
    return dict(benchmark_id=bid, source=src, record=rec, config=cfg, statistic=col, observed=np.nan,
                obs_low=a, obs_high=b, model_median=med, model_P2_5=lo, model_P97_5=hi,
                consistent=bool(hi >= a and lo <= b), percentile_of_observed=float(((x >= a) & (x <= b)).mean() * 100),
                ratio_median_to_obs=np.nan, n_trajectories=len(x), note=note)


if __name__ == "__main__":
    mc = {c: pd.read_parquet(RAW / f"mc_main_{c}.parquet").query("scenario == 'S0'") for c in ["B1", "B2", "B3"]}
    fp = pd.read_parquet(BEN / "flow_peaks.parquet")
    rows = [
        point("BM14", "DIRO2024", "R040", "B3", "SFWC", 5.59, mc["B3"]["SFWC"].to_numpy(),
              "annual specific water use 2019, ~1.35 Mhl/yr brewery"),
        point("BM15", "DIRO2024", "R041", "B3", "SFWC", 3.07, mc["B3"]["SFWC"].to_numpy(),
              "annual specific water use 2023 (after RO-based efficiency measures), ~4.05 Mhl/yr"),
        point("BM16", "CHEN2022", "R042", "B1", "FWCOD", 6761.0, mc["B1"]["FWCOD"].to_numpy(),
              "mean total COD after ~1.5 d holding; ~30,000 hL/yr craft brewery, brewing Mon-Thu"),
        point("BM17", "CHEN2022", "R042", "B1", "CV_daily_held36h", 2966.0 / 6761.0, mc["B1"]["CV_daily_held36h"].to_numpy(),
              "CV (SD/mean) of the same twice-weekly samples; daily concentration after a 36-h mixed tank (volume and mass attenuated alike)"),
    ]
    for i, c in enumerate(["B1", "B2", "B3"]):
        rows.append(rng(f"BM{18 + i}", "BREF2019", "R043", c, "Qmaxh_over_mean", 2.5, 3.5,
                        fp.query("config == @c")["Qmaxh_over_mean"].to_numpy(),
                        "peak flow / average flow; K=100 x R=10 design; percentile column = % of trajectories in range"))
    dept = [("brewhouse", 0.01, 0.11, 0.03, 0.06), ("fermentation", 0.0, 0.07, 0.01, 0.02),
            ("cellar", 0.01, 0.18, 0.03, 0.07)]   # cellar = storage + filtering cellars (sum of ranges)
    j = 21
    b2 = fp.query("config == 'B2'")
    for area, la, lb, ma, mb in dept:
        x = b2[f"V_{area}_m3_per_hL"].to_numpy()
        rows.append(rng(f"BM{j}", "BREF2019", "R044", "B2", f"V_{area}_m3_per_hL", la, lb, x,
                        "BREF Table 4.2 literature range")); j += 1
        rows.append(rng(f"BM{j}", "BREF2019", "R044", "B2", f"V_{area}_m3_per_hL", ma, mb, x,
                        "BREF Table 4.2 plant measurements")); j += 1
    df = pd.DataFrame(rows)
    df.to_csv(BEN / "benchmark_results_ext.csv", index=False)
    print(df[["benchmark_id", "config", "statistic", "observed", "obs_low", "obs_high", "model_median",
              "model_P2_5", "model_P97_5", "consistent", "percentile_of_observed"]].round(3).to_string())
